#!/bin/bash
# T2 (docs/results/suite-2026-12-02.md: the 6 converted attention layers alone break MMLU letter answering). Every
# layer's short memory is now the original part, unchanged and frozen: the GDN (horizon 1024) in the 18 GDN layers,
# the layer's own softmax attention over the last --window tokens in the 6 attention layers (--attn-short orig); a
# Mosaics long memory reads beyond in every layer. One run per GPU, stage 1 (block, 20M) then stage 2 (20M, cosine):
#   A256    window 256 (Memory Mosaics+'s short window)
#   A1024   window 1024
#   A0      no window (control: the long memories of the attention layers should go unused)
#   A256R   window 256; stage 2 on 8k rows with invented facts (--recall-facts 16 on half the rows, LF)
# then the evaluation suite of vast_suite.sh on each final delta (KL / long memories at 0, ARC / HellaSwag / MMLU /
# JCQA, MMLU probe with long memories at 0, recall 16k / 32k, 16-needle 4k / 16k / 32k).
#
# Every run saves every 5 minutes (with the optimizer) and is resumed from there when it dies (CUDA launch
# timeouts on the P0 machine); up to 8 attempts. Logs every 5 minutes and each finished run's delta go to the
# private Hugging Face repo $HFREPO in the background (never holding a GPU). The instance is NOT destroyed here:
# that is done by hand after checking the uploads. Needs HF_TOKEN (taken from PID 1 when started over SSH).
set -uo pipefail
[ -f /venv/main/bin/activate ] && . /venv/main/bin/activate
if [ -z "${HF_TOKEN:-}" ] && [ -r /proc/1/environ ]; then
  while IFS= read -r -d '' kv; do case "$kv" in HF_TOKEN=*) export "$kv" ;; esac; done < /proc/1/environ
fi
W=${W:-/workspace/t2}
REPO=${REPO:-https://github.com/Eureka-COM/QwenMosaic.git}
BRANCH=${BRANCH:-impl/full-conversion}
HFREPO=${HFREPO:-Eureka-COM/qwenmosaic-t2}
P0REPO=${P0REPO:-Eureka-COM/qwenmosaic-p0}
mkdir -p "$W/runs"
exec > >(tee -a "$W/runs/driver.log") 2>&1
log() { echo "[$(date -u +%FT%TZ)] $*"; }
log "start on $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1) x $(nvidia-smi -L | wc -l), $(nproc) CPUs"

[ -d "$W/QwenMosaic" ] || git clone -q -b "$BRANCH" "$REPO" "$W/QwenMosaic"
cd "$W/QwenMosaic" && git pull -q; git log --oneline -1
pip install -q --default-timeout=60 --retries 10 -e . "transformers>=5.2,<5.23" pyarrow datasets safetensors ninja accelerate flash-linear-attention huggingface_hub

python - <<E
from huggingface_hub import hf_hub_download, snapshot_download, HfApi
W = "$W"
snapshot_download("Qwen/Qwen3.5-0.8B", local_dir=f"{W}/models/Qwen3.5-0.8B")
snapshot_download("$P0REPO", allow_patterns=["runs/evalset.json"], local_dir=f"{W}/p0")
for repo, f, name in [("allenai/ai2_arc", "ARC-Easy/test-00000-of-00001.parquet", "ARC-Easy-test.parquet"),
                      ("allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet", "ARC-Challenge-test.parquet"),
                      ("Rowan/hellaswag", "data/validation-00000-of-00001.parquet", "hellaswag-validation.parquet"),
                      ("cais/mmlu", "all/test-00000-of-00001.parquet", "mmlu-test.parquet"),
                      ("sbintuitions/JCommonsenseQA", "data/validation-00000-of-00001.parquet", "jcqa-validation.parquet"),
                      ("emozilla/pg19", "data/test-00000-of-00001-29a571947c0b5ccc.parquet", "pg19-test.parquet")]:
    import os, shutil
    os.makedirs(f"{W}/bench", exist_ok=True)
    shutil.copy(hf_hub_download(repo, f, repo_type="dataset"), f"{W}/bench/{name}")
for repo, f, d in [("HuggingFaceTB/cosmopedia-100k", "data/train-00000-of-00002.parquet", "cosmopedia-100k"),
                   ("HuggingFaceH4/ultrachat_200k", "data/train_sft-00000-of-00003-a3ecf92756993583.parquet", "ultrachat"),
                   ("wikimedia/wikipedia", "20231101.ja/train-00014-of-00015.parquet", "wikipedia-ja"),
                   ("codeparrot/codeparrot-clean-valid", "file-000000000054.json.gz", "codeparrot"),
                   ("HuggingFaceTB/finemath", "finemath-4plus/train-00000-of-00064.parquet", "finemath"),
                   ("wikimedia/wikipedia", "20231101.en/train-00000-of-00041.parquet", "wikipedia-en"),
                   ("open-web-math/open-web-math", "data/train-00000-of-00114-5a023365406cb9c4.parquet", "open-web-math")]:
    hf_hub_download(repo, f, repo_type="dataset", local_dir=f"{W}/data/{d}")
HfApi().create_repo("$HFREPO", private=True, exist_ok=True)
print("downloads ok")
E

M="$W/models/Qwen3.5-0.8B"; D="$W/data"; R="$W/runs"; ES="$R/evalset.pt"; 
# the fixed evaluation set of P0, rebuilt (deterministic) and checked against P0's checksums
if [ ! -f "$ES" ]; then
  python scripts/mq_evalset.py --model "$M" --out "$ES" --docs 60000 --holdout 512 --rows 64 --seq-len 2048 \
    --kind "cosmo=$D/cosmopedia-100k" --kind "chat=$D/ultrachat:messages" --kind "wiki-ja=$D/wikipedia-ja" \
    --kind "code=$D/codeparrot:content" --kind "finemath=$D/finemath" --kind "wiki-en=$D/wikipedia-en" \
    --kind "owm=$D/open-web-math" --trained cosmo,chat,wiki-ja,code || { log "evalset failed"; exit 1; }
fi
python - "$R/evalset.json" "$W/p0/runs/evalset.json" <<'E' || { log "evalset differs from P0's: stopping"; exit 1; }
import json, os, sys
# P0's checksums (docs/results/p0-2026-12-01.md; P0 did not upload evalset.json)
P0 = {"cosmo": "9db2c1ad477166f4", "chat": "cc6b14c980c93390", "wiki-ja": "a27e03b076013289", "code": "a9de477a5a7f6cd2",
      "finemath": "2c338d10297b11f8", "wiki-en": "f9503d4a6447c6cf", "owm": "c1822ba75421680a"}
a = json.load(open(sys.argv[1]))["kinds"]
b = json.load(open(sys.argv[2]))["kinds"] if os.path.exists(sys.argv[2]) else {k: {"sha256": v} for k, v in P0.items()}
bad = [k for k in b if a.get(k, {}).get("sha256") != b[k]["sha256"]]
print("evalset matches P0" if not bad else f"evalset differs: {bad}")
sys.exit(1 if bad else 0)
E
DATA=(--data "$D/cosmopedia-100k@4" --data "$D/ultrachat:messages@2" --data "$D/wikipedia-ja@2" --data "$D/codeparrot:content@1" --docs 60000)
STUDY=(--holdout-docs 512 --evalset "$ES" --evalset-rows 16)
S1=(--seq-len 2048 --bsz 8 --short-heads 8 --long-heads 8 --lr 1e-3 --warmup 50 --eval-rows 8 --shard-mb 1900
    --save-every-min 5 --log-every 10)
S2=(--seq-len 2048 --bsz 8 --short-heads 8 --long-heads 8 --train mem+lora --grad-checkpoint --positions 512
    --lr 1e-4 --warmup 30 --eval-rows 8 --shard-mb 1900 --save-every-min 5 --log-every 10 --lr-schedule constant)
MPLUS=(--replace all --layout short_flat --long-key-feature plain --linear-short deltanet)
export OMP_NUM_THREADS=$(( $(nproc) / 4 > 1 ? $(nproc) / 4 : 1 ))

echo -n > "$R/upload_queue.txt"; touch "$R/uploaded.txt"
uploader() {   # every 5 minutes: logs; and the delta of every finished run in the queue
  while true; do
    python - <<E > /dev/null 2>&1
import json, os, sys
from huggingface_hub import HfApi
R = "$R"; api = HfApi()
api.upload_folder(repo_id="$HFREPO", folder_path=R, path_in_repo="runs", allow_patterns=["*.json", "*.md", "*.log", "*.txt", "**/*.json", "**/*.jsonl", "**/*.log"],
                  ignore_patterns=["**/delta/**"], commit_message="progress")
done = set(open(f"{R}/uploaded.txt").read().split())
for run in open(f"{R}/upload_queue.txt").read().split():
    if run in done or not os.path.isdir(f"{R}/{run}/delta"):
        continue
    api.upload_folder(repo_id="$HFREPO", folder_path=f"{R}/{run}/delta", path_in_repo=f"deltas/{run}", commit_message=f"delta {run}")
    open(f"{R}/uploaded.txt", "a").write(run + "\n")
E
    [ -f "$R/ALL_DONE" ] && { grep -c . "$R/uploaded.txt" > "$R/UPLOADS_FINISHED"; break; }
    sleep 300
  done
}
uploader &

job() {   # gpus name script args...: a run resumed from its last save when it dies, up to 8 attempts
  local gpus=$1 name=$2 script=$3; shift 3
  local out="$R/$name" n a res launch
  n=$(echo "$gpus" | tr ',' '\n' | wc -l)
  for a in 1 2 3 4 5 6 7 8; do
    [ -f "$out/result.json" ] && break
    res=()
    if [ -f "$out/delta/mq_config.json" ]; then res=(--resume "$out"); else rm -rf "$out"; mkdir -p "$out"; fi
    if [ "$n" -gt 1 ]; then
      launch=(python -m torch.distributed.run --nproc_per_node "$n" --master_port $((29500 + ${gpus%%,*})))
    else
      launch=(python)
    fi
    log "gpu $gpus: $name attempt $a${res:+ (resume)}"
    CUDA_VISIBLE_DEVICES=$gpus "${launch[@]}" "scripts/$script" --model "$M" "${DATA[@]}" --out "$out" "$@" "${res[@]}" \
      >> "$out/stdout.log" 2>&1
    log "gpu $gpus: $name exit $? result=$([ -f "$out/result.json" ] && echo yes || echo no)"
  done
  [ -f "$out/result.json" ] && echo "$name" >> "$R/upload_queue.txt"
}

S1+=(--holdout-docs 512 --no-train-norms)
T1=(--layout short_flat --long-key-feature plain --linear-short gdn --init gdn --freeze-gdn-short)
S2R=(--freeze-gdn-short --lr-schedule cosine --keep-best --tokens 25e6 --eval-every 381)
python -c "import transformers, fla, mmllm" || { log "packages missing: stopping"; exit 1; }

job 0 warmup mq_stage1.py "${S1[@]}" --replace all --steps 10 --eval-every 1000000
B="$W/bench"
T2=(--layout short_flat --long-key-feature plain --linear-short gdn --attn-short orig --gdn-horizon 1024 --init gdn --freeze-gdn-short)
S2T=(--freeze-gdn-short --lr-schedule cosine --keep-best --tokens 20e6 --eval-every 381)
evaluate() {   # gpu run delta
  local g=$1 n=$2 d=$3 o="$R/$2/suite"
  mkdir -p "$o"; export CUDA_VISIBLE_DEVICES=$g
  python scripts/mq_ablate_long.py --model "$M" --delta "$d" --evalset "$ES" --rows 16 > "$o/ablate_long.json" 2> "$o/ablate.log"; log "$n ablate exit $?"
  python scripts/mq_mcbench.py --model "$M" --data-dir "$B" --student "$n=$d" --no-teacher --n 300 --out "$o/bench" > "$o/bench.log" 2>&1; log "$n bench exit $?"
  python scripts/mq_mmlu_probe.py --model "$M" --mmlu "$B/mmlu-test.parquet" --n 400 --student "$n=$d" --no-teacher \
      --zero-long gdn,attn --out "$o/mmlu.json" > "$o/mmlu.log" 2>&1; log "$n mmlu exit $?"
  python scripts/mq_assoc.py --model "$M" --student "$n=$d" --no-teacher --pairs 1500,3000 --n-pairs-prompts 48 --queries 8 \
      --shots 4 --n-label-prompts 1 --out "$o/assoc" > "$o/assoc.log" 2>&1; log "$n assoc exit $?"
  python scripts/mq_ruler.py --model "$M" --haystack "$B/pg19-test.parquet" --student "$n=$d" --no-teacher --tasks niah_multikey \
      --samples 48 --out "$o/ruler" > "$o/ruler.log" 2>&1; log "$n ruler exit $?"
}
PIDS=(); g=0
for spec in A256:256 A1024:1024 A0:0 A256R:256; do
  IFS=: read -r name w <<< "$spec"
  extra=(); [ "$name" = A256R ] && extra=(--seq-len 8192 --bsz 2 --positions 2048 --recall-facts 16 --recall-rows 0.5)
  ( job $g $name-s1 mq_stage1.py "${S1[@]}" "${T2[@]}" --window $w --replace all --unit block --lora-r 32 \
        --lr-schedule constant --tokens 20e6 --eval-every 1000000 --max-minutes 45
    job $g $name-s2 mq_stage2.py "${S2[@]}" "${STUDY[@]}" "${S2T[@]}" "${extra[@]}" --delta-in "$R/$name-s1/delta"
    d="$R/$name-s2/delta"; [ -f "$d/mq_config.json" ] && evaluate $g $name "$d" ) & PIDS+=($!)
  g=$((g + 1))
done
wait "${PIDS[@]}"      # not a bare wait: that would also wait for the uploader, which never ends
for run in A256 A1024 A0 A256R; do
  mkdir -p "$R/table/$run"; cp -r "$R/$run/suite/." "$R/table/$run/" 2>/dev/null
  [ -d "$R/$run-s2/best_delta" ] && { mkdir -p "$R/$run-s2-best"; cp -r "$R/$run-s2/best_delta" "$R/$run-s2-best/delta"; echo "$run-s2-best" >> "$R/upload_queue.txt"; }
done
python scripts/mq_suite_table.py "$R/table" > "$R/table.md" 2> "$R/table.log"; log "table exit $?"
cat "$R/table.md"
log "all runs finished"
sleep 360
touch "$R/ALL_DONE"
wait
log "uploads finished: $(cat "$R/UPLOADS_FINISHED" 2>/dev/null) deltas"
