#!/bin/bash
# lm-v0 (docs/plan-lm-data-2026-12-02.md): build the long-memory rows, then train the long memories of the T2 shape
# on them, 4 runs on 4 GPUs, and evaluate.
#   data    corpus/lm/build.py docs/prompts -> Qwen3.5-9B writes one question + answer per passage on all 4 GPUs
#           (corpus/lm/generate.py, transformers) -> the same questions without the passage (closed book) ->
#           assemble (answers must be in the passage, closed-book right ones dropped) -> HF dataset $HFDATA (private)
#   B1      A256-s1 -> stage 2 on the lm-v0 mix, --focus-answers
#   B2      as B1 + invented facts on 20% of the rows
#   B3      own stage 1 without LoRA -> stage 2 --train mem (long memories only), --focus-answers
#   B4      as B1 without --focus-answers (random KL positions; chats still never cut)
#   A256R   (T2, not retrained) re-evaluated with the new tests; the teacher on lm-eval / ChouBun
# Evaluation: vast_t2.sh's suite (32k recall now fits: AttnShort attends long rows in blocks) + scripts/mq_lmqa.py.
# Logs every 5 minutes and each finished delta go to $HFREPO; the instance is destroyed by hand after the uploads.
set -uo pipefail
[ -f /venv/main/bin/activate ] && . /venv/main/bin/activate
if [ -z "${HF_TOKEN:-}" ] && [ -r /proc/1/environ ]; then
  while IFS= read -r -d '' kv; do case "$kv" in HF_TOKEN=*) export "$kv" ;; esac; done < /proc/1/environ
fi
W=${W:-/workspace/lm}
REPO=${REPO:-https://github.com/Eureka-COM/QwenMosaic.git}
BRANCH=${BRANCH:-impl/full-conversion}
HFREPO=${HFREPO:-Eureka-COM/qwenmosaic-lm}
HFDATA=${HFDATA:-Eureka-COM/lm-v0}
T2REPO=${T2REPO:-Eureka-COM/qwenmosaic-t2}
GEN=${GEN:-Qwen/Qwen3.5-9B}
mkdir -p "$W/runs"
exec > >(tee -a "$W/runs/driver.log") 2>&1
log() { echo "[$(date -u +%FT%TZ)] $*"; }
log "start on $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1) x $(nvidia-smi -L | wc -l), $(nproc) CPUs"

[ -d "$W/QwenMosaic" ] || git clone -q -b "$BRANCH" "$REPO" "$W/QwenMosaic"
cd "$W/QwenMosaic" && git pull -q; git log --oneline -1
pip install -q --default-timeout=60 --retries 10 -e . "transformers>=5.2,<5.23" pyarrow datasets safetensors ninja accelerate flash-linear-attention huggingface_hub
# an old cached image (torch 2.5 / cu121) cannot run on an RTX 5090 nor import flash-linear-attention: move to cu128
python -c "import torch,sys; sys.exit(0 if tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]) >= (2, 7) else 1)" \
  || { pip install -q -U torch torchvision --index-url https://download.pytorch.org/whl/cu128; pip uninstall -y -q torchaudio; }

python - <<E
import os, shutil
from huggingface_hub import hf_hub_download, snapshot_download, HfApi
W = "$W"
snapshot_download("Qwen/Qwen3.5-0.8B", local_dir=f"{W}/models/Qwen3.5-0.8B")
snapshot_download("$GEN", local_dir=f"{W}/models/gen", allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"])
snapshot_download("$T2REPO", allow_patterns=["deltas/A256-s1/*", "deltas/A256R-s2/*"], local_dir=f"{W}/t2")
os.makedirs(f"{W}/bench", exist_ok=True)
for repo, f, name in [("allenai/ai2_arc", "ARC-Easy/test-00000-of-00001.parquet", "ARC-Easy-test.parquet"),
                      ("allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet", "ARC-Challenge-test.parquet"),
                      ("Rowan/hellaswag", "data/validation-00000-of-00001.parquet", "hellaswag-validation.parquet"),
                      ("cais/mmlu", "all/test-00000-of-00001.parquet", "mmlu-test.parquet"),
                      ("sbintuitions/JCommonsenseQA", "data/validation-00000-of-00001.parquet", "jcqa-validation.parquet"),
                      ("emozilla/pg19", "data/test-00000-of-00001-29a571947c0b5ccc.parquet", "pg19-test.parquet")]:
    shutil.copy(hf_hub_download(repo, f, repo_type="dataset"), f"{W}/bench/{name}")
for repo, f, d in [("HuggingFaceTB/cosmopedia-100k", "data/train-00000-of-00002.parquet", "cosmopedia-100k"),
                   ("HuggingFaceH4/ultrachat_200k", "data/train_sft-00000-of-00003-a3ecf92756993583.parquet", "ultrachat"),
                   ("wikimedia/wikipedia", "20231101.ja/train-00014-of-00015.parquet", "wikipedia-ja"),
                   ("codeparrot/codeparrot-clean-valid", "file-000000000054.json.gz", "codeparrot"),
                   ("HuggingFaceTB/finemath", "finemath-4plus/train-00000-of-00064.parquet", "finemath"),
                   ("wikimedia/wikipedia", "20231101.en/train-00000-of-00041.parquet", "wikipedia-en"),
                   ("open-web-math/open-web-math", "data/train-00000-of-00114-5a023365406cb9c4.parquet", "open-web-math")]:
    hf_hub_download(repo, f, repo_type="dataset", local_dir=f"{W}/data/{d}")
raw = f"{W}/lmraw"
for repo, f, dst in [("globis-university/aozorabunko-clean", "aozorabunko-dedupe-clean.jsonl.gz", "aozora/aozora.jsonl.gz"),
                     ("emozilla/pg19", "data/train-00000-of-00023-5263dc4323e881d2.parquet", "pg19/train0.parquet"),
                     ("hpprc/jawiki", "data/train-00000-of-00022.parquet", "jawiki/train0.parquet"),
                     ("Tongyi-Zhiwen/DocQA-RL-1.6K", "train.parquet", "docqa/train.parquet"),
                     ("zai-org/LongWriter-6k", "long.jsonl", "longwriter/long.jsonl"),
                     ("SakanaAI/ChouBun", "wiki_qa/test-00000-of-00001.parquet", "choubun/wiki_qa.parquet"),
                     ("SakanaAI/ChouBun", "edinet_qa/test-00000-of-00001.parquet", "choubun/edinet_qa.parquet"),
                     ("llm-jp/oasst2-33k-ja", "oasst2-33k-ja.jsonl", "oasst/oasst2-33k-ja.jsonl")]:
    os.makedirs(os.path.dirname(f"{raw}/{dst}"), exist_ok=True)
    shutil.copy(hf_hub_download(repo, f, repo_type="dataset"), f"{raw}/{dst}")
api = HfApi()
api.create_repo("$HFREPO", private=True, exist_ok=True)
api.create_repo("$HFDATA", repo_type="dataset", private=True, exist_ok=True)
print("downloads ok")
E
# Nemotron: the first 150 MB of its 1.2 GB file (whole lines are kept by corpus/lm/build.py)
mkdir -p "$W/lmraw/nemotron"
[ -s "$W/lmraw/nemotron/part.jsonl" ] || curl -sfL -r 0-150000000 -o "$W/lmraw/nemotron/part.jsonl" \
  https://huggingface.co/datasets/nvidia/Nemotron-SFT-Long-Context-Transduction-v1/resolve/main/data/train.jsonl
python -c "import transformers, fla, mmllm" || { log "packages missing: stopping"; exit 1; }

M="$W/models/Qwen3.5-0.8B"; D="$W/data"; R="$W/runs"; ES="$R/evalset.pt"; L="$W/lmv0"; B="$W/bench"
python scripts/mq_evalset.py --model "$M" --out "$ES" --docs 60000 --holdout 512 --rows 64 --seq-len 2048 \
  --kind "cosmo=$D/cosmopedia-100k" --kind "chat=$D/ultrachat:messages" --kind "wiki-ja=$D/wikipedia-ja" \
  --kind "code=$D/codeparrot:content" --kind "finemath=$D/finemath" --kind "wiki-en=$D/wikipedia-en" \
  --kind "owm=$D/open-web-math" --trained cosmo,chat,wiki-ja,code > /dev/null || { log "evalset failed"; exit 1; }
python - "$R/evalset.json" <<'E' || { log "evalset differs from P0's: stopping"; exit 1; }
import json, sys
P0 = {"cosmo": "9db2c1ad477166f4", "chat": "cc6b14c980c93390", "wiki-ja": "a27e03b076013289", "code": "a9de477a5a7f6cd2",
      "finemath": "2c338d10297b11f8", "wiki-en": "f9503d4a6447c6cf", "owm": "c1822ba75421680a"}
a = json.load(open(sys.argv[1]))["kinds"]
bad = [k for k in P0 if a.get(k, {}).get("sha256") != P0[k]]
print("evalset matches P0" if not bad else f"evalset differs: {bad}")
sys.exit(1 if bad else 0)
E

echo -n > "$R/upload_queue.txt"; touch "$R/uploaded.txt"
uploader() {   # every 5 minutes: logs, the data's manifest and progress; the delta of every finished run in the queue
  while true; do
    python - <<E > /dev/null 2>&1
import os
from huggingface_hub import HfApi
R = "$R"; L = "$L"; api = HfApi()
api.upload_folder(repo_id="$HFREPO", folder_path=R, path_in_repo="runs", allow_patterns=["*.json", "*.md", "*.log", "*.txt", "**/*.json", "**/*.jsonl", "**/*.log"],
                  ignore_patterns=["**/delta/**"], commit_message="progress")
if os.path.isdir(L):
    api.upload_folder(repo_id="$HFREPO", folder_path=L, path_in_repo="lmv0", allow_patterns=["*.json", "*.jsonl"], commit_message="data progress")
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

# ── data ──
if [ ! -f "$L/manifest.json" ]; then
  LB=(--raw "$W/lmraw" --tok "$M" --out "$L" --seq 8192)
  python corpus/lm/build.py docs "${LB[@]}" --per-source 1200 && python corpus/lm/build.py prompts "${LB[@]}" \
    || { log "docs/prompts failed"; exit 1; }
  log "prompts: $(python -c "import gzip;print(sum(1 for _ in gzip.open('$L/prompts.jsonl.gz')))")"
  for stage in qa closed; do
    [ $stage = closed ] && python corpus/lm/build.py closed "${LB[@]}"
    P=()
    for g in 0 1 2 3; do
      CUDA_VISIBLE_DEVICES=$g python corpus/lm/generate.py --model "$W/models/gen" --out "$L" --stage $stage --shard $g/4 \
        --bsz 32 > "$L/gen_$stage.$g.log" 2>&1 & P+=($!)
    done
    wait "${P[@]}"; python corpus/lm/generate.py --model "$W/models/gen" --out "$L" --stage $stage --merge
    log "generated $stage: $(tail -qn1 "$L"/gen_$stage.*.log | tr '\n' ' ')"
  done
  python corpus/lm/build.py assemble "${LB[@]}" > "$L/assemble.log" 2>&1 || { log "assemble failed"; tail "$L/assemble.log"; exit 1; }
  cat "$L/manifest.json"
  python - <<E
from huggingface_hub import HfApi
HfApi().upload_folder(repo_id="$HFDATA", repo_type="dataset", folder_path="$L", commit_message="lm-v0 (8k rows)",
                      allow_patterns=["train/*", "eval/*", "manifest.json", "*.jsonl.gz"])
E
  log "data uploaded to $HFDATA: exit $?"
fi
python - "$L/manifest.json" <<'E' || { log "too few generated rows: stopping"; exit 1; }
import json, sys
m = json.load(open(sys.argv[1]))
print(m["filter"], m["train"], m["eval_qa"])
sys.exit(0 if m["train"]["qa"] >= 800 and m["eval_qa"] >= 40 else 1)
E

# ── runs ──
T="$L/train"
LMDATA=(--data "$T/qa.parquet:messages@5" --data "$T/plain.parquet@2" --data "$T/docqa.parquet:messages@0.75"
        --data "$T/longwriter.parquet:messages@0.75" --data "$T/nemotron.parquet:messages@0.5"
        --data "$T/oasst.parquet:messages@1" --data "$D/cosmopedia-100k@1" --docs 60000)
DATA=("${LMDATA[@]}")
STUDY=(--holdout-docs 512 --evalset "$ES" --evalset-rows 16)
S1=(--seq-len 2048 --bsz 8 --short-heads 8 --long-heads 8 --lr 1e-3 --warmup 50 --eval-rows 8 --shard-mb 1900
    --save-every-min 5 --log-every 10 --holdout-docs 512 --no-train-norms)
S2=(--seq-len 8192 --bsz 2 --short-heads 8 --long-heads 8 --grad-checkpoint --positions 2048
    --lr 1e-4 --warmup 30 --eval-rows 8 --shard-mb 1900 --save-every-min 5 --log-every 10
    --freeze-gdn-short --lr-schedule cosine --keep-best --tokens 20e6 --eval-every 381)
T2=(--layout short_flat --long-key-feature plain --linear-short gdn --attn-short orig --gdn-horizon 1024 --init gdn
    --freeze-gdn-short --window 256)
export OMP_NUM_THREADS=$(( $(nproc) / 4 > 1 ? $(nproc) / 4 : 1 ))

job() {   # gpus name script args...: a run resumed from its last save when it dies, up to 8 attempts
  local gpus=$1 name=$2 script=$3; shift 3
  local out="$R/$name" a res
  for a in 1 2 3 4 5 6 7 8; do
    [ -f "$out/result.json" ] && break
    res=()
    if [ -f "$out/delta/mq_config.json" ]; then res=(--resume "$out"); else rm -rf "$out"; mkdir -p "$out"; fi
    log "gpu $gpus: $name attempt $a${res:+ (resume)}"
    CUDA_VISIBLE_DEVICES=$gpus python "scripts/$script" --model "$M" "${DATA[@]}" --out "$out" "$@" "${res[@]}" \
      >> "$out/stdout.log" 2>&1
    log "gpu $gpus: $name exit $? result=$([ -f "$out/result.json" ] && echo yes || echo no)"
  done
  [ -f "$out/result.json" ] && echo "$name" >> "$R/upload_queue.txt"
}
evaluate() {   # gpu run delta
  local g=$1 n=$2 d=$3 o="$R/$2/suite"
  mkdir -p "$o"; export CUDA_VISIBLE_DEVICES=$g
  python scripts/mq_lmqa.py --model "$M" --lm-eval "$L/eval/lm_eval.parquet" --choubun "$W/lmraw/choubun" \
      --student "$n=$d" --no-teacher --out "$o/lmqa" > "$o/lmqa.log" 2>&1; log "$n lmqa exit $?"
  python scripts/mq_ablate_long.py --model "$M" --delta "$d" --evalset "$ES" --rows 16 > "$o/ablate_long.json" 2> "$o/ablate.log"; log "$n ablate exit $?"
  python scripts/mq_mcbench.py --model "$M" --data-dir "$B" --student "$n=$d" --no-teacher --n 300 --out "$o/bench" > "$o/bench.log" 2>&1; log "$n bench exit $?"
  python scripts/mq_mmlu_probe.py --model "$M" --mmlu "$B/mmlu-test.parquet" --n 400 --student "$n=$d" --no-teacher \
      --zero-long gdn,attn --out "$o/mmlu.json" > "$o/mmlu.log" 2>&1; log "$n mmlu exit $?"
  python scripts/mq_assoc.py --model "$M" --student "$n=$d" --no-teacher --pairs 1500,3000 --n-pairs-prompts 48 --queries 8 \
      --shots 4 --n-label-prompts 1 --out "$o/assoc" > "$o/assoc.log" 2>&1; log "$n assoc exit $?"
  python scripts/mq_ruler.py --model "$M" --haystack "$B/pg19-test.parquet" --student "$n=$d" --no-teacher --tasks niah_multikey \
      --samples 48 --out "$o/ruler" > "$o/ruler.log" 2>&1; log "$n ruler exit $?"
}
S1D="$W/t2/deltas/A256-s1"
PIDS=()
( job 0 B1-s2 mq_stage2.py "${S2[@]}" "${STUDY[@]}" --focus-answers 1024 --delta-in "$S1D"
  [ -f "$R/B1-s2/delta/mq_config.json" ] && evaluate 0 B1 "$R/B1-s2/delta" ) & PIDS+=($!)
( job 1 B2-s2 mq_stage2.py "${S2[@]}" "${STUDY[@]}" --focus-answers 1024 --recall-facts 16 --recall-rows 0.2 --delta-in "$S1D"
  [ -f "$R/B2-s2/delta/mq_config.json" ] && evaluate 1 B2 "$R/B2-s2/delta" ) & PIDS+=($!)
( DATA=(--data "$D/cosmopedia-100k@4" --data "$D/ultrachat:messages@2" --data "$D/wikipedia-ja@2" --data "$D/codeparrot:content@1" --docs 60000)
  job 2 B3-s1 mq_stage1.py "${S1[@]}" "${T2[@]}" --replace all --unit block --lora-r 0 \
        --lr-schedule constant --tokens 20e6 --eval-every 1000000 --max-minutes 45
  DATA=("${LMDATA[@]}")
  job 2 B3-s2 mq_stage2.py "${S2[@]}" "${STUDY[@]}" --focus-answers 1024 --train mem --delta-in "$R/B3-s1/delta"
  [ -f "$R/B3-s2/delta/mq_config.json" ] && evaluate 2 B3 "$R/B3-s2/delta" ) & PIDS+=($!)
( job 3 B4-s2 mq_stage2.py "${S2[@]}" "${STUDY[@]}" --whole-chats --delta-in "$S1D"
  [ -f "$R/B4-s2/delta/mq_config.json" ] && evaluate 3 B4 "$R/B4-s2/delta" ) & PIDS+=($!)
# the baselines on the new tests, beside B3's stage 1 (which leaves most of GPU 2 free)
( export CUDA_VISIBLE_DEVICES=2; o="$R/A256R/suite"; mkdir -p "$o"
  python scripts/mq_lmqa.py --model "$M" --lm-eval "$L/eval/lm_eval.parquet" --choubun "$W/lmraw/choubun" \
      --student "A256R=$W/t2/deltas/A256R-s2" --out "$o/lmqa" > "$o/lmqa.log" 2>&1; log "teacher + A256R lmqa exit $?"
  python scripts/mq_assoc.py --model "$M" --student "A256R=$W/t2/deltas/A256R-s2" --pairs 1500,3000 --n-pairs-prompts 48 \
      --queries 8 --shots 4 --n-label-prompts 1 --out "$o/assoc" > "$o/assoc.log" 2>&1; log "teacher + A256R assoc exit $?" ) & PIDS+=($!)
wait "${PIDS[@]}"      # not a bare wait: that would also wait for the uploader, which never ends
for run in B1 B2 B3 B4; do
  mkdir -p "$R/table/$run"; cp -r "$R/$run/suite/." "$R/table/$run/" 2>/dev/null
  [ -d "$R/$run-s2/best_delta" ] && { mkdir -p "$R/$run-s2-best"; cp -r "$R/$run-s2/best_delta" "$R/$run-s2-best/delta"; echo "$run-s2-best" >> "$R/upload_queue.txt"; }
done
python scripts/mq_suite_table.py "$R/table" > "$R/table.md" 2> "$R/table.log"; log "table exit $?"
python - "$R" >> "$R/table.md" <<'E'
import json, sys
from pathlib import Path
R = Path(sys.argv[1])
print("\n| model | lm-eval | <2k | 2-5k | >5k | ja | en | ChouBun wiki | ChouBun edinet |\n|---|---|---|---|---|---|---|---|---|")
for f in [R / "A256R/suite/lmqa/lmqa.json"] + [R / f"{r}/suite/lmqa/lmqa.json" for r in ("B1", "B2", "B3", "B4")]:
    if not f.exists():
        continue
    for name, sets in json.loads(f.read_text())["models"].items():
        e = sets.get("lm_eval", {}); bd = e.get("by_distance", {}); bl = e.get("by_lang", {})
        g = lambda d, k: d.get(k, {}).get("acc")
        print(f"| {name} | {e.get('accuracy')} | {g(bd, '<2k')} | {g(bd, '2-5k')} | {g(bd, '>5k')} | {g(bl, 'ja')} | {g(bl, 'en')} "
              f"| {sets.get('choubun_wiki_qa', {}).get('accuracy')} | {sets.get('choubun_edinet_qa', {}).get('accuracy')} |")
E
cat "$R/table.md"
log "all runs finished"
sleep 360
touch "$R/ALL_DONE"
wait
log "uploads finished: $(cat "$R/UPLOADS_FINISHED" 2>/dev/null) deltas"
