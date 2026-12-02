#!/bin/bash
# S3 (docs/results/hz-2026-12-02.md: the students lose recall past their 2048-token training rows; the teacher keeps it
# to 32k): a long-row stage after stage 2, from HZ's H1024 (gdn_horizon 1024, best delta). One run per GPU, cosine lr
# from 5e-5, then the long memories set to 0 and recall at ~11k/16k/32k tokens on the FINAL delta (the 2k evalset that
# picks best_delta cannot see long-range gains):
#   L8     rows of 8192, 10M tokens, R2's data mix
#   L16    rows of 16384, 10M tokens, R2's data mix
#   L16W   rows of 16384, 10M tokens, a mix weighted to long documents (Wikipedia en/ja, code)
#   L16x2  rows of 16384, 20M tokens, R2's data mix
# KL terms per step are kept at R2's 4096 (--positions 2048 / 4096 for the 8k / 16k rows).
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
W=${W:-/workspace/s3}
REPO=${REPO:-https://github.com/Eureka-COM/QwenMosaic.git}
BRANCH=${BRANCH:-impl/full-conversion}
HFREPO=${HFREPO:-Eureka-COM/qwenmosaic-s3}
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
snapshot_download("Eureka-COM/qwenmosaic-hz", allow_patterns=["deltas/H1024-s2-best/*"], local_dir=f"{W}/hz")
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
api.upload_folder(repo_id="$HFREPO", folder_path=R, path_in_repo="runs", allow_patterns=["**/*.json", "**/*.jsonl", "**/*.log", "*.txt"],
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
BASE="$W/hz/deltas/H1024-s2-best"
LONGDATA=(--data "$D/wikipedia-en@3" --data "$D/wikipedia-ja@2" --data "$D/codeparrot:content@2" --data "$D/cosmopedia-100k@1" --docs 60000)
S3=(--freeze-gdn-short --lr 5e-5 --lr-schedule cosine --keep-best --eval-every 200 --delta-in "$BASE")
( job 0 L8 mq_stage2.py "${S2[@]}" "${STUDY[@]}" "${S3[@]}" --seq-len 8192 --bsz 2 --positions 2048 --tokens 10e6 ) & PIDS=($!)
( job 1 L16 mq_stage2.py "${S2[@]}" "${STUDY[@]}" "${S3[@]}" --seq-len 16384 --bsz 1 --positions 4096 --tokens 10e6 ) & PIDS+=($!)
( DATA=("${LONGDATA[@]}"); job 2 L16W mq_stage2.py "${S2[@]}" "${STUDY[@]}" "${S3[@]}" --seq-len 16384 --bsz 1 --positions 4096 --tokens 10e6 ) & PIDS+=($!)
( job 3 L16x2 mq_stage2.py "${S2[@]}" "${STUDY[@]}" "${S3[@]}" --seq-len 16384 --bsz 1 --positions 4096 --tokens 20e6 ) & PIDS+=($!)
wait "${PIDS[@]}"      # not a bare wait: that would also wait for the uploader, which never ends
log "training done"

APIDS=(); g=0
for run in L8 L16 L16W L16x2; do
  d="$R/$run/delta"
  [ -f "$d/mq_config.json" ] || { g=$((g + 1)); continue; }
  ( CUDA_VISIBLE_DEVICES=$g python scripts/mq_ablate_long.py --model "$M" --delta "$d" --evalset "$ES" --rows 16 \
        > "$R/$run/ablate_long.json" 2> "$R/$run/ablate_long.log"; log "ablate $run exit $?"
    CUDA_VISIBLE_DEVICES=$g python scripts/mq_assoc.py --model "$M" --student "$run=$d" --pairs 512,1024,1500,3000 \
        --shots 16,64 --out "$R/$run/assoc" > "$R/$run/assoc.log" 2>&1; log "assoc $run exit $?" ) & APIDS+=($!)
  g=$((g + 1))
done
wait "${APIDS[@]}"
for run in L8 L16 L16W L16x2; do                 # the best deltas (2k evalset) go up too
  [ -d "$R/$run/best_delta" ] && { mkdir -p "$R/$run-best"; cp -r "$R/$run/best_delta" "$R/$run-best/delta"; echo "$run-best" >> "$R/upload_queue.txt"; }
done
log "all runs finished"
sleep 360                # one whole uploader cycle sees the best deltas queued above before it is told to stop
touch "$R/ALL_DONE"
wait
log "uploads finished: $(cat "$R/UPLOADS_FINISHED" 2>/dev/null) deltas"
