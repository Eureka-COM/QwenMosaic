#!/bin/bash
# Part 1 probes (docs/plan-part1-probe.md) on one rented GPU: bash vast_part1.sh
#
# Runs, in order: P1 (the layer probe of the published stage-2 weights), then R0 (control), R2, R3, R4, R5,
# each 5M tokens from the stage-2 weights followed by the same measurement. Every 5 minutes the logs and
# results (never the weights) go to the private Hugging Face repo $HFREPO. A run whose result.json exists is
# skipped, so the script can be started again after an interruption. Needs HF_TOKEN (write) in the environment.
set -uo pipefail
# the vastai/pytorch images keep torch in /venv/main, activated only for interactive shells
[ -f /venv/main/bin/activate ] && . /venv/main/bin/activate
W=${W:-/workspace/p1}
REPO=${REPO:-https://github.com/Eureka-COM/QwenMosaic.git}
BRANCH=${BRANCH:-exp/part1-probe}
HFREPO=${HFREPO:-Eureka-COM/qwenmosaic-part1-probe}
TOKENS=${TOKENS:-5e6}
mkdir -p "$W/runs"
exec > >(tee -a "$W/runs/driver.log") 2>&1
echo "[$(date -u +%FT%TZ)] start on $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

[ -d "$W/QwenMosaic" ] || git clone -q -b "$BRANCH" "$REPO" "$W/QwenMosaic"
cd "$W/QwenMosaic" && git log --oneline -1
pip install -q -e . "transformers>=5.2,<5.23" pyarrow datasets safetensors ninja accelerate flash-linear-attention huggingface_hub

python - <<E
import os
from huggingface_hub import hf_hub_download, snapshot_download, HfApi
W = "$W"
snapshot_download("Qwen/Qwen3.8-27B", local_dir=f"{W}/models/Qwen3.8-27B")
snapshot_download("Eureka-COM/QwenMosaic-27B-delta", local_dir=f"{W}/delta-s2")
for repo, f, d in [("HuggingFaceTB/cosmopedia-100k", "data/train-00000-of-00002.parquet", "cosmopedia-100k"),
                   ("HuggingFaceH4/ultrachat_200k", "data/train_sft-00000-of-00003-a3ecf92756993583.parquet", "ultrachat"),
                   ("wikimedia/wikipedia", "20231101.ja/train-00014-of-00015.parquet", "wikipedia-ja"),
                   ("codeparrot/codeparrot-clean-valid", "file-000000000054.json.gz", "codeparrot"),
                   ("HuggingFaceTB/finemath", "finemath-4plus/train-00000-of-00064.parquet", "finemath"),
                   ("cais/mmlu", "all/test-00000-of-00001.parquet", "mmlu")]:
    hf_hub_download(repo, f, repo_type="dataset", local_dir=f"{W}/data/{d}")
HfApi().create_repo("$HFREPO", private=True, exist_ok=True)
print("downloads ok")
E

M="$W/models/Qwen3.8-27B"; D="$W/data"; S2="$W/delta-s2"
BASE_DATA=(--data "$D/cosmopedia-100k@4" --data "$D/ultrachat:messages@2" --data "$D/wikipedia-ja@2" --data "$D/codeparrot:content@1")
EVAL_DATA=(--data "$D/cosmopedia-100k" --data "$D/ultrachat:messages" --data "$D/wikipedia-ja" --data "$D/codeparrot:content"
           --data "$D/finemath:text")
MEASURE=(--model "$M" "${EVAL_DATA[@]}" --docs 60000 --eval-rows 8 --mmlu "$D/mmlu/all/test-00000-of-00001.parquet" --n-mmlu 400)

hfsync() {
  python - <<E
from huggingface_hub import HfApi
HfApi().upload_folder(repo_id="$HFREPO", folder_path="$W/runs", path_in_repo="runs",
                      allow_patterns=["**/*.json", "**/*.jsonl", "**/*.log"], ignore_patterns=["**/delta/**"],
                      commit_message="progress")
E
}
( while true; do sleep 300; hfsync > /dev/null 2>&1; done ) &
SYNC_PID=$!

probe() {   # name, delta, layers
  local out="$W/runs/$1"
  [ -f "$out/result.json" ] && { echo "skip $1"; return; }
  mkdir -p "$out"
  python scripts/mq_layer_probe.py "${MEASURE[@]}" --delta "$2" --layers "$3" --out "$out" > "$out/stdout.log" 2>&1
  echo "[$(date -u +%FT%TZ)] $1 exit $?"
}

train() {   # name, extra stage-2 args...
  local name=$1; shift
  local out="$W/runs/$name"
  if [ ! -f "$out/result.json" ]; then
    mkdir -p "$out"
    python scripts/mq_stage2.py --model "$M" --delta-in "$S2" --docs 60000 --out "$out" \
      --train mem+lora --lora-r 32 --grad-checkpoint --seq-len 2048 --bsz 1 --accum 4 \
      --tokens "$TOKENS" --lr 3e-5 --warmup 20 --lr-min-ratio 0.3 --eval-every 1000000 --eval-rows 4 \
      --no-optim-save --save-every-min 100000 --shard-mb 1900 --log-every 10 --max-minutes 150 "$@" > "$out/stdout.log" 2>&1
    echo "[$(date -u +%FT%TZ)] $name train exit $?"
  fi
  probe "$name/eval" "$out/delta" none
}

probe P1 "$S2" all
train R0 "${BASE_DATA[@]}" --positions 512
train R2 "${BASE_DATA[@]}" --positions 2047
train R3 "${BASE_DATA[@]}" --data "$D/finemath:text@2" --positions 512
train R4 "${BASE_DATA[@]}" --positions 512 --mask-teacher-nll 8
train R5 "${BASE_DATA[@]}" --positions 512 --cos-weight 1

kill $SYNC_PID 2>/dev/null
date -u +%FT%TZ > "$W/runs/DONE"
hfsync
echo "[$(date -u +%FT%TZ)] all done"
if [ -n "${CONTAINER_API_KEY:-}" ] && [ -n "${CONTAINER_ID:-}" ]; then
  pip install -q vastai && vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY"
fi
