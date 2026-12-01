#!/bin/bash
# Qwen3.8-27B pilot of T1 (docs/results/t1-2026-12-01.md): the 48 GDN layers keep the original GDN in place
# (--gdn-shared, never trained) with a new Mosaics long memory; the 16 attention layers become Mosaics blocks.
# One GPU (H200 141 GB). Stage 1 block unit, then stage 2 (cosine, best kept), each capped in tokens and minutes;
# then the long-memory ablation. Evaluation set: the P0 kinds, rebuilt with this model's tokenizer.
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
W=${W:-/workspace/q38}
REPO=${REPO:-https://github.com/Eureka-COM/QwenMosaic.git}
BRANCH=${BRANCH:-impl/full-conversion}
HFREPO=${HFREPO:-Eureka-COM/qwenmosaic-q38}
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
snapshot_download("Qwen/Qwen3.8-27B", local_dir=f"{W}/models/Qwen3.8-27B")
snapshot_download("$P0REPO", allow_patterns=["runs/evalset.json"], local_dir=f"{W}/p0")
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

M="$W/models/Qwen3.8-27B"; D="$W/data"; R="$W/runs"; ES="$R/evalset.pt"; 
# the fixed evaluation set of P0, rebuilt (deterministic) and checked against P0's checksums
if [ ! -f "$ES" ]; then
  python scripts/mq_evalset.py --model "$M" --out "$ES" --docs 60000 --holdout 512 --rows 64 --seq-len 2048 \
    --kind "cosmo=$D/cosmopedia-100k" --kind "chat=$D/ultrachat:messages" --kind "wiki-ja=$D/wikipedia-ja" \
    --kind "code=$D/codeparrot:content" --kind "finemath=$D/finemath" --kind "wiki-en=$D/wikipedia-en" \
    --kind "owm=$D/open-web-math" --trained cosmo,chat,wiki-ja,code || { log "evalset failed"; exit 1; }
fi
python - "$R/evalset.json" "$W/p0/runs/evalset.json" <<'E' || log "evalset differs from P0's (another tokenizer): going on"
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

T1=(--layout short_flat --long-key-feature plain --linear-short gdn --gdn-shared --init gdn)
S1=(--seq-len 2048 --bsz 4 --short-heads 8 --long-heads 8 --lr 1e-3 --warmup 50 --eval-rows 4 --shard-mb 1900
    --save-every-min 5 --log-every 5 --holdout-docs 512 --no-train-norms)
S2=(--seq-len 2048 --bsz 2 --short-heads 8 --long-heads 8 --train mem+lora --grad-checkpoint --positions 512
    --lr 1e-4 --warmup 20 --eval-rows 4 --shard-mb 1900 --save-every-min 5 --log-every 5 --lr-schedule cosine --keep-best)
STUDY=(--holdout-docs 512 --evalset "$ES" --evalset-rows 8 --evalset-final-rows 16)
python -c "import transformers, fla, mmllm" || { log "packages missing: stopping"; exit 1; }

job 0 Q-s1 mq_stage1.py "${S1[@]}" "${T1[@]}" --replace all --unit block --lora-r 32 --lr-schedule constant \
    --tokens ${S1_TOKENS:-6e6} --eval-every 1000000 --max-minutes ${S1_MIN:-50}
job 0 Q-s2 mq_stage2.py "${S2[@]}" "${STUDY[@]}" --delta-in "$R/Q-s1/delta" --tokens ${S2_TOKENS:-6e6} \
    --eval-every ${S2_EVAL:-250} --max-minutes ${S2_MIN:-80}
d="$R/Q-s2/best_delta"; [ -f "$d/mq_config.json" ] || d="$R/Q-s2/delta"
if [ -f "$d/mq_config.json" ]; then
  CUDA_VISIBLE_DEVICES=0 python scripts/mq_ablate_long.py --model "$M" --delta "$d" --evalset "$ES" --rows 8 \
      > "$R/Q-s2/ablate_long.json" 2> "$R/Q-s2/ablate_long.log"; log "ablate exit $?"
fi
[ -d "$R/Q-s2/best_delta" ] && { mkdir -p "$R/Q-s2-best"; cp -r "$R/Q-s2/best_delta" "$R/Q-s2-best/delta"; echo Q-s2-best >> "$R/upload_queue.txt"; }
log "all runs finished"
sleep 360                # one whole uploader cycle sees the best delta queued above before it is told to stop
touch "$R/ALL_DONE"
wait
log "uploads finished: $(cat "$R/UPLOADS_FINISHED" 2>/dev/null) deltas"
