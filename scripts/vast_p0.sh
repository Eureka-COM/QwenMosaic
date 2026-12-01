#!/bin/bash
# P0 of the full-conversion study (docs/plan-full-conversion-0p8b.md §4) on one rented machine with 4 GPUs:
#     bash vast_p0.sh
#
# Four lanes, one GPU each, run their jobs in order:
#   lane 0  P0-11  stage 1, layer unit, constant rate, 100M tokens            -> P0-13a: stage 2, 20M, constant
#   lane 1  P0-12  stage 1, block unit (memories + FFN LoRA), 100M tokens     -> P0-13b: stage 2, 20M, constant
#   lane 2  P0-8   the recorded recipe (holdout 64), stage 1 20M + the first 10M of stage 2 (compared with the record)
#           F0e    the recorded recipe on the study's holdout and evaluation set (stage 1 20M + stage 2 40M, cosine)
#           P0-9   A0: stage 2 40M without stage 1
#   lane 3  P0-5   1 or 3 layers replaced, 3 shapes x 5 places, stage 1 2M + stage 2 5M, constant
#           P0-10  the R1 shapes (16+16, short_flat + plain key, memories' own rate) for 100 steps each
# Every 5 minutes: runs/status.json (one line per run) and the logs go to the private Hugging Face repo $HFREPO;
# each finished run's delta goes there too. A run whose result.json exists is skipped, so the script can be started
# again after an interruption. At the end, after the last upload, the instance destroys itself (DESTROY=0 keeps it).
# Needs HF_TOKEN (write) in the environment.
set -uo pipefail
[ -f /venv/main/bin/activate ] && . /venv/main/bin/activate
# an SSH session does not carry the instance's environment (HF_TOKEN, CONTAINER_ID, CONTAINER_API_KEY): take it from PID 1
if [ -z "${HF_TOKEN:-}" ] && [ -r /proc/1/environ ]; then
  while IFS= read -r -d '' kv; do
    case "$kv" in HF_TOKEN=*|CONTAINER_ID=*|CONTAINER_API_KEY=*) export "$kv" ;; esac
  done < /proc/1/environ
fi
W=${W:-/workspace/p0}
REPO=${REPO:-https://github.com/Eureka-COM/QwenMosaic.git}
BRANCH=${BRANCH:-impl/full-conversion}
HFREPO=${HFREPO:-Eureka-COM/qwenmosaic-p0}
DESTROY=${DESTROY:-1}
mkdir -p "$W/runs"
exec > >(tee -a "$W/runs/driver.log") 2>&1
log() { echo "[$(date -u +%FT%TZ)] $*"; }
log "start on $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1) x $(nvidia-smi -L | wc -l), $(nproc) CPUs"

[ -d "$W/QwenMosaic" ] || git clone -q -b "$BRANCH" "$REPO" "$W/QwenMosaic"
cd "$W/QwenMosaic" && git pull -q; git log --oneline -1
pip install -q -e . "transformers>=5.2,<5.23" pyarrow datasets safetensors ninja accelerate flash-linear-attention huggingface_hub
# keep pip from installing the vastai CLI's dependencies over torch (it is used only to destroy the instance)

python - <<E
from huggingface_hub import hf_hub_download, snapshot_download, HfApi
W = "$W"
snapshot_download("Qwen/Qwen3.5-0.8B", local_dir=f"{W}/models/Qwen3.5-0.8B")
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

M="$W/models/Qwen3.5-0.8B"; D="$W/data"; R="$W/runs"
DATA=(--data "$D/cosmopedia-100k@4" --data "$D/ultrachat:messages@2" --data "$D/wikipedia-ja@2" --data "$D/codeparrot:content@1" --docs 60000)
ES="$R/evalset.pt"
if [ ! -f "$ES" ]; then
  python scripts/mq_evalset.py --model "$M" --out "$ES" --docs 60000 --holdout 512 --rows 64 --seq-len 2048 \
    --kind "cosmo=$D/cosmopedia-100k" --kind "chat=$D/ultrachat:messages" --kind "wiki-ja=$D/wikipedia-ja" \
    --kind "code=$D/codeparrot:content" --kind "finemath=$D/finemath" --kind "wiki-en=$D/wikipedia-en" \
    --kind "owm=$D/open-web-math" --trained cosmo,chat,wiki-ja,code || { log "evalset failed"; exit 1; }
fi
STUDY=(--holdout-docs 512 --evalset "$ES" --evalset-rows 16)
S1=(--seq-len 2048 --bsz 8 --short-heads 8 --long-heads 8 --lr 1e-3 --warmup 50 --eval-rows 8 --shard-mb 1900
    --no-optim-save --save-every-min 30 --log-every 10)
S2=(--seq-len 2048 --bsz 8 --short-heads 8 --long-heads 8 --train mem+lora --lora-r 32 --grad-checkpoint --positions 512
    --lr 1e-4 --warmup 30 --eval-rows 8 --shard-mb 1900 --no-optim-save --save-every-min 30 --log-every 10)

status() {   # one line per run: the last step and the last evaluations
  python - "$R" <<'E'
import json, sys, time
from pathlib import Path
R = Path(sys.argv[1]); out = {"time_utc": time.strftime("%FT%TZ", time.gmtime()), "runs": {}}
for p in sorted(R.glob("**/progress.jsonl")):
    ev = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    last = lambda k: next((e for e in reversed(ev) if e["event"] == k), None)
    st, e, es = last("step"), last("eval"), last("evalset")
    out["runs"][str(p.parent.relative_to(R))] = {
        "state": ev[-1]["event"] if ev else None, "done": (p.parent / "result.json").exists(),
        "step": st and st["step"], "tokens": st and st.get("tokens"), "tok_per_s": st and st.get("tok_per_s"),
        "loss": st and (st.get("loss") if "loss" in st else st.get("kl")), "eval_kl": e and e.get("kl"),
        "eval_ppl_ratio": e and e.get("ppl_ratio"), "rel_mse_mean": e and e.get("rel_mse_mean"),
        "evalset_kl_trained": es and es.get("kl_trained"), "evalset_kl_untrained": es and es.get("kl_untrained"),
        "minutes": ev[-1]["elapsed_min"] if ev else None}
(R / "status.json").write_text(json.dumps(out, indent=1))
E
}
hfsync() {   # logs and results; with an argument also that run's delta
  status
  python - "$@" <<E
import sys
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(repo_id="$HFREPO", folder_path="$R", path_in_repo="runs",
                  allow_patterns=["**/*.json", "**/*.jsonl", "**/*.log"], ignore_patterns=["**/delta/**"],
                  commit_message="progress")
for run in sys.argv[1:]:
    api.upload_folder(repo_id="$HFREPO", folder_path=f"$R/{run}/delta", path_in_repo=f"deltas/{run}",
                      commit_message=f"delta {run}")
E
}
( while true; do sleep 300; hfsync > /dev/null 2>&1; done ) &
SYNC_PID=$!

job() {   # gpu name script args...: one run, skipped when it is done
  local gpu=$1 name=$2 script=$3; shift 3
  local out="$R/$name"
  if [ -f "$out/result.json" ]; then log "skip $name"; return 0; fi
  mkdir -p "$out"
  log "gpu $gpu: $name"
  CUDA_VISIBLE_DEVICES=$gpu python "scripts/$script" --model "$M" "${DATA[@]}" --out "$out" "$@" > "$out/stdout.log" 2>&1
  local rc=$?
  log "gpu $gpu: $name exit $rc"
  [ $rc -eq 0 ] && hfsync "$name" > /dev/null 2>&1
  return $rc
}

export OMP_NUM_THREADS=$(( $(nproc) / 4 > 1 ? $(nproc) / 4 : 1 )) MKL_NUM_THREADS=$(( $(nproc) / 4 > 1 ? $(nproc) / 4 : 1 ))

# Compile the official kernels once before the lanes start (each would otherwise build them at the same time).
job 0 warmup mq_stage1.py "${S1[@]}" --replace all --steps 20 --eval-every 1000000 || { log "warm-up failed"; exit 1; }
grep -o '"backends": {[^}]*}' "$R/warmup/stdout.log" | head -1

lane0() {
  job 0 P0-11-layer mq_stage1.py "${S1[@]}" "${STUDY[@]}" --replace all --unit layer --lr-schedule constant \
      --tokens 100e6 --eval-every 610
  job 0 P0-13a-from-layer mq_stage2.py "${S2[@]}" "${STUDY[@]}" --delta-in "$R/P0-11-layer/delta" --lr-schedule constant \
      --tokens 20e6 --eval-every 305
}
lane1() {
  sleep 20
  job 1 P0-12-block mq_stage1.py "${S1[@]}" "${STUDY[@]}" --replace all --unit block --lora-r 32 --lr-schedule constant \
      --tokens 100e6 --eval-every 610
  job 1 P0-13b-from-block mq_stage2.py "${S2[@]}" "${STUDY[@]}" --delta-in "$R/P0-12-block/delta" --lr-schedule constant \
      --tokens 20e6 --eval-every 305
}
lane2() {
  sleep 40
  # the recorded recipe exactly (holdout 64, the record's evaluation rows): stage 1, then stage 2 for the
  # first 10M of its 40M (the record: KL 0.672 at 9.83M on these rows)
  job 2 P0-8-s1 mq_stage1.py "${S1[@]}" --replace all --tokens 20e6 --eval-every 150
  job 2 P0-8-s2 mq_stage2.py "${S2[@]}" --delta-in "$R/P0-8-s1/delta" --tokens 40e6 --eval-every 150 --max-minutes 25
  job 2 F0e-s1 mq_stage1.py "${S1[@]}" "${STUDY[@]}" --replace all --tokens 20e6 --eval-every 610
  job 2 F0e-s2 mq_stage2.py "${S2[@]}" "${STUDY[@]}" --delta-in "$R/F0e-s1/delta" --tokens 40e6 --eval-every 610
  job 2 P0-9-A0 mq_stage2.py "${S2[@]}" "${STUDY[@]}" --replace all --tokens 40e6 --eval-every 610
}
lane3() {
  sleep 60
  local shape place layers
  for shape in base wide mmplus; do
    case $shape in
      base)   SH=(--short-heads 8 --long-heads 8) ;;
      wide)   SH=(--short-heads 16 --long-heads 16) ;;
      mmplus) SH=(--short-heads 8 --long-heads 8 --layout short_flat --long-key-feature plain) ;;
    esac
    for place in gdn1 gdn13 gdn21 attn11 gdn12-14; do
      case $place in
        gdn1) layers=1 ;; gdn13) layers=13 ;; gdn21) layers=21 ;; attn11) layers=11 ;; gdn12-14) layers=12,13,14 ;;
      esac
      job 3 "P0-5/$shape-$place-s1" mq_stage1.py "${S1[@]}" --holdout-docs 512 "${SH[@]}" --replace "layers:$layers" \
          --lr-schedule constant --tokens 2e6 --eval-every 1000000
      job 3 "P0-5/$shape-$place-s2" mq_stage2.py "${S2[@]}" "${STUDY[@]}" "${SH[@]}" \
          --delta-in "$R/P0-5/$shape-$place-s1/delta" --lr-schedule constant --tokens 5e6 --eval-every 1000000 \
          --evalset-final-rows 32
    done
  done
  # the R1 shapes, 100 steps each (P0-10): they start, save and evaluate on this machine
  job 3 P0-10/A2 mq_stage2.py "${S2[@]}" --replace all --short-heads 16 --long-heads 16 --steps 100 --eval-every 50
  job 3 P0-10/A3 mq_stage2.py "${S2[@]}" --replace all --layout short_flat --long-key-feature plain --steps 100 --eval-every 50
  job 3 P0-10/A4 mq_stage2.py "${S2[@]}" --replace all --lr-mem 3e-4 --lr-schedule constant --steps 100 --eval-every 50
}

lane0 & P0=$!; lane1 & P1=$!; lane2 & P2=$!; lane3 & P3=$!
wait $P0 $P1 $P2 $P3
log "all lanes finished"
kill $SYNC_PID 2>/dev/null
hfsync && log "final upload ok" || { log "final upload FAILED: keeping the instance"; exit 1; }
touch "$R/DONE"
if [ "$DESTROY" = "1" ] && [ -n "${CONTAINER_ID:-}" ] && [ -n "${CONTAINER_API_KEY:-}" ]; then
  log "destroying instance $CONTAINER_ID"
  pip download -q --no-deps -d /tmp/vastcli vastai >/dev/null 2>&1 && pip install -q --no-deps /tmp/vastcli/vastai-*.whl >/dev/null 2>&1
  vastai destroy instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" -y || log "destroy failed"
fi
