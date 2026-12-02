#!/bin/bash
# The evaluation suite (docs/results/eval-2026-12-02.md: one table, every model next to the teacher) on one 4-GPU
# machine. Models: P0-13b (all-MM, block-wise), R1 L1 (all-MM, layer-wise), T1's C-all-s2 (all-MM control of T1),
# T1-all-s1 / -s2 (GDN copied; after stage 1 / 2), R2 D, HZ H1024, LF LC. Per model, on one GPU:
#   mq_ablate_long.py   KL / PPL (7 kinds, Japanese included) as trained and with GDN / attention long memories at 0
#   mq_mcbench.py       ARC-E, ARC-C, HellaSwag, MMLU (letter), JCommonsenseQA
#   mq_mmlu_probe.py    MMLU letter vs answer text, letter share, by prompt length; with GDN / attention long memories at 0
#   mq_assoc.py         key-value recall at 16k / 32k (48 prompts x 8 queries)
#   mq_ruler.py         one target among 16 needles in book text, 4k / 16k / 32k (48 samples)
# The teacher runs the same (where it applies). A queue: each GPU takes the next model when it is free.
# Results go to the private HF repo $HFREPO (runs/), with the table (scripts/mq_suite_table.py) at the end.
set -uo pipefail
[ -f /venv/main/bin/activate ] && . /venv/main/bin/activate
if [ -z "${HF_TOKEN:-}" ] && [ -r /proc/1/environ ]; then
  while IFS= read -r -d '' kv; do case "$kv" in HF_TOKEN=*) export "$kv" ;; esac; done < /proc/1/environ
fi
W=${W:-/workspace/suite}
REPO=${REPO:-https://github.com/Eureka-COM/QwenMosaic.git}
BRANCH=${BRANCH:-impl/full-conversion}
HFREPO=${HFREPO:-Eureka-COM/qwenmosaic-suite}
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
for repo, pat in [("Eureka-COM/qwenmosaic-p0", "P0-13b-from-block"), ("Eureka-COM/qwenmosaic-r1", "L1"),
                  ("Eureka-COM/qwenmosaic-t1", "C-all-s2"), ("Eureka-COM/qwenmosaic-t1", "T1-all-s1"),
                  ("Eureka-COM/qwenmosaic-t1", "T1-all-s2"), ("Eureka-COM/qwenmosaic-r2", "D-s2-best"),
                  ("Eureka-COM/qwenmosaic-hz", "H1024-s2-best"), ("Eureka-COM/qwenmosaic-lf", "LC")]:
    snapshot_download(repo, allow_patterns=[f"deltas/{pat}/*"], local_dir=f"{W}/deltas_src")
for repo, f, name in [("allenai/ai2_arc", "ARC-Easy/test-00000-of-00001.parquet", "ARC-Easy-test.parquet"),
                      ("allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet", "ARC-Challenge-test.parquet"),
                      ("Rowan/hellaswag", "data/validation-00000-of-00001.parquet", "hellaswag-validation.parquet"),
                      ("cais/mmlu", "all/test-00000-of-00001.parquet", "mmlu-test.parquet"),
                      ("sbintuitions/JCommonsenseQA", "data/validation-00000-of-00001.parquet", "jcqa-validation.parquet"),
                      ("emozilla/pg19", "data/test-00000-of-00001-29a571947c0b5ccc.parquet", "pg19-test.parquet")]:
    import shutil, os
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
PIDS=()

R="$W/runs"; SR="$W/deltas_src/deltas"; B="$W/bench"
MODELS=(teacher P0-13b-from-block L1 C-all-s2 T1-all-s1 T1-all-s2 D-s2-best H1024-s2-best LC)
printf "%s\n" "${MODELS[@]}" > "$R/queue.txt"
uploader() {
  while true; do
    python - <<P > /dev/null 2>&1
from huggingface_hub import HfApi
HfApi().create_repo("$HFREPO", private=True, exist_ok=True)
HfApi().upload_folder(repo_id="$HFREPO", folder_path="$R", path_in_repo="runs", allow_patterns=["*.json", "*.log", "*.md", "*.txt", "**/*.json", "**/*.log"], commit_message="progress")
P
    [ -f "$R/ALL_DONE" ] && { touch "$R/UPLOADS_FINISHED"; break; }
    sleep 240
  done
}
uploader &
next_model() { ( flock 9; m=$(head -1 "$R/queue.txt"); [ -n "$m" ] && sed -i 1d "$R/queue.txt"; echo "$m" ) 9>"$R/queue.lock"; }
evaluate() {   # gpu name
  local g=$1 n=$2 o="$R/$2" st=() nt=()
  mkdir -p "$o"
  if [ "$n" = teacher ]; then nt=(); else st=(--student "$n=$SR/$n"); nt=(--no-teacher); fi
  export CUDA_VISIBLE_DEVICES=$g
  if [ "$n" != teacher ]; then
    python scripts/mq_ablate_long.py --model "$M" --delta "$SR/$n" --evalset "$ES" --rows 16 > "$o/ablate_long.json" 2> "$o/ablate.log"; log "$n ablate exit $?"
  fi
  python scripts/mq_mcbench.py --model "$M" --data-dir "$B" "${st[@]}" "${nt[@]}" --n 300 --out "$o/bench" > "$o/bench.log" 2>&1; log "$n bench exit $?"
  python scripts/mq_mmlu_probe.py --model "$M" --mmlu "$B/mmlu-test.parquet" --n 400 "${st[@]}" "${nt[@]}" \
      $([ "$n" != teacher ] && echo --zero-long gdn,attn) --out "$o/mmlu.json" > "$o/mmlu.log" 2>&1; log "$n mmlu exit $?"
  python scripts/mq_assoc.py --model "$M" "${st[@]}" "${nt[@]}" --pairs 1500,3000 --n-pairs-prompts 48 --queries 8 --shots 4 \
      --n-label-prompts 1 --out "$o/assoc" > "$o/assoc.log" 2>&1; log "$n assoc exit $?"
  python scripts/mq_ruler.py --model "$M" --haystack "$B/pg19-test.parquet" "${st[@]}" "${nt[@]}" --tasks niah_multikey \
      --samples 48 --out "$o/ruler" > "$o/ruler.log" 2>&1; log "$n ruler exit $?"
}
worker() {   # gpu
  while true; do
    local n; n=$(next_model); [ -z "$n" ] && break
    log "gpu $1: $n"
    evaluate "$1" "$n"
    log "gpu $1: $n done"
  done
}
python -c "import transformers, fla, mmllm" || { log "packages missing: stopping"; exit 1; }
for g in 0 1 2 3; do worker $g & PIDS+=($!); done
wait "${PIDS[@]}"
python scripts/mq_suite_table.py "$R" > "$R/table.md" 2> "$R/table.log"; log "table exit $?"
cat "$R/table.md"
log "all done"
sleep 30
touch "$R/ALL_DONE"
wait
log "uploads finished"
