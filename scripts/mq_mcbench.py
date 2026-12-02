"""Short multiple-choice benchmarks by log-likelihood (zero-shot), for the teacher and converted students: ARC-Easy,
ARC-Challenge, HellaSwag (length-normalized), MMLU (letter answer). A sanity check that a conversion keeps
ordinary short-context ability, not a leaderboard number. (scripts/mq_bench.py is the chat-format MMLU/GSM8K check of the 27B plan; this one is plain-text and needs no generation cache.)

    python scripts/mq_mcbench.py --model M --data-dir DIR --student NAME=DELTA ... --out DIR [--n 300] [--no-teacher]

DIR holds ARC-Easy-test.parquet, ARC-Challenge-test.parquet, hellaswag-validation.parquet, mmlu-test.parquet
(allenai/ai2_arc, Rowan/hellaswag, cais/mmlu "all").
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def load_items(d: Path, n: int, seed: int) -> dict[str, list[tuple[str, list[str], int, bool]]]:
    """{bench: [(context, choices, right index, length-normalize)]}"""
    import pyarrow.parquet as pq
    rng = random.Random(seed)
    out = {}
    for name in ("ARC-Easy", "ARC-Challenge"):
        rows = pq.read_table(d / f"{name}-test.parquet").to_pylist()
        items = []
        for r in rows:
            labels = list(r["choices"]["label"])
            if r["answerKey"] not in labels:
                continue
            items.append((f"Question: {r['question']}\nAnswer:", [f" {t}" for t in r["choices"]["text"]],
                          labels.index(r["answerKey"]), False))
        out[name] = rng.sample(items, min(n, len(items)))
    rows = pq.read_table(d / "hellaswag-validation.parquet").to_pylist()
    clean = lambda t: re.sub(r"\[.*?\]", "", t.replace(" [title]", ". ")).replace("  ", " ").strip()
    items = [(clean(r["activity_label"] + ": " + r["ctx"]), [" " + clean(e) for e in r["endings"]], int(r["label"]), True)
             for r in rows]
    out["HellaSwag"] = rng.sample(items, min(n, len(items)))
    rows = pq.read_table(d / "mmlu-test.parquet").to_pylist()
    items = []
    for r in rows:
        opts = "".join(f"\n{l}. {c}" for l, c in zip("ABCD", r["choices"]))
        ctx = f"The following is a multiple choice question about {r['subject'].replace('_', ' ')}.\n\n{r['question']}{opts}\nAnswer:"
        items.append((ctx, [" A", " B", " C", " D"], int(r["answer"]), False))
    out["MMLU"] = rng.sample(items, min(n, len(items)))
    jp = d / "jcqa-validation.parquet"
    if jp.exists():                                   # JCommonsenseQA (sbintuitions/JCommonsenseQA), answer text scored
        rows = pq.read_table(jp).to_pylist()
        items = [(f"質問: {r['question']}\n答え:", [f" {r[f'choice{i}']}" for i in range(5)], int(r["label"]), False)
                 for r in rows]
        out["JCQA"] = rng.sample(items, min(n, len(items)))
    return out


@torch.no_grad()
def score(model, tok, items, device) -> dict:
    from mmllm.mq_train import hidden_states
    res = {}
    for bench, its in items.items():
        right = 0
        for ctx, choices, good, norm in its:
            c_ids = tok(ctx, add_special_tokens=False).input_ids
            best, best_s = 0, -1e9
            for j, ch in enumerate(choices):
                a_ids = tok(ch, add_special_tokens=False).input_ids
                ids = torch.tensor([c_ids + a_ids], device=device)
                h = hidden_states(model, ids)[0, len(c_ids) - 1:-1]
                lp = F.log_softmax(model.lm_head(h).float(), -1).gather(-1, ids[0, len(c_ids):, None]).sum().item()
                s = lp / max(1, len(ch)) if norm else lp
                if s > best_s:
                    best, best_s = j, s
            right += int(best == good)
        res[bench] = round(right / len(its), 4)
        print(json.dumps({"bench": bench, "accuracy": res[bench], "n": len(its)}), flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--student", action="append", default=[], help="NAME=DELTA_DIR")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-teacher", action="store_true")
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from mmllm.mosaic_qwen import load_mosaic_qwen
    device = "cuda"
    tok = AutoTokenizer.from_pretrained(args.model)
    items = load_items(Path(args.data_dir), args.n, args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    result = {"args": vars(args), "models": {}}
    save = lambda: (out / "bench.json").write_text(json.dumps(result, indent=1))
    t0 = time.time()
    if not args.no_teacher:
        print("== teacher", flush=True)
        m = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device).eval()
        result["models"]["teacher"] = score(m, tok, items, device)
        del m; torch.cuda.empty_cache(); save()
    for spec in args.student:
        name, delta = spec.split("=", 1)
        print("==", name, flush=True)
        mq, _ = load_mosaic_qwen(args.model, delta, dtype=torch.bfloat16, device=device)
        mq.fixed_skip()
        result["models"][name] = score(mq.model, tok, items, device)
        del mq; torch.cuda.empty_cache(); save()
    result["minutes"] = round((time.time() - t0) / 60, 1)
    save()


if __name__ == "__main__":
    main()
