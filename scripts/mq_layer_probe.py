#!/usr/bin/env python3
"""Which converted layer costs the most? Put one layer back at a time and measure.

docs/plan-part1-probe.md, probe ①. For the converted model (--delta) this runs:

  all      every converted layer is a Memory Mosaics block (the published model)
  orig:i   the same, except converted layer i runs as the ORIGINAL attention layer (keep_original)

and, once, the teacher (the original model). For each it measures, with no training:

  KL / NLL / top-1 agreement on held-out rows of every --data source (scored separately per source,
  so a math source gives a math-only KL), and
  MMLU accuracy on a fixed sample (--n-mmlu, always including every question of the five math
  subjects that the 2026-11-13 report found to drop the most).

A layer whose return to the original recovers much of the gap is a layer worth widening or training
more; if no single layer stands out, the loss is spread out.

    python scripts/mq_layer_probe.py --model Qwen/Qwen3.8-27B --delta QwenMosaic-27B-delta \
        --data data/cosmopedia-100k@4 --data data/finemath:text@1 --mmlu mmlu_test.parquet --out runs/probe1
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mq_bench import LETTERS, letter_scores, mmlu_prompt, read_rows  # noqa: E402
from mmllm import official  # noqa: E402
from mmllm.mosaic_qwen import _text_model, load_mosaic_qwen  # noqa: E402
from mmllm.mq_data import RowPacker, load_source  # noqa: E402
from mmllm.mq_train import Budget, Progress, Teacher, evaluate, pick_device, pick_dtype, write_json  # noqa: E402

MATH_SUBJECTS = ("abstract_algebra", "college_mathematics", "elementary_mathematics", "high_school_mathematics",
                 "high_school_statistics")


def pick_mmlu(rows: list[dict], n: int, seed: int) -> list[int]:
    math = [i for i, r in enumerate(rows) if r["subject"] in MATH_SUBJECTS]
    rest = [i for i, r in enumerate(rows) if r["subject"] not in MATH_SUBJECTS]
    rng = random.Random(seed)
    n_math = min(len(math), max(0, n // 4))
    return sorted(rng.sample(math, n_math) + rng.sample(rest, max(0, n - n_math)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--delta", required=True)
    ap.add_argument("--data", action="append", required=True, help="PATH[:field][@weight]; each is scored on its own")
    ap.add_argument("--mmlu", default=None)
    ap.add_argument("--n-mmlu", type=int, default=400)
    ap.add_argument("--eval-rows", type=int, default=8, help="held-out rows per --data source")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--layers", default="all", help="comma list of converted layers to put back one at a time, 'all' or 'none'")
    ap.add_argument("--out", required=True)
    ap.add_argument("--docs", type=int, default=60_000,
                    help="documents read per source; must match training, since the held-out ones are the last of them")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp32"])
    ap.add_argument("--max-minutes", type=float, default=None)
    args = ap.parse_args()

    device = pick_device(args.device)
    dtype = pick_dtype(args.dtype, device)
    out = Path(args.out)
    prog = Progress(out)
    budget = Budget(args.max_minutes)
    mq, tok = load_mosaic_qwen(args.model, args.delta, dtype=dtype, device=device, keep_teacher=True)
    model, text = mq.model, _text_model(mq.model)
    mq.fixed_skip()
    teacher = Teacher(mq)
    if args.layers == "all":
        layers = list(mq.layers)
    elif args.layers == "none":                 # just the converted model and the teacher (the measurement after a run)
        layers = []
    else:
        layers = [int(x) for x in args.layers.split(",")]
    prog.log("start", 0, converted=list(mq.layers), probe=layers, backends=official.backends(device))

    # held-out rows, one set per source (same packer settings as training: rows are never seen there)
    row_sets = {}
    for spec in args.data:
        src = load_source(spec, args.docs)
        packer = RowPacker(tok, [src], args.seq_len, seed=args.seed)
        row_sets[src.name] = packer.eval_rows(args.eval_rows)

    mmlu_rows, pick, letter_ids = None, [], []
    if args.mmlu:
        mmlu_rows = read_rows(args.mmlu)
        pick = pick_mmlu(mmlu_rows, args.n_mmlu, args.seed)
        letter_ids = [tok(x, add_special_tokens=False).input_ids[0] for x in LETTERS]

    def measure(name: str, keep: list[int], as_teacher: bool = False) -> dict:
        t0 = time.time()
        mq.keep_original(keep)
        res: dict = {"config": name, "kept_original": keep}
        if not as_teacher:
            for sname, rows in row_sets.items():
                m = evaluate(mq, teacher, rows, device, layer_mse=False)
                res[f"kl[{sname}]"] = round(m["kl"], 5)
                res[f"top1[{sname}]"] = round(m["top1"], 5)
                res[f"ppl_ratio[{sname}]"] = round(m["ppl_ratio"], 5)
        if mmlu_rows is not None:
            right = {"all": [0, 0], "math": [0, 0], "rest": [0, 0]}
            answers = []
            for i in pick:
                row = mmlu_rows[i]
                ids = mmlu_prompt(tok, row)
                if as_teacher:
                    with mq.teacher():
                        sc = letter_scores(model, text, ids, letter_ids, device)
                else:
                    sc = letter_scores(model, text, ids, letter_ids, device)
                a = sc.index(max(sc))
                answers.append(a)
                ok = int(a == int(row["answer"]))
                for k in ("all", "math" if row["subject"] in MATH_SUBJECTS else "rest"):
                    right[k][0] += ok; right[k][1] += 1
            for k, (r, n) in right.items():
                res[f"mmlu_{k}"] = round(r / max(n, 1), 4)
                res[f"mmlu_{k}_n"] = n
            res["mmlu_answers"] = answers
        mq.keep_original(())
        res["seconds"] = round(time.time() - t0, 1)
        prog.log("config", 0, **{k: v for k, v in res.items() if k != "mmlu_answers"})
        return res

    results = []
    results.append(measure("teacher", [], as_teacher=True))
    results.append(measure("all", []))
    write_json(out / "probe.json", {"results": results, "mmlu_pick": pick})
    for i in layers:
        if budget.exhausted():
            prog.log("stopped", 0, reason="budget")
            break
        results.append(measure(f"orig:{i}", [i]))
        write_json(out / "probe.json", {"results": results, "mmlu_pick": pick})
    write_json(out / "result.json", {"status": "done", "results": [{k: v for k, v in r.items() if k != "mmlu_answers"}
                                                                  for r in results]})
    prog.log("done", 0, configs=len(results))


if __name__ == "__main__":
    main()
