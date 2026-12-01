"""Compare runs of the full-conversion study against the control (docs/plan-full-conversion-0p8b.md §3).

Reads the final fixed-set evaluation of each run (result.json -> eval.evalset.by_kind, written by
mq_stage1.py / mq_stage2.py with --evalset) and applies the written lines:

    improvement   relative drop of the mean KL over the trained kinds, run vs control (control = mean of
                  F0a and F0b when both are given)
    noise         |KL(F0a) - KL(F0b)| / mean(F0a, F0b): the run-to-run spread of the control
    worked        improvement >= max(10%, 3 x noise), the untrained kinds not worse by more than 2%, and
                  the 95% interval of the paired bootstrap over rows (trained kinds) not containing 0
    no effect     improvement < half of that threshold
    worse         KL up by >= 5% and >= 3 x noise

    python scripts/mq_compare.py --control F0a=runs/F0a --control F0b=runs/F0b --run A2=runs/A2 --run A3=runs/A3 \
        --out compare.json

The rows are paired: every run is evaluated on the same rows (the same evaluation set), so the
bootstrap resamples row indices and takes the same rows from both runs.
"""

import argparse
import json
import random
from pathlib import Path


def load(path: str) -> dict:
    p = Path(path)
    if p.is_dir():
        p = p / "result.json"
    res = json.loads(p.read_text())
    ev = res.get("eval", {}).get("evalset")
    if not ev or "by_kind" not in ev:
        raise SystemExit(f"{p}: no final evaluation on the fixed set (run with --evalset)")
    return {"by_kind": ev["by_kind"], "tokens": res.get("tokens"), "status": res.get("status")}


def rows_of(r: dict, kinds: list[str]) -> list[float]:
    return [v for k in kinds for v in r["by_kind"][k]["row_kl"]]


def mean(xs):
    return sum(xs) / len(xs)


def kinds_mean(r: dict, kinds: list[str]) -> float:
    return mean([r["by_kind"][k]["kl"] for k in kinds])


def bootstrap(ctrl: list[float], run: list[float], n: int = 5000, seed: int = 0) -> tuple[float, float]:
    """95% interval of the relative improvement (1 - mean(run) / mean(ctrl)) over paired rows."""
    assert len(ctrl) == len(run)
    rng = random.Random(seed)
    idx = list(range(len(ctrl)))
    vals = []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        c, r = sum(ctrl[i] for i in s), sum(run[i] for i in s)
        vals.append(1 - r / c)
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", action="append", required=True, help="NAME=RUN_DIR (one or two: F0a, F0b)")
    ap.add_argument("--run", action="append", default=[], help="NAME=RUN_DIR, repeatable")
    ap.add_argument("--trained", default=None, help="comma-separated trained kinds (default: from the evaluation set's meta, "
                    "else every kind)")
    ap.add_argument("--evalset", default=None, help="the evaluation set file, to read which kinds are trained")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ctrls = {s.split("=", 1)[0]: load(s.split("=", 1)[1]) for s in args.control}
    runs = {s.split("=", 1)[0]: load(s.split("=", 1)[1]) for s in args.run}
    kinds = list(next(iter(ctrls.values()))["by_kind"])
    if args.trained:
        trained = args.trained.split(",")
    elif args.evalset:
        import torch
        trained = torch.load(args.evalset, map_location="cpu")["meta"].get("trained") or kinds
    else:
        trained = kinds
    untrained = [k for k in kinds if k not in trained]

    c_list = list(ctrls.values())
    c_tr = mean([kinds_mean(c, trained) for c in c_list])
    c_un = mean([kinds_mean(c, untrained) for c in c_list]) if untrained else None
    noise = abs(kinds_mean(c_list[0], trained) - kinds_mean(c_list[1], trained)) / c_tr if len(c_list) == 2 else 0.0
    c_rows = [mean(v) for v in zip(*[rows_of(c, trained) for c in c_list])]
    need = max(0.10, 3 * noise)

    out = {"trained": trained, "untrained": untrained, "control": {n: {"kl_trained": round(kinds_mean(c, trained), 5),
           **({"kl_untrained": round(kinds_mean(c, untrained), 5)} if untrained else {}), "tokens": c["tokens"]}
           for n, c in ctrls.items()},
           "control_noise": round(noise, 4), "threshold": round(need, 4), "runs": {}}
    for name, r in runs.items():
        tr = kinds_mean(r, trained)
        imp = 1 - tr / c_tr
        lo, hi = bootstrap(c_rows, rows_of(r, trained))
        un = kinds_mean(r, untrained) if untrained else None
        un_change = (un / c_un - 1) if untrained else 0.0
        if imp >= need and un_change <= 0.02 and lo > 0:
            verdict = "worked"
        elif -imp >= max(0.05, 3 * noise):
            verdict = "worse"
        elif imp < need / 2:
            verdict = "no effect"
        else:
            verdict = "between"
        out["runs"][name] = {"kl_trained": round(tr, 5), "improvement": round(imp, 4), "ci95": [round(lo, 4), round(hi, 4)],
                             **({"kl_untrained": round(un, 5), "untrained_change": round(un_change, 4)} if untrained else {}),
                             "distance_to_parity_0.08": round(tr - 0.08, 4), "tokens": r["tokens"], "verdict": verdict}
    text = json.dumps(out, ensure_ascii=False, indent=1)
    print(text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
