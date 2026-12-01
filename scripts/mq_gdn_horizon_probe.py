"""How much the original model loses when its Gated DeltaNet layers forget faster: every GDN layer's per-token log
decay capped at ln(0.01)/H (what gdn_horizon=H does to T1's short memories), no training. KL(original || capped)
on the fixed evaluation set, split by position in the row, and the key-value recall of scripts/mq_assoc.py.

    python scripts/mq_gdn_horizon_probe.py --model M --evalset evalset.pt --horizons 64,256,1024 [--rows 8]

A large loss at the far positions and in recall is what the Mosaics long memories of the GDN layers would have to
make up for; no loss means the GDN does not carry anything that far and the cap takes nothing from it.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mmllm.mosaic_qwen import _gdn_decay_cap  # noqa: E402
from mmllm.mq_train import hidden_states, load_evalset  # noqa: E402

BUCKETS = [(0, 64), (64, 256), (256, 1024), (1024, 2048), (2048, 10**9)]


@torch.no_grad()
def logp_rows(model, rows, device, chunk=256):
    out = []
    for r in range(rows.shape[0]):
        h = hidden_states(model, rows[r:r + 1].to(device))[0]
        out.append(torch.cat([F.log_softmax(model.lm_head(h[i:i + chunk]).float(), -1).to(torch.bfloat16).cpu()
                              for i in range(0, h.shape[0], chunk)]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--evalset", required=True)
    ap.add_argument("--horizons", default="64,256,1024,4096")
    ap.add_argument("--rows", type=int, default=8, help="rows per kind")
    ap.add_argument("--pairs", default="32,128,512")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import mq_assoc
    device = "cuda"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device).eval()
    gdn = next(m for m in model.modules() if type(m).__name__.endswith("GatedDeltaNet"))
    evalset, _ = load_evalset(args.evalset)
    evalset = {k: v[:args.rows] for k, v in evalset.items()}
    aargs = SimpleNamespace(pairs=args.pairs, shots="", n_pairs_prompts=12, queries=8, seed=0, n_label_prompts=0)
    aargs.shots = "4"; aargs.n_label_prompts = 1        # run_model wants at least one entry; 1 prompt is cheap
    ref = {k: logp_rows(model, v, device) for k, v in evalset.items()}
    res = {"teacher_assoc": mq_assoc.run_model(model, tok, device, aargs)["pairs"], "horizons": {}}
    t0 = time.time()
    for H in [int(h) for h in args.horizons.split(",")]:
        with _gdn_decay_cap(gdn, H):
            per_kind = {}
            tot = torch.zeros(len(BUCKETS)); cnt = torch.zeros(len(BUCKETS))
            for k, rows in evalset.items():
                got = logp_rows(model, rows, device)
                kl_k = []
                for a, b in zip(ref[k], got):
                    a, b = a.float(), b.float()
                    kl = (a.exp() * (a - b)).sum(-1)          # per position
                    kl_k.append(kl.mean().item())
                    for j, (lo, hi) in enumerate(BUCKETS):
                        s = kl[lo:hi]
                        if s.numel():
                            tot[j] += s.sum(); cnt[j] += s.numel()
                per_kind[k] = round(sum(kl_k) / len(kl_k), 5)
            assoc = mq_assoc.run_model(model, tok, device, aargs)["pairs"]
        res["horizons"][H] = {"kl_by_kind": per_kind,
                              "kl_by_position": {f"{lo}-{hi if hi < 10**9 else 'end'}": round((tot[j] / cnt[j]).item(), 5)
                                                 for j, (lo, hi) in enumerate(BUCKETS) if cnt[j]},
                              "pairs": {n: v["accuracy"] for n, v in assoc.items()}}
        print(json.dumps({"H": H, **res["horizons"][H]}), flush=True)
    res["minutes"] = round((time.time() - t0) / 60, 1)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
