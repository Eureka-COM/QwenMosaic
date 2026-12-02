"""Why a converted model falls on MMLU (letter answer) while ARC / HellaSwag (answer text scored) hold: accuracy by
prompt length (the short memory sees 256 tokens; options beyond that must come through the long memory), the
distribution of predicted letters, and the same questions scored by answer text instead of letter.

    python scripts/mq_mmlu_probe.py --model M --mmlu mmlu-test.parquet --student NAME=DELTA ... [--n 400]
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@torch.no_grad()
def run(model, tok, items, device):
    from mmllm.mq_train import hidden_states
    letters = [tok(f" {l}", add_special_tokens=False).input_ids[0] for l in "ABCD"]
    rows = []
    for it in items:
        opts = "".join(f"\n{l}. {c}" for l, c in zip("ABCD", it["choices"]))
        ctx = (f"The following is a multiple choice question about {it['subject'].replace('_', ' ')}.\n\n"
               f"{it['question']}{opts}\nAnswer:")
        ids = tok(ctx, add_special_tokens=False).input_ids
        h = hidden_states(model, torch.tensor([ids], device=device))[0, -1]
        lg = model.lm_head(h).float()
        pred = int(lg[letters].argmax())
        # the same question, the answer text scored after "Answer:" without options (as ARC is scored)
        q = (f"The following is a question about {it['subject'].replace('_', ' ')}.\n\n{it['question']}\nAnswer:")
        q_ids = tok(q, add_special_tokens=False).input_ids
        best, best_s = 0, -1e9
        for j, c in enumerate(it["choices"]):
            a = tok(f" {c}", add_special_tokens=False).input_ids
            x = torch.tensor([q_ids + a], device=device)
            hh = hidden_states(model, x)[0, len(q_ids) - 1:-1]
            s = F.log_softmax(model.lm_head(hh).float(), -1).gather(-1, x[0, len(q_ids):, None]).sum().item() / len(a)
            if s > best_s:
                best, best_s = j, s
        rows.append({"len": len(ids), "letter_right": pred == it["answer"], "pred": "ABCD"[pred],
                     "text_right": best == it["answer"]})
    out = {"letter_acc": round(sum(r["letter_right"] for r in rows) / len(rows), 4),
           "text_acc": round(sum(r["text_right"] for r in rows) / len(rows), 4),
           "pred_letters": dict(collections.Counter(r["pred"] for r in rows))}
    for lo, hi in ((0, 128), (128, 256), (256, 10**6)):
        sub = [r for r in rows if lo <= r["len"] < hi]
        if sub:
            out[f"letter_acc_len_{lo}_{hi if hi < 10**6 else 'up'}"] = (round(sum(r["letter_right"] for r in sub) / len(sub), 4), len(sub))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmlu", required=True)
    ap.add_argument("--student", action="append", default=[])
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-teacher", action="store_true")
    ap.add_argument("--zero-long", default="", help="comma list of extra conditions: gdn, attn, all (long memories set to 0)")
    ap.add_argument("--keep-original", default="",
                    help="comma list of extra conditions: gdn, attn, all -- those layers run as the original Qwen layers "
                         "(original mixer; the MLP is the shared one, LoRA included): which replaced layers break it?")
    args = ap.parse_args()
    import pyarrow.parquet as pq
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from mmllm.mosaic_qwen import load_mosaic_qwen
    tok = AutoTokenizer.from_pretrained(args.model)
    rows = pq.read_table(args.mmlu).to_pylist()
    items = random.Random(1).sample(rows, args.n)
    res = {}
    if not args.no_teacher:
        m = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
        res["teacher"] = run(m, tok, items, "cuda"); print("teacher", json.dumps(res["teacher"]), flush=True)
        del m; torch.cuda.empty_cache()
    for spec in args.student:
        name, delta = spec.split("=", 1)
        mq, _ = load_mosaic_qwen(args.model, delta, dtype=torch.bfloat16, device="cuda", keep_teacher=bool(args.keep_original))
        mq.fixed_skip()
        res[name] = run(mq.model, tok, items, "cuda"); print(name, json.dumps(res[name]), flush=True)
        from mmllm.gdn_inject import zero_long_outputs
        saved = {i: [m.proj_out.weight.detach().clone() for m in (l.block.long_memory, l.block.cluster_memory) if m is not None]
                 for i, l in mq.layers.items()}
        for cond in [c for c in args.zero_long.split(",") if c]:
            layers = {"gdn": [i for i, l in mq.layers.items() if l.block_type == "linear_attention"],
                      "attn": [i for i, l in mq.layers.items() if l.block_type == "full_attention"],
                      "all": list(mq.layers)}[cond]
            zero_long_outputs(mq, layers)
            res[f"{name}/zero_{cond}"] = run(mq.model, tok, items, "cuda"); print(f"{name}/zero_{cond}", json.dumps(res[f"{name}/zero_{cond}"]), flush=True)
            with torch.no_grad():
                for i, l in mq.layers.items():
                    for m, w in zip([m for m in (l.block.long_memory, l.block.cluster_memory) if m is not None], saved[i]):
                        m.proj_out.weight.copy_(w)
        for cond in [c for c in args.keep_original.split(",") if c]:
            layers = {"gdn": [i for i, l in mq.layers.items() if l.block_type == "linear_attention"],
                      "attn": [i for i, l in mq.layers.items() if l.block_type == "full_attention"],
                      "all": list(mq.layers)}[cond]
            mq.keep_original(layers)
            res[f"{name}/orig_{cond}"] = run(mq.model, tok, items, "cuda"); print(f"{name}/orig_{cond}", json.dumps(res[f"{name}/orig_{cond}"]), flush=True)
            mq.keep_original(())
        Path(args.out).write_text(json.dumps(res, indent=1))
        del mq; torch.cuda.empty_cache()
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
