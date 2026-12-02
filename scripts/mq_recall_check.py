"""Can the teacher answer RecallInserter's facts (src/mmllm/mq_longfocus.py)? Its top-1 accuracy on the answer
tokens of a few training-like rows, and its loss there with only the last --window tokens visible (the facts are then
out of sight: the loss should be much higher, which is the signal --recall-facts gives the student).

    python scripts/mq_recall_check.py --model M --data D [--data ...] --seq-len 16384 --facts 16 --rows 8
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mmllm.mq_data import load_source, make_packer  # noqa: E402
from mmllm.mq_longfocus import RecallInserter  # noqa: E402


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", action="append", required=True)
    ap.add_argument("--seq-len", type=int, default=16384)
    ap.add_argument("--facts", type=int, default=16)
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--docs", type=int, default=20000)
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
    packer = make_packer("random", tok, [load_source(s, limit=args.docs) for s in args.data], args.seq_len, seed=5)
    ins = RecallInserter(tok, args.facts, seed=5)
    right = total = 0
    nll_full, nll_short = [], []
    for _ in range(args.rows):
        row, focus = ins.apply(packer.batch(1)[0].tolist())
        ids = torch.tensor([row], device="cuda")
        h = model.model(input_ids=ids).last_hidden_state[0]
        pos = torch.tensor(focus, device="cuda")
        logits = model.lm_head(h[pos]).float()
        tgt = ids[0, pos + 1]
        right += int((logits.argmax(-1) == tgt).sum()); total += len(focus)
        nll_full += F.cross_entropy(logits, tgt, reduction="none").tolist()
        for p, t in zip(focus, tgt.tolist()):          # the same answer with only the last `window` tokens
            s = max(0, p + 1 - args.window)
            hs = model.model(input_ids=ids[:, s:p + 1]).last_hidden_state[0, -1]
            nll_short.append(F.cross_entropy(model.lm_head(hs).float()[None], torch.tensor([t], device="cuda")).item())
    out = {"answer_tokens": total, "top1": round(right / max(total, 1), 4),
           "nll_full": round(sum(nll_full) / len(nll_full), 3), "nll_last_window": round(sum(nll_short) / len(nll_short), 3)}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
