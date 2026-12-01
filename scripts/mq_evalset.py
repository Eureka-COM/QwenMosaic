"""The fixed evaluation set of the full-conversion study (docs/plan-full-conversion-0p8b.md, item 1).

Rows of token ids, per kind of text, written once and read by every run, so that every number
of the study comes from the same rows. Each kind is one source; its rows are packed from that
source's held-out documents (the last --holdout of the first --docs documents), exactly the
documents a training run with the same --docs and --holdout-docs never reads.

    python scripts/mq_evalset.py --model Qwen/Qwen3.5-0.8B --out evalset.pt \
        --kind cosmopedia=data/cosmopedia-100k --kind chat=data/ultrachat:messages ... \
        --trained cosmopedia,chat,wiki-ja,code --docs 60000 --holdout 512 --rows 64 --seq-len 2048

Output: a torch file {"rows": {kind: LongTensor (rows, seq_len)}, "meta": {...}} and a JSON
next to it with the description (kinds, sources, which kinds the training data contains,
token checksums).
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mmllm.mq_data import RowPacker, load_source  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="tokenizer (the base model)")
    ap.add_argument("--kind", action="append", required=True, help="NAME=PATH[:FIELD], repeatable")
    ap.add_argument("--trained", default="", help="comma-separated kinds the training data contains")
    ap.add_argument("--docs", type=int, default=60000, help="documents read per source (as in training)")
    ap.add_argument("--holdout", type=int, default=512, help="held-out documents per source (as --holdout-docs in training)")
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    rows, meta = {}, {"kinds": {}, "docs": args.docs, "holdout": args.holdout, "rows": args.rows,
                      "seq_len": args.seq_len, "seed": args.seed,
                      "trained": [k for k in args.trained.split(",") if k]}
    for spec in args.kind:
        name, src_spec = spec.split("=", 1)
        src = load_source(src_spec, args.docs)
        packer = RowPacker(tok, [src], args.seq_len, seed=0, holdout=args.holdout)
        r = packer.eval_rows(args.rows, seed=args.seed)
        rows[name] = r
        meta["kinds"][name] = {"source": src_spec, "docs_read": len(src.docs), "held_out_docs": packer.holdout[src.name],
                               "sha256": hashlib.sha256(r.numpy().tobytes()).hexdigest()[:16]}
        print(name, tuple(r.shape), meta["kinds"][name], flush=True)
    unknown = set(meta["trained"]) - set(rows)
    if unknown:
        raise SystemExit(f"--trained names kinds that are not in the set: {sorted(unknown)}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"rows": rows, "meta": meta}, out)
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
