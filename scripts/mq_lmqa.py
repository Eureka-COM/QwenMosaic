"""Long-document question answering, scored by teacher forcing (docs/plan-lm-data-2026-12-02.md section 4).

    python scripts/mq_lmqa.py --model M --lm-eval OUT/eval/lm_eval.parquet --choubun RAW/choubun \
        --student NAME=DELTA ... --out DIR [--no-teacher] [--max-len 16384]

lm-eval: the held-out generated rows (questions written from passages of documents never trained on). Every
answer is exact when each of its content tokens is the model's top prediction, given the whole conversation
before it. Reported overall and by distance from the passage to the end of the document (Qwen tokens):
<2k, 2-5k, >5k.
ChouBun (SakanaAI, Japanese long documents, wiki_qa and edinet_qa): the document and the question in one user
turn, the first gold answer as the assistant turn, scored the same way; only items whose rendered length fits
--max-len.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

BUCKETS = [(0, 2000, "<2k"), (2000, 5000, "2-5k"), (5000, 10 ** 9, ">5k")]
CHOUBUN_USER = "次の文章を読んで、最後の質問に短く答えてください。\n\n{ctx}\n\n質問: {q}"


def _char_spans_to_tokens(offsets, spans):
    out = []
    for s, e in spans:
        out.append([i for i, (a, b) in enumerate(offsets) if a < e and b > s])
    return out


def lm_eval_items(tok, path: str, max_len: int, limit: int):
    import pyarrow.parquet as pq
    rows = pq.read_table(path).to_pylist()
    items = []
    for r in rows[:limit or None]:
        msgs = [{"role": m["role"], "content": m["content"]} for m in r["messages"]]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        spans, dists = [], []
        if r["form"] == "a":
            last = msgs[-1]["content"]
            base = text.rfind(last)
            at = 0
            for i, x in enumerate(r["qa"]):            # the assistant lists "1. a" ... in the order of the questions
                k = last.find(f"{i + 1}. {x['a']}", at)
                if k < 0:
                    continue
                s = base + k + len(f"{i + 1}. ")
                spans.append((s, s + len(x["a"])))
                dists.append(r["doc_tokens"] - x["tok_start"])
                at = k + 1
        else:
            at = text.find(msgs[1]["content"]) + 1
            for x in r["qa"]:
                q = text.find(x["q"], at)
                k = text.find(x["a"], q + len(x["q"]))
                if q < 0 or k < 0:
                    continue
                spans.append((k, k + len(x["a"])))
                dists.append(r["doc_tokens"] - x["tok_start"])
                at = k + len(x["a"])
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        if len(enc.input_ids) > max_len or not spans:
            continue
        items.append({"ids": list(enc.input_ids), "answers": _char_spans_to_tokens(enc.offset_mapping, spans),
                      "dist": dists, "lang": r["lang"], "form": r["form"], "id": r["id"]})
    return items


def choubun_items(tok, folder: str, max_len: int):
    import pyarrow.parquet as pq
    out = {}
    for name in ("wiki_qa", "edinet_qa"):
        f = Path(folder) / f"{name}.parquet"
        if not f.exists():
            continue
        items = []
        for r in pq.read_table(f).to_pylist():
            a = r["answers"][0]
            msgs = [{"role": "user", "content": CHOUBUN_USER.format(ctx=r["context"], q=r["input"])},
                    {"role": "assistant", "content": a}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            k = text.rfind(a)
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            if len(enc.input_ids) > max_len:
                continue
            items.append({"ids": list(enc.input_ids), "answers": _char_spans_to_tokens(enc.offset_mapping, [(k, k + len(a))]),
                          "dist": [len(enc.input_ids)], "lang": "ja", "form": name, "id": r["_id"]})
        out[name] = items
    return out


@torch.no_grad()
def score(model, tok, items, device) -> dict:
    from mq_assoc import logits_at
    right, total = 0, 0
    by_b = {b[2]: [0, 0] for b in BUCKETS}
    by_lang: dict[str, list[int]] = {}
    for it in items:
        ids = it["ids"]
        toks = [[t for t in ans if t >= 1 and tok.decode([ids[t]]).strip() != ""] for ans in it["answers"]]
        pos = sorted({t - 1 for ans in toks for t in ans})
        if not pos:
            continue
        lg = logits_at(model, ids, device, torch.tensor(pos, device=device))
        pred = dict(zip(pos, lg.argmax(-1).tolist()))
        for ans, d in zip(toks, it["dist"]):
            if not ans:
                continue
            ok = int(all(pred[t - 1] == ids[t] for t in ans))
            right += ok; total += 1
            for lo, hi, name in BUCKETS:
                if lo <= d < hi:
                    by_b[name][0] += ok; by_b[name][1] += 1
            by_lang.setdefault(it["lang"], [0, 0])
            by_lang[it["lang"]][0] += ok; by_lang[it["lang"]][1] += 1
    acc = lambda x: round(x[0] / x[1], 4) if x[1] else None
    return {"accuracy": acc([right, total]), "answers": total,
            "by_distance": {k: {"acc": acc(v), "n": v[1]} for k, v in by_b.items()},
            "by_lang": {k: {"acc": acc(v), "n": v[1]} for k, v in by_lang.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lm-eval", default=None)
    ap.add_argument("--choubun", default=None, help="folder with wiki_qa.parquet / edinet_qa.parquet")
    ap.add_argument("--student", action="append", default=[], help="NAME=DELTA_DIR")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--limit", type=int, default=0, help="lm-eval rows (0 = all)")
    ap.add_argument("--no-teacher", action="store_true")
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    sets = {}
    if args.lm_eval:
        sets["lm_eval"] = lm_eval_items(tok, args.lm_eval, args.max_len, args.limit)
    if args.choubun:
        sets.update({f"choubun_{k}": v for k, v in choubun_items(tok, args.choubun, args.max_len).items()})
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    result = {"args": vars(args), "items": {k: len(v) for k, v in sets.items()}, "models": {}}
    save = lambda: (out / "lmqa.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    t0 = time.time()

    def run(name, model):
        result["models"][name] = {}
        for k, items in sets.items():
            r = score(model, tok, items, device)
            result["models"][name][k] = r
            print(json.dumps({"model": name, "set": k, **r}, ensure_ascii=False), flush=True)
            save()

    if not args.no_teacher:
        m = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device).eval()
        run("teacher", m)
        del m
        if device == "cuda":
            torch.cuda.empty_cache()
    from mmllm.mosaic_qwen import load_mosaic_qwen
    for spec in args.student:
        name, delta = spec.split("=", 1)
        mq, _ = load_mosaic_qwen(args.model, delta, dtype=torch.bfloat16, device=device)
        mq.fixed_skip()
        run(name, mq.model)
        del mq
        if device == "cuda":
            torch.cuda.empty_cache()
    result["minutes"] = round((time.time() - t0) / 60, 1)
    save()


if __name__ == "__main__":
    main()
