"""lm-v0: long-memory training rows (docs/plan-lm-data-2026-12-02.md).

    python corpus/lm/build.py docs     --raw RAW --tok TOK --out OUT [--seq 8192]
    python corpus/lm/build.py prompts  --out OUT                      # passages -> generator prompts
    (python corpus/lm/generate.py ...)                                # GPU: OUT/prompts*.jsonl -> OUT/gen*.jsonl
    python corpus/lm/build.py closed   --out OUT                      # the same questions without the passage
    (python corpus/lm/generate.py ... --stage closed)
    python corpus/lm/build.py assemble --raw RAW --tok TOK --out OUT [--seq 8192]

RAW holds the downloads (corpus/lm/fetch.sh). Every row keeps plain text and tags (source, licence, language, kind,
tokens, generator, holdout), so it can be cut with any tokenizer later. Everything is a deterministic function of
the inputs and --seed.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

LICENCE = {
    "aozora": "CC-BY-4.0 (globis-university/aozorabunko-clean; public-domain works)",
    "jawiki": "CC-BY-SA-3.0 / GFDL (hpprc/jawiki)",
    "pg19": "Apache-2.0 (emozilla/pg19; public-domain books)",
    "docqa": "Apache-2.0 (Tongyi-Zhiwen/DocQA-RL-1.6K)",
    "longwriter": "Apache-2.0 (zai-org/LongWriter-6k)",
    "nemotron": "OpenMDW-1.1 (nvidia/Nemotron-SFT-Long-Context-Transduction-v1)",
    "oasst": "Apache-2.0 (llm-jp/oasst2-33k-ja)",
}
LANG = {"aozora": "ja", "jawiki": "ja", "pg19": "en"}
K_PASSAGES = 6
PASSAGE_TOKENS = 600


def holdout(doc_id: str, every: int = 20) -> bool:
    return int(hashlib.sha1(doc_id.encode()).hexdigest()[:8], 16) % every == 0


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    return re.sub(r"[\s「」『』\"'“”‘’()（）、。,.:：;；!！?？]", "", s)


def write_jsonl(path: Path, rows) -> int:
    n = 0
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def budgets(seq: int) -> tuple[int, int]:
    """Document length (Qwen tokens) for a generated row of a seq-token training row: the questions and answers take
    ~400-900 tokens and the chat template a few more."""
    return int(seq * 0.62), int(seq * 0.86)


# ── 1. documents ──

def _aozora(raw: Path):
    with gzip.open(raw / "aozora/aozora.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            meta = ast.literal_eval(r["meta"]) if isinstance(r["meta"], str) else r["meta"]
            yield {"id": "aozora:" + str(meta.get("作品ID", "")) + ":" + str(meta.get("人物ID", "")),
                   "title": meta.get("作品名", ""), "text": r["text"]}


def _jawiki(raw: Path, sh: set[str]):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(raw / "jawiki/train0.parquet")
    for b in pf.iter_batches(batch_size=1024, columns=["id", "title", "text", "is_disambiguation_page",
                                                         "is_sexual_page", "is_violent_page"]):
        for r in b.to_pylist():
            if r["is_disambiguation_page"] or r["is_sexual_page"] or r["is_violent_page"]:
                continue
            if len(r["text"]) < 6000 or in_choubun(r["text"], sh):
                continue
            yield {"id": f"jawiki:{r['id']}", "title": r["title"], "text": r["text"]}


def _pg19(raw: Path):
    import pyarrow.parquet as pq
    t = pq.read_table(raw / "pg19/train0.parquet", columns=["short_book_title", "url", "text"]).to_pylist()
    for r in t:
        yield {"id": "pg19:" + r["url"], "title": r["short_book_title"], "text": r["text"]}


def choubun_shingles(raw: Path, w: int = 24) -> set[str]:
    """24-character pieces (normalised, every 8th) of ChouBun's wiki_qa contexts. A jawiki article whose opening
    shares one is kept out of training: ChouBun is the held-out Japanese long-document test."""
    import pyarrow.parquet as pq
    out = set()
    for ctx in set(pq.read_table(raw / "choubun/wiki_qa.parquet", columns=["context"]).column("context").to_pylist()):
        c = norm(ctx)
        out.update(c[i:i + w] for i in range(0, max(1, len(c) - w), 8))
    return out


EXCLUDED = {"n": 0}


def in_choubun(text: str, sh: set[str], w: int = 24) -> bool:
    c = norm(text[:2000])
    hit = any(c[i:i + w] in sh for i in range(0, max(1, len(c) - w)))
    EXCLUDED["n"] += hit
    return hit


def cut(tok, text: str, lo: int, hi: int, rng: random.Random):
    """A piece of `text` of lo..hi tokens, starting at a paragraph boundary near the start. None if too short."""
    paras = [m.start() for m in re.finditer(r"\n", text[: len(text) // 3])]
    start = rng.choice([0] + paras[:50]) if paras else 0
    piece = text[start: start + hi * 6]
    enc = tok(piece, add_special_tokens=False, return_offsets_mapping=True)
    n = len(enc.input_ids)
    if n < lo:
        return None
    want = rng.randint(lo, min(hi, n))
    end_char = enc.offset_mapping[want - 1][1]
    nl = piece.rfind("\n", 0, end_char)
    if nl > end_char * 0.9:
        end_char = nl
    piece = piece[:end_char].strip()
    return piece, len(tok(piece, add_special_tokens=False).input_ids)


def cmd_docs(args) -> None:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tok)
    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lo, hi = budgets(args.seq)
    rng = random.Random(args.seed)
    excl = choubun_shingles(raw)
    min_chars = {"aozora": lo * 1.2, "jawiki": lo * 1.3, "pg19": lo * 3.5}
    want = {"aozora": args.per_source, "jawiki": args.per_source, "pg19": args.per_source}
    gens = {"aozora": _aozora(raw), "jawiki": _jawiki(raw, excl), "pg19": _pg19(raw)}
    docs = []
    for src, it in gens.items():
        cand = [d for d in it if len(d["text"]) >= min_chars[src]]
        rng.shuffle(cand)
        got = 0
        for d in cand:
            c = cut(tok, d["text"], lo, hi, rng)
            if c is None:
                continue
            text, n = c
            # half of each source's documents get questions (qa), the other half stay plain text
            role = "qa" if got % 3 != 2 else "plain"
            docs.append({"id": d["id"], "title": d["title"], "source": src, "lang": LANG[src], "licence": LICENCE[src],
                         "text": text, "tokens": n, "role": role, "holdout": holdout(d["id"])})
            got += 1
            if got >= want[src]:
                break
        print(json.dumps({"source": src, "candidates": len(cand), "kept": got}), flush=True)
    n = write_jsonl(out / "docs.jsonl.gz", docs)
    print(json.dumps({"docs": n, "choubun_shingles": len(excl), "jawiki_kept_out": EXCLUDED["n"]}))


# ── 2. passages and generator prompts ──

PROMPT = {
    "ja": ("次の文章だけを根拠にして、文章に書かれている具体的な事実を問う質問を1つ作り、その答えを文章中の語句そのままで"
           "短く示してください。一般常識や文章の題名からは答えられず、この文章を読まないと答えられない質問にしてください。"
           "答えは名前・数・日付・物・場所などの短い語句にしてください。\n"
           "出力は次の形のJSONだけにしてください: {{\"question\": \"...\", \"answer\": \"...\"}}\n\n文章:\n{p}"),
    "en": ("Using only the passage below, write one question about a specific fact stated in it, and its answer copied "
           "verbatim from the passage as a short phrase (a name, number, date, object or place). The question must not "
           "be answerable from general knowledge or the title; only someone who read this passage can answer it.\n"
           "Output only JSON of this form: {{\"question\": \"...\", \"answer\": \"...\"}}\n\nPassage:\n{p}"),
}
CLOSED = {
    "ja": "次の質問に、短い語句だけで答えてください。わからなければ推測で答えてください。\n\n質問: {q}",
    "en": "Answer the question below with a short phrase only. If you do not know, give your best guess.\n\nQuestion: {q}",
}


def passages(tok, text: str, rng: random.Random):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    n = len(enc.input_ids)
    span = int(n * 0.9) - PASSAGE_TOKENS
    if span <= PASSAGE_TOKENS:
        return []
    out = []
    for k in range(K_PASSAGES):                      # one passage per stratum: half of them in the first half
        a = int(span * k / K_PASSAGES)
        b = int(span * (k + 1) / K_PASSAGES)
        s = rng.randrange(a, max(a + 1, b))
        e = min(n, s + PASSAGE_TOKENS)
        c0, c1 = enc.offset_mapping[s][0], enc.offset_mapping[e - 1][1]
        out.append({"k": k, "tok_start": s, "char_start": c0, "char_end": c1, "text": text[c0:c1]})
    return out


def cmd_prompts(args) -> None:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tok)
    out = Path(args.out)
    rng = random.Random(args.seed + 1)
    rows = []
    for d in read_jsonl(out / "docs.jsonl.gz"):
        if d["role"] != "qa":
            continue
        for p in passages(tok, d["text"], rng):
            rows.append({"key": f"{d['id']}#{p['k']}", "doc": d["id"], "lang": d["lang"], **p,
                         "prompt": PROMPT[d["lang"]].format(p=p["text"])})
    print(json.dumps({"prompts": write_jsonl(out / "prompts.jsonl.gz", rows)}))


def parse_qa(text: str):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        r = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    q, a = str(r.get("question", "")).strip(), str(r.get("answer", "")).strip()
    if not q or not a or len(a) > 60 or len(q) > 300:
        return None
    return q, a


def cmd_closed(args) -> None:
    out = Path(args.out)
    rows = []
    for g in read_jsonl(out / "gen.jsonl.gz"):
        qa = parse_qa(g["out"])
        if qa is None:
            continue
        rows.append({"key": g["key"], "lang": g["lang"], "prompt": CLOSED[g["lang"]].format(q=qa[0])})
    print(json.dumps({"closed_prompts": write_jsonl(out / "closed.jsonl.gz", rows)}))


# ── 3. rows ──

TEMPLATE_A = {
    "ja": ("次の文章を読んで、最後の質問に答えてください。\n\n# 文章: {title}\n\n{doc}\n\n# 質問\n{qs}",
           "{i}. {q}", "{i}. {a}"),
    "en": ("Read the text below and answer the questions at the end.\n\n# Text: {title}\n\n{doc}\n\n# Questions\n{qs}",
           "{i}. {q}", "{i}. {a}"),
}
TEMPLATE_B = {
    "ja": ("次の文章を読んでください。このあと、内容について質問します。\n\n# 文章: {title}\n\n{doc}",
           "読みました。質問をどうぞ。"),
    "en": ("Please read the text below. I will ask you about it afterwards.\n\n# Text: {title}\n\n{doc}",
           "I have read it. Go ahead."),
}


def build_qa_row(d: dict, qas: list[dict], rng: random.Random) -> dict:
    rng.shuffle(qas)
    lang = d["lang"]
    if rng.random() < 0.5:
        user, qf, af = TEMPLATE_A[lang]
        qs = "\n".join(qf.format(i=i + 1, q=x["q"]) for i, x in enumerate(qas))
        msgs = [{"role": "user", "content": user.format(title=d["title"], doc=d["text"], qs=qs)},
                {"role": "assistant", "content": "\n".join(af.format(i=i + 1, a=x["a"]) for i, x in enumerate(qas))}]
        form = "a"
    else:
        user, ack = TEMPLATE_B[lang]
        msgs = [{"role": "user", "content": user.format(title=d["title"], doc=d["text"])},
                {"role": "assistant", "content": ack}]
        for x in qas:
            msgs += [{"role": "user", "content": x["q"]}, {"role": "assistant", "content": x["a"]}]
        form = "b"
    return {"messages": msgs, "form": form,
            "qa": [{"q": x["q"], "a": x["a"], "tok_start": x["tok_start"]} for x in qas]}


def _docqa(raw: Path, seq: int, tok):
    import pyarrow.parquet as pq
    for r in pq.read_table(raw / "docqa/train.parquet").to_pylist():
        extra = ast.literal_eval(r["extra_info"]) if isinstance(r["extra_info"], str) else r["extra_info"]
        if int(extra.get("input_length", 10 ** 9)) > seq * 0.8:
            continue
        prompt = ast.literal_eval(r["prompt"]) if isinstance(r["prompt"], str) else r["prompt"]
        gt = ast.literal_eval(r["reward_model"]) if isinstance(r["reward_model"], str) else r["reward_model"]
        user = prompt[-1]["content"]
        yield {"id": f"docqa:{r['data_source']}:{extra.get('index')}",
               "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": str(gt["ground_truth"])}]}


def _longwriter(raw: Path, seq: int):
    for i, r in enumerate(read_jsonl(raw / "longwriter/long.jsonl")):
        m = r["messages"]
        m = ast.literal_eval(m) if isinstance(m, str) else m
        if sum(len(x["content"]) for x in m) > seq * 2.5:
            continue
        yield {"id": f"longwriter:{i}", "messages": [{"role": x["role"], "content": x["content"]} for x in m]}


def _nemotron(raw: Path, seq: int):
    with open(raw / "nemotron/part.jsonl", encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                break                      # the partial download ends mid-line
            if r["metadata"]["target_tokens"] > seq // 2:
                continue
            yield {"id": "nemotron:" + r["metadata"]["uuid"], "messages": r["messages"]}


def _oasst(raw: Path):
    for i, r in enumerate(read_jsonl(raw / "oasst/oasst2-33k-ja.jsonl")):
        m = r.get("conversations") or r.get("messages")
        if not m:
            continue
        yield {"id": f"oasst:{i}", "messages": [{"role": {"human": "user", "gpt": "assistant"}.get(x.get("from"), x.get("role")),
                                                 "content": x.get("value", x.get("content", ""))} for x in m]}


def _write_parquet(path: Path, rows: list[dict]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path, compression="zstd")


def cmd_assemble(args) -> None:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tok)
    raw, out = Path(args.raw), Path(args.out)
    rng = random.Random(args.seed + 2)
    docs = {d["id"]: d for d in read_jsonl(out / "docs.jsonl.gz")}
    passages_by_key = {p["key"]: p for p in read_jsonl(out / "prompts.jsonl.gz")}
    closed = {}
    if (out / "closed_gen.jsonl.gz").exists():
        closed = {g["key"]: g["out"] for g in read_jsonl(out / "closed_gen.jsonl.gz")}
    stats = {"generated": 0, "unparsed": 0, "not_in_passage": 0, "closed_book_right": 0, "kept": 0}
    by_doc: dict[str, list] = {}
    generator = None
    for g in read_jsonl(out / "gen.jsonl.gz"):
        stats["generated"] += 1
        generator = g.get("model", generator)
        qa = parse_qa(g["out"])
        if qa is None:
            stats["unparsed"] += 1
            continue
        q, a = qa
        p = passages_by_key[g["key"]]
        if norm(a) == "" or norm(a) not in norm(p["text"]):
            stats["not_in_passage"] += 1
            continue
        cb = closed.get(g["key"])
        if cb is not None and norm(a) and norm(a) in norm(re.sub(r"<think>.*?</think>", "", cb, flags=re.S)):
            stats["closed_book_right"] += 1
            continue
        stats["kept"] += 1
        by_doc.setdefault(p["doc"], []).append({"q": q, "a": a, "tok_start": p["tok_start"]})
    train, held = {"qa": [], "plain": [], "docqa": [], "longwriter": [], "nemotron": [], "oasst": []}, []
    for doc_id, qas in sorted(by_doc.items()):
        if len(qas) < 3:
            continue
        d = docs[doc_id]
        r = build_qa_row(d, qas, rng)
        r.update({"id": doc_id, "source": d["source"], "lang": d["lang"], "licence": d["licence"], "kind": "qa",
                  "doc_tokens": d["tokens"], "generator": generator})
        (held if d["holdout"] else train["qa"]).append(r)
    for d in docs.values():
        if d["role"] == "plain" and not d["holdout"]:
            train["plain"].append({"text": d["text"], "id": d["id"], "source": d["source"], "lang": d["lang"],
                                   "licence": d["licence"], "kind": "plain", "doc_tokens": d["tokens"]})
    for name, it in (("docqa", _docqa(raw, args.seq, tok)), ("longwriter", _longwriter(raw, args.seq)),
                     ("nemotron", _nemotron(raw, args.seq)), ("oasst", _oasst(raw))):
        rows = list(it)
        rng.shuffle(rows)
        for r in rows[: args.max_extra]:
            r.update({"source": name, "licence": LICENCE[name], "kind": name})
            train[name].append(r)
    manifest = {"seq": args.seq, "seed": args.seed, "generator": generator, "filter": stats,
                "train": {k: len(v) for k, v in train.items()}, "eval_qa": len(held),
                "licences": LICENCE, "plan": "docs/plan-lm-data-2026-12-02.md"}
    for k, v in train.items():
        if v:
            _write_parquet(out / f"train/{k}.parquet", v)
    _write_parquet(out / "eval/lm_eval.parquet", held)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps(manifest, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["docs", "prompts", "closed", "assemble"])
    ap.add_argument("--raw", default="raw")
    ap.add_argument("--tok", default="tok")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq", type=int, default=8192, help="training row length the documents are cut for")
    ap.add_argument("--per-source", type=int, default=1200, help="documents per long-document source")
    ap.add_argument("--max-extra", type=int, default=3000, help="rows per ready-made source")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"docs": cmd_docs, "prompts": cmd_prompts, "closed": cmd_closed, "assemble": cmd_assemble}[args.cmd](args)


if __name__ == "__main__":
    main()
