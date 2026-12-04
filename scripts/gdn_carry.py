"""Can a chat model's own Gated DeltaNet layers carry facts from one conversation to the next, with no training?

    python scripts/gdn_carry.py --model Qwen/Qwen3.5-0.8B --docs docs.jsonl.gz --out DIR \
        [--lengths 1000,4000,16000] [--n 50] [--slow 1,0.3,0.1,0.03]

Previous conversation P: the user pastes a document (lm-v0 documents: PG-19 in English, Aozora Bunko in Japanese)
with 4 invented facts placed at random in it, the assistant acknowledges. Next conversation Q: a new chat that asks
for one of the facts. Answers are generated greedily (16 tokens, thinking off) and scored right when they contain the
fact's value. Conditions:
  T            P and Q in one conversation (the upper bound: the model reads everything)
  B            Q alone (the lower bound: nothing remembered)
  carry_s      P is read once; only the GDN layers' states (recurrent and convolution) are kept; Q starts a new chat
               with those states and an empty attention cache. s scales every GDN layer's decay rate while P is read
               (A_log + ln s): s = 1 is the model as trained, s < 1 forgets more slowly (half-life x 1/s).
G = (S - B) / (T - B) per condition. Progress lines go to OUT/progress.jsonl.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import gzip
import json
import math
import random
import time
from pathlib import Path

import torch

FACTS = {
    "en": [("the access code of {n}'s locker", "{d4}"), ("the city {n} moved to last spring", "{city}"),
           ("the name of {n}'s cat", "{pet}"), ("the room number of {n}'s office", "{d3}"),
           ("the colour of {n}'s bicycle", "{colour}"), ("the year {n} started at the bakery", "{year}")],
    "ja": [("{n}さんのロッカーの暗証番号", "{d4}"), ("{n}さんが去年の春に引っ越した町", "{city}"),
           ("{n}さんの猫の名前", "{pet}"), ("{n}さんの部屋番号", "{d3}"),
           ("{n}さんの自転車の色", "{colour}"), ("{n}さんがパン屋で働き始めた年", "{year}")],
}
NAMES = {"en": ["Orvel", "Kesta", "Talmin", "Brisa", "Quenby", "Hollis", "Marivo", "Senna", "Dovik", "Yarrow"],
         "ja": ["真鍋", "黒須", "柚木", "早乙女", "九条", "日向", "朱雀", "鴨下", "水城", "芦屋"]}
VALS = {"city": {"en": ["Larkford", "Pemberly", "Ostwick", "Varnhold", "Quillsby"],
                 "ja": ["鳴瀬町", "白鷺町", "霧島台", "桐生野", "翠川"]},
        "pet": {"en": ["Mochi", "Biscuit", "Tango", "Pippin", "Juniper"], "ja": ["こはく", "だいふく", "ぽんず", "きなこ", "みたらし"]},
        "colour": {"en": ["teal", "maroon", "ochre", "lilac", "olive"], "ja": ["若草色", "えんじ色", "藤色", "山吹色", "群青色"]}}
SAY = {"en": "By the way, {k} is {v}.", "ja": "ちなみに、{k}は{v}です。"}
ASK = {"en": "What is {k}? Answer with the value only.", "ja": "{k}は何ですか。答えだけを書いてください。"}
PASTE = {"en": "Please read this text.\n\n{doc}", "ja": "次の文章を読んでください。\n\n{doc}"}
ACK = {"en": "I have read it.", "ja": "読みました。"}


def make_item(rng, doc_text, lang, tok, length):
    ids = tok(doc_text, add_special_tokens=False).input_ids[:length]
    pieces = [tok.decode(ids[i * len(ids) // 5:(i + 1) * len(ids) // 5]) for i in range(5)]
    facts = []
    for j, (k, v) in enumerate(rng.sample(FACTS[lang], 4)):
        name = rng.choice(NAMES[lang])
        val = v.format(d4=f"{rng.randrange(1000, 10000)}", d3=f"{rng.randrange(100, 1000)}",
                       year=f"{rng.randrange(1961, 2019)}", **{x: rng.choice(VALS[x][lang]) for x in VALS})
        facts.append((k.format(n=name), val))
    text = pieces[0]
    for j in range(4):                                   # one fact after each of the first four fifths
        text += "\n" + SAY[lang].format(k=facts[j][0], v=facts[j][1]) + "\n" + pieces[j + 1]
    q = rng.randrange(4)
    return {"lang": lang, "length": length, "doc": text, "key": facts[q][0], "value": facts[q][1], "slot": q}


def chat_ids(tok, msgs, gen=True):
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen, enable_thinking=False)
    return tok(s, add_special_tokens=False, return_tensors="pt").input_ids


@contextlib.contextmanager
def slow_decay(model, s):
    """Scale every GDN layer's decay rate by s (A_log + ln s); s = 1 leaves the model as it is."""
    mods = [m for m in model.modules() if hasattr(m, "A_log") and hasattr(m, "dt_bias")]
    if s == 1:
        yield
        return
    saved = [m.A_log.data.clone() for m in mods]
    for m in mods:
        m.A_log.data += math.log(s)
    try:
        yield
    finally:
        for m, a in zip(mods, saved):
            m.A_log.data.copy_(a)


@torch.no_grad()
def greedy(model, tok, ids, cache, max_new=16):
    out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    cache = out.past_key_values
    nxt = out.logits[:, -1:].argmax(-1)
    got = []
    for _ in range(max_new):
        t = nxt.item()
        if t in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")):
            break
        got.append(t)
        out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        nxt = out.logits[:, -1:].argmax(-1)
    return tok.decode(got)


def gdn_only(cache, config):
    """A new cache that keeps only the linear-attention (GDN) layers' states of `cache`; attention layers empty."""
    from transformers import DynamicCache
    new = DynamicCache(config=config)
    for i, (src, dst) in enumerate(zip(cache.layers, new.layers)):
        if type(src).__name__ == "LinearAttentionLayer":
            new.layers[i] = copy.deepcopy(src)
    return new


@torch.no_grad()
def run_item(model, tok, it, slows, dev):
    paste = [{"role": "user", "content": PASTE[it["lang"]].format(doc=it["doc"])},
             {"role": "assistant", "content": ACK[it["lang"]]}]
    ask = [{"role": "user", "content": ASK[it["lang"]].format(k=it["key"])}]
    res = {}
    res["T"] = greedy(model, tok, chat_ids(tok, paste + ask).to(dev), None)
    res["B"] = greedy(model, tok, chat_ids(tok, ask).to(dev), None)
    p_ids = chat_ids(tok, paste, gen=False).to(dev)
    for s in slows:
        with slow_decay(model, s):
            c = model(input_ids=p_ids, use_cache=True).past_key_values
        res[f"carry_{s}"] = greedy(model, tok, chat_ids(tok, ask).to(dev), gdn_only(c, model.config))
    return res, p_ids.shape[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--docs", required=True, help="lm-v0 docs.jsonl.gz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default="1000,4000,16000")
    ap.add_argument("--n", type=int, default=50, help="items per language and length")
    ap.add_argument("--slow", default="1,0.3,0.1,0.03")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16 if dev == "cuda" else torch.float32)
    model = model.to(dev).eval()
    slows = [float(x) for x in args.slow.split(",")]
    docs = {"en": [], "ja": []}
    for line in gzip.open(args.docs, "rt", encoding="utf-8"):
        d = json.loads(line)
        if d["source"] == "pg19":
            docs["en"].append(d["text"])
        elif d["source"] == "aozora":
            docs["ja"].append(d["text"])
    rng = random.Random(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    prog = out / "progress.jsonl"
    rows, t0 = [], time.time()
    for L in [int(x) for x in args.lengths.split(",")]:
        for lang in ("en", "ja"):
            for i in range(args.n):
                it = make_item(rng, rng.choice(docs[lang]), lang, tok, L)
                ans, p_len = run_item(model, tok, it, slows, dev)
                right = {k: int(it["value"].lower() in v.lower()) for k, v in ans.items()}
                rows.append({**{k: it[k] for k in ("lang", "length", "key", "value", "slot")}, "p_tokens": p_len,
                             "answers": ans, "right": right})
                if (i + 1) % 10 == 0:
                    open(prog, "a").write(json.dumps({"length": L, "lang": lang, "done": i + 1,
                                                      "minutes": round((time.time() - t0) / 60, 1)}) + "\n")
    conds = list(rows[0]["right"])
    summary = {}
    for L in sorted({r["length"] for r in rows}):
        for lang in ("en", "ja", "all"):
            rs = [r for r in rows if r["length"] == L and (lang == "all" or r["lang"] == lang)]
            acc = {c: round(sum(r["right"][c] for r in rs) / len(rs), 3) for c in conds}
            gap = acc["T"] - acc["B"]
            g = {c: (round((acc[c] - acc["B"]) / gap, 3) if gap > 0 else None) for c in conds if c.startswith("carry")}
            summary[f"{L}/{lang}"] = {"n": len(rs), "acc": acc, "G": g}
    (out / "items.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    (out / "summary.json").write_text(json.dumps({"args": vars(args), "summary": summary,
                                                  "minutes": round((time.time() - t0) / 60, 1)}, indent=1, ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
