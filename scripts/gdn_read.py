"""Is the fact in the carried GDN state, and only the reading missing? Train a reader, keep everything else frozen.

    python scripts/gdn_read.py --model Qwen/Qwen3.5-0.8B --docs docs.jsonl.gz --out DIR [--steps 1500]

Same task as gdn_carry.py: a previous chat (a document with 4 invented facts) is read once by the unchanged model; only
the 18 GDN layers' recurrent states are kept. The question comes in a new chat. Nothing of the model is trained.
Beside each of the 6 full-attention layers, a reader looks at the carried states of the 3 GDN layers just before it:
for each of those layers, q = l2norm(Wq h) / sqrt(K), o = q S, and the layer's own output path (gated norm and
out_proj, frozen) times a learned scalar, plus a zero-initialised projection of o, is added to the attention output.
Wq starts from the GDN layer's own query rows. Trained: Wq, the scalars, the extra projections (cross-entropy on the
answer tokens). Values are random (digits, made-up words) so they cannot be guessed; the evaluation uses 2 fact
templates never seen in training and held-out documents.
Evaluation (greedy, 16 tokens): T both chats in context; B question alone; carry GDN states continued natively;
read the trained reader on the carried states; read_wrong the reader on the states of another item's chat (control).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

TEMPL = {
    "en": [("the access code of {n}'s locker", "d4"), ("the town {n} moved to last spring", "word"),
           ("the name of {n}'s cat", "word"), ("the room number of {n}'s office", "d3"),
           ("the password {n} chose for the club", "word"), ("the year {n} started at the bakery", "year")],
    "ja": [("{n}さんのロッカーの暗証番号", "d4"), ("{n}さんが去年の春に引っ越した町", "word"),
           ("{n}さんの猫の名前", "word"), ("{n}さんの部屋番号", "d3"),
           ("{n}さんがクラブで決めた合言葉", "word"), ("{n}さんがパン屋で働き始めた年", "year")],
}
TRAIN_T, EVAL_T = [0, 1, 2, 3], [4, 5]
SAY = {"en": "By the way, {k} is {v}.", "ja": "ちなみに、{k}は{v}です。"}
ASK = {"en": "What is {k}? Answer with the value only.", "ja": "{k}は何ですか。答えだけを書いてください。"}
PASTE = {"en": "Please read this text.\n\n{doc}", "ja": "次の文章を読んでください。\n\n{doc}"}
ACK = {"en": "I have read it.", "ja": "読みました。"}
KANA = "アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワ"


def rand_word(rng, lang):
    if lang == "ja":
        return "".join(rng.choice(KANA) for _ in range(rng.randrange(3, 5)))
    s = "".join(rng.choice("bdfgklmnprstvz") + rng.choice("aeiou") for _ in range(rng.randrange(2, 4)))
    return s.capitalize()


def rand_value(rng, kind, lang):
    if kind == "d4":
        return str(rng.randrange(1000, 10000))
    if kind == "d3":
        return str(rng.randrange(100, 1000))
    if kind == "year":
        return str(rng.randrange(1961, 2019))
    return rand_word(rng, lang)


def make_item(rng, doc_text, lang, tok, length, templ_ids):
    ids = tok(doc_text, add_special_tokens=False).input_ids[:length]
    pieces = [tok.decode(ids[i * len(ids) // 5:(i + 1) * len(ids) // 5]) for i in range(5)]
    facts = []
    for t in [rng.choice(templ_ids) for _ in range(4)]:
        k, kind = TEMPL[lang][t]
        facts.append((k.format(n=rand_word(rng, lang)), rand_value(rng, kind, lang)))
    text = pieces[0]
    for j in range(4):
        text += "\n" + SAY[lang].format(k=facts[j][0], v=facts[j][1]) + "\n" + pieces[j + 1]
    q = rng.randrange(4)
    return {"lang": lang, "length": length, "doc": text, "key": facts[q][0], "value": facts[q][1], "slot": q}


def chat_ids(tok, msgs, gen=True):
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen, enable_thinking=False)
    return tok(s, add_special_tokens=False, return_tensors="pt").input_ids


class Reader(nn.Module):
    """Reads the carried states of some GDN layers, from the hidden input of one attention layer."""

    def __init__(self, gdns: list[nn.Module], hidden: int):
        super().__init__()
        self.gdns = gdns                                   # frozen, not registered as children
        g = gdns[0]
        self.H, self.K, self.V = g.num_k_heads, g.head_k_dim, g.head_v_dim
        self.wq = nn.ModuleList()
        for m in gdns:
            lin = nn.Linear(hidden, self.H * self.K, bias=False)
            with torch.no_grad():
                lin.weight.copy_(m.in_proj_qkv.weight[: self.H * self.K].float())
            self.wq.append(lin)
        self.alpha = nn.Parameter(torch.zeros(len(gdns)))
        self.extra = nn.ModuleList(nn.Linear(self.H * self.V, hidden, bias=False) for _ in gdns)
        for e in self.extra:
            nn.init.zeros_(e.weight)
        self.states: list[torch.Tensor] | None = None

    def forward(self, h):                                  # h: [B, T, hidden] (the attention layer's normed input)
        if self.states is None:
            return 0
        B, T, _ = h.shape
        out = 0
        for j, (m, S) in enumerate(zip(self.gdns, self.states)):
            q = F.normalize(self.wq[j](h.float()).view(B, T, self.H, self.K), dim=-1) * self.K ** -0.5
            o = torch.einsum("bthk,bhkv->bthv", q, S.float())                       # [B,T,H,V]
            z = m.in_proj_z(h).view(B, T, -1, self.V)
            native = m.out_proj(m.norm(o.to(h.dtype).reshape(-1, self.V), z.reshape(-1, self.V)).view(B, T, -1))
            out = out + self.alpha[j] * native.float() + self.extra[j](o.reshape(B, T, -1))
        return out


def attach_readers(model):
    text = model.model.language_model if hasattr(model.model, "language_model") else model.model
    layers = text.layers
    types = model.config.get_text_config().layer_types
    readers, hooks = nn.ModuleDict(), []
    hidden = model.config.get_text_config().hidden_size
    for a, kind in enumerate(types):
        if kind != "full_attention":
            continue
        src = [i for i in range(a - 3, a) if types[i] == "linear_attention"]
        r = Reader([layers[i].linear_attn for i in src], hidden).to(next(model.parameters()).device)
        r.src = src
        readers[str(a)] = r

        def hook(mod, args, kwargs, out, r=r):
            add = r(kwargs["hidden_states"])
            if isinstance(add, int):
                return out
            return (out[0] + add.to(out[0].dtype),) + tuple(out[1:])
        hooks.append(layers[a].self_attn.register_forward_hook(hook, with_kwargs=True))
    return readers, hooks


@torch.no_grad()
def carried_states(model, ids):
    c = model(input_ids=ids, use_cache=True).past_key_values
    return {i: l.recurrent_states[0].detach() for i, l in enumerate(c.layers) if type(l).__name__ == "LinearAttentionLayer"}, c


def set_states(readers, states):
    for r in readers.values():
        r.states = None if states is None else [states[i] for i in r.src]


@torch.no_grad()
def greedy(model, tok, ids, cache=None, max_new=16):
    out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    cache, nxt, got = out.past_key_values, out.logits[:, -1:].argmax(-1), []
    for _ in range(max_new):
        t = nxt.item()
        if t in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")):
            break
        got.append(t)
        out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
        cache, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
    return tok.decode(got)


def gdn_only(cache, config):
    import copy
    from transformers import DynamicCache
    new = DynamicCache(config=config)
    for i, src in enumerate(cache.layers):
        if type(src).__name__ == "LinearAttentionLayer":
            new.layers[i] = copy.deepcopy(src)
    return new


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--docs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--train-len", default="500,4000")
    ap.add_argument("--lengths", default="1000,4000,16000")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.bfloat16 if dev == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt).to(dev).eval()
    model.requires_grad_(False)
    readers, _ = attach_readers(model)
    readers.float()
    params = [p for p in readers.parameters() if p.requires_grad]
    print(json.dumps({"trainable": sum(p.numel() for p in params)}), flush=True)
    docs = {"en": [], "ja": []}
    for line in gzip.open(args.docs, "rt", encoding="utf-8"):
        d = json.loads(line)
        lang = {"pg19": "en", "aozora": "ja"}.get(d["source"])
        if lang:
            docs[lang].append((d["holdout"], d["text"]))
    pool = {l: {"train": [t for h, t in v if not h], "eval": [t for h, t in v if h]} for l, v in docs.items()}
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    prog = open(out / "progress.jsonl", "a")
    rng = random.Random(args.seed)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    lo, hi = (int(x) for x in args.train_len.split(","))
    t0, losses = time.time(), []
    for step in range(args.steps):
        lr = args.lr * min(1.0, (step + 1) / 50) * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        for _ in range(args.accum):
            lang = rng.choice(("en", "ja"))
            it = make_item(rng, rng.choice(pool[lang]["train"]), lang, tok, rng.randrange(lo, hi), TRAIN_T)
            paste = [{"role": "user", "content": PASTE[lang].format(doc=it["doc"])}, {"role": "assistant", "content": ACK[lang]}]
            set_states(readers, None)
            states, _ = carried_states(model, chat_ids(tok, paste, gen=False).to(dev))
            set_states(readers, states)
            ask = [{"role": "user", "content": ASK[lang].format(k=it["key"])}]
            p = chat_ids(tok, ask).to(dev)
            a = tok(it["value"] + "<|im_end|>", add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
            ids = torch.cat([p, a], 1)
            logits = model(input_ids=ids).logits[0, p.shape[1] - 1:-1].float()
            loss = F.cross_entropy(logits, a[0]) / args.accum
            loss.backward()
            losses.append(loss.item() * args.accum)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        if (step + 1) % 25 == 0:
            prog.write(json.dumps({"step": step + 1, "loss": round(sum(losses[-100:]) / len(losses[-100:]), 4), "lr": lr,
                                   "alpha": [round(v, 3) for r in readers.values() for v in r.alpha.tolist()][:6],
                                   "minutes": round((time.time() - t0) / 60, 1)}) + "\n")
            prog.flush()
    torch.save({k: v.detach().cpu() for k, v in readers.state_dict().items()}, out / "readers.pt")
    # evaluation
    rng = random.Random(args.seed + 1)
    rows = []
    for L in [int(x) for x in args.lengths.split(",")]:
        for lang in ("en", "ja"):
            items = [make_item(rng, rng.choice(pool[lang]["eval"]), lang, tok, L, EVAL_T) for _ in range(args.n)]
            for i, it in enumerate(items):
                paste = [{"role": "user", "content": PASTE[lang].format(doc=it["doc"])}, {"role": "assistant", "content": ACK[lang]}]
                ask = [{"role": "user", "content": ASK[lang].format(k=it["key"])}]
                q = chat_ids(tok, ask).to(dev)
                set_states(readers, None)
                ans = {"T": greedy(model, tok, chat_ids(tok, paste + ask).to(dev)), "B": greedy(model, tok, q)}
                states, cache = carried_states(model, chat_ids(tok, paste, gen=False).to(dev))
                ans["carry"] = greedy(model, tok, q, gdn_only(cache, model.config))
                set_states(readers, states)
                ans["read"] = greedy(model, tok, q)
                other = items[(i + 1) % len(items)]
                o_paste = [{"role": "user", "content": PASTE[lang].format(doc=other["doc"])}, {"role": "assistant", "content": ACK[lang]}]
                set_states(readers, None)
                o_states, _ = carried_states(model, chat_ids(tok, o_paste, gen=False).to(dev))
                set_states(readers, o_states)
                ans["read_wrong"] = greedy(model, tok, q)
                set_states(readers, None)
                right = {k: int(it["value"].lower() in v.lower()) for k, v in ans.items()}
                rows.append({"lang": lang, "length": L, "slot": it["slot"], "key": it["key"], "value": it["value"],
                             "answers": ans, "right": right})
            prog.write(json.dumps({"eval": L, "lang": lang, "minutes": round((time.time() - t0) / 60, 1)}) + "\n"); prog.flush()
    summary = {}
    for L in sorted({r["length"] for r in rows}):
        for lang in ("en", "ja", "all"):
            rs = [r for r in rows if r["length"] == L and (lang == "all" or r["lang"] == lang)]
            acc = {c: round(sum(r["right"][c] for r in rs) / len(rs), 3) for c in rs[0]["right"]}
            gap = acc["T"] - acc["B"]
            summary[f"{L}/{lang}"] = {"n": len(rs), "acc": acc,
                                      "G_read": round((acc["read"] - acc["B"]) / gap, 3) if gap > 0 else None,
                                      "read_by_slot": [round(sum(r["right"]["read"] for r in rs if r["slot"] == s) /
                                                             max(1, sum(1 for r in rs if r["slot"] == s)), 2) for s in range(4)]}
    (out / "items.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    (out / "summary.json").write_text(json.dumps({"args": vars(args), "summary": summary,
                                                  "minutes": round((time.time() - t0) / 60, 1)}, indent=1, ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
