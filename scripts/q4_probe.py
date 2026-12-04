"""Qwen4-35B-A3B probe: which experts and which layers can go, without training.

Measures, on held-out text in four domains (ja novel, ja wiki, en book, code):
  1. baseline loss and per-layer expert usage
  2. loss when one layer / one 4-layer block is skipped
  3. loss when each layer keeps only its K most used experts
  4. combinations (drop the least useful blocks + keep K experts)
  5. a few greedy answers for the main variants
Every result is appended to <out>/results.jsonl as soon as it is measured, so a
preempted machine loses at most the item in progress.
"""
import argparse, glob, gzip, json, math, os, random, time
from pathlib import Path

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
ap.add_argument("--texts", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seq", type=int, default=2048)
ap.add_argument("--n", type=int, default=16, help="chunks per domain")
ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--keep", default="192,128,96,64,48")
ap.add_argument("--skip-layers", action="store_true", help="also skip every single layer (40 runs)")
args = ap.parse_args()

out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
T0 = time.time()
done = set()
if (out / "results.jsonl").exists():
    for l in open(out / "results.jsonl"):
        done.add(json.loads(l)["name"])


def log(**kv):
    kv["min"] = round((time.time() - T0) / 60, 1)
    with open(out / "progress.jsonl", "a") as f:
        f.write(json.dumps(kv, ensure_ascii=False) + "\n")
    print(json.dumps(kv, ensure_ascii=False), flush=True)


def save(name, **kv):
    with open(out / "results.jsonl", "a") as f:
        f.write(json.dumps({"name": name, **kv}, ensure_ascii=False) + "\n")
    done.add(name)
    log(saved=name, **{k: v for k, v in kv.items() if k == "loss"})


from transformers import AutoTokenizer
DEV = "cuda" if torch.cuda.is_available() else "cpu"
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

tok = AutoTokenizer.from_pretrained(args.model, subfolder="tokenizer-compat")
model = M.Qwen4MoeForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": DEV}).eval()
layers = model.model.language_model.layers
L, E = len(layers), model.config.text_config.num_experts
log(stage="loaded", layers=L, experts=E, gpu_gb=round(torch.cuda.memory_allocated() / 2**30, 1) if DEV == "cuda" else 0)

# ---- switches: layer skip and expert keep-mask, patched into the classes ----
_dec_fwd = M.Qwen4MoeTextDecoderLayer.forward


def dec_fwd(self, hidden_states, *a, **k):
    if getattr(self, "_skip", False):
        return hidden_states
    return _dec_fwd(self, hidden_states, *a, **k)


M.Qwen4MoeTextDecoderLayer.forward = dec_fwd
COUNT = {"on": False, "acc": None}


def gate_fwd(self, hidden_states):
    hidden_states = hidden_states.reshape(-1, self.hidden_dim)
    logits = torch.nn.functional.linear(hidden_states, self.weight)
    keep = getattr(self, "_keep", None)
    if keep is not None:
        logits = logits.masked_fill(~keep, float("-inf"))
    probs = torch.softmax(logits, dtype=torch.float, dim=-1)
    top, idx = torch.topk(probs, self.top_k, dim=-1)
    if self.norm_topk_prob:
        top /= top.sum(dim=-1, keepdim=True)
    if COUNT["on"]:
        COUNT["acc"][self._layer] += torch.bincount(idx.flatten(), minlength=self.num_experts).cpu()
    return logits, top.to(logits.dtype), idx


M.Qwen4MoeTextTopKRouter.forward = gate_fwd
for i, layer in enumerate(layers):
    layer.mlp.gate._layer = i


def set_variant(skip=(), keep=None):
    for i, layer in enumerate(layers):
        layer._skip = i in skip
        layer.mlp.gate._keep = None if keep is None else keep[i].to(layer.mlp.gate.weight.device)


# ---- data ----
rng = random.Random(0)
texts = {"ja_novel": [], "ja_wiki": [], "en_book": []}
src = {"aozora": "ja_novel", "jawiki": "ja_wiki", "pg19": "en_book"}
for l in gzip.open(args.texts, "rt", encoding="utf-8"):
    d = json.loads(l)
    texts[src[d["source"]]].append(d["text"])
import transformers
code_files = sorted(glob.glob(os.path.join(os.path.dirname(transformers.__file__), "models", "*", "modeling_*.py")))
rng.shuffle(code_files)
texts["code"] = [open(f, encoding="utf-8").read() for f in code_files[:80]]
chunks = {}
for dom, ts in texts.items():
    ids = []
    for t in ts:
        ids += tok(t, add_special_tokens=False).input_ids + [tok.eos_token_id or 0]
        if len(ids) > args.seq * args.n * 2:
            break
    starts = sorted(rng.sample(range(0, len(ids) - args.seq, args.seq), args.n)) if len(ids) >= args.seq * args.n * 2 else \
        list(range(0, args.seq * args.n, args.seq))
    chunks[dom] = torch.tensor([ids[s:s + args.seq] for s in starts])
log(stage="data", **{d: list(c.shape) for d, c in chunks.items()})


@torch.no_grad()
def loss_of():
    res = {}
    for dom, c in chunks.items():
        tot = 0.0
        for b in range(0, len(c), args.bs):
            x = c[b:b + args.bs].to(DEV)
            lg = model(input_ids=x, use_cache=False).logits[:, :-1].float()
            tot += torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="sum").item()
            del lg
        res[dom] = round(tot / (len(c) * (args.seq - 1)), 4)
    res["mean"] = round(sum(res.values()) / len(chunks), 4)
    return res


# ---- 1. baseline + expert usage ----
usage_path = out / "usage.npy"
if "base" not in done or not usage_path.exists():
    usage = np.zeros((len(chunks), L, E), dtype=np.int64)
    base = {}
    for di, dom in enumerate(chunks):
        COUNT["acc"] = torch.zeros(L, E, dtype=torch.long); COUNT["on"] = True
        keep_chunks = chunks
        chunks = {dom: keep_chunks[dom]}
        base[dom] = loss_of()[dom]
        chunks = keep_chunks
        COUNT["on"] = False
        usage[di] = COUNT["acc"].numpy()
    np.save(usage_path, usage)
    base["mean"] = round(sum(base.values()) / len(base), 4)
    save("base", loss=base, domains=list(chunks))
usage = np.load(usage_path).astype(np.float64)
share = usage / usage.sum(-1, keepdims=True)          # per domain, per layer
score = share.mean(0)                                  # domains weigh equally
order = np.argsort(-score, axis=1)                     # most used first
cov = {}
for K in [int(k) for k in args.keep.split(",")]:
    cov[K] = {dom: round(float(np.take_along_axis(share[di], order[:, :K], 1).sum(1).mean()), 4) for di, dom in enumerate(chunks)}
log(stage="usage", coverage=cov, dead_experts=int((usage.sum((0)) == 0).sum()))


def keep_mask(K, sc=score):
    o = np.argsort(-sc, axis=1)
    m = torch.zeros(L, E, dtype=torch.bool)
    for i in range(L):
        m[i, torch.from_numpy(o[i, :K].copy())] = True
    return m


# ---- 2. block skips (and optionally single layers) ----
blocks = [list(range(b, b + 4)) for b in range(0, L, 4)]
for bi, bl in enumerate(blocks):
    name = f"skip_block{bi}"
    if name not in done:
        set_variant(skip=set(bl)); save(name, loss=loss_of(), layers=bl)
if args.skip_layers:
    for i in range(L):
        name = f"skip_layer{i}"
        if name not in done:
            set_variant(skip={i}); save(name, loss=loss_of(), layers=[i])
set_variant()

# ---- 3. expert keep ----
for K in [int(k) for k in args.keep.split(",")]:
    name = f"keep{K}"
    if name not in done:
        set_variant(keep=keep_mask(K)); save(name, loss=loss_of(), K=K, coverage=cov[K])
for di, dom in enumerate(chunks):  # experts chosen by one domain only, K=96
    name = f"keep96_by_{dom}"
    if name not in done:
        set_variant(keep=keep_mask(96, share[di])); save(name, loss=loss_of(), K=96, by=dom)
set_variant()

# ---- 4. combinations ----
res = {json.loads(l)["name"]: json.loads(l) for l in open(out / "results.jsonl")}
base_mean = res["base"]["loss"]["mean"]
rank = sorted(range(len(blocks)), key=lambda b: res[f"skip_block{b}"]["loss"]["mean"])
log(stage="block_rank", rank=rank, delta=[round(res[f"skip_block{b}"]["loss"]["mean"] - base_mean, 3) for b in rank])
for nb in (1, 2, 3):
    drop = rank[:nb]
    sk = {i for b in drop for i in blocks[b]}
    for K in (None, 96, 64):
        name = f"drop{nb}_keep{K or 256}"
        if name not in done:
            set_variant(skip=sk, keep=None if K is None else keep_mask(K))
            save(name, loss=loss_of(), blocks=drop, K=K or 256)
set_variant()

# ---- 5. sample answers ----
PROMPTS = ["日本の四季について、それぞれの特徴を短く説明してください。",
           "次の文章を要約してください：吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。",
           "Explain in two sentences why the sky is blue.",
           "Write a Python function that returns the n-th Fibonacci number iteratively.",
           "37 × 24 はいくつですか？計算過程も書いてください。"]
variants = {"base": dict(), "keep96": dict(keep=keep_mask(96)), "keep64": dict(keep=keep_mask(64)),
            "drop2_keep96": dict(skip={i for b in rank[:2] for i in blocks[b]}, keep=keep_mask(96))}
if "samples" not in done:
    samples = {}
    for vn, kw in variants.items():
        set_variant(**kw); samples[vn] = []
        for p in PROMPTS:
            try:
                ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                              return_tensors="pt", return_dict=True, enable_thinking=False)
                ids = {k: v.to(DEV) for k, v in ids.items()}
                with torch.no_grad():
                    g = model.generate(**ids, max_new_tokens=160, do_sample=False)
                samples[vn].append(tok.decode(g[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))
            except Exception as e:  # noqa: BLE001
                samples[vn].append(f"ERROR {type(e).__name__}: {e}"[:300])
        log(stage="samples", variant=vn, first=samples[vn][0][:120])
    set_variant()
    save("samples", prompts=PROMPTS, answers=samples)

# ---- sizes ----
cfg = model.config.text_config
per_expert = 3 * cfg.hidden_size * cfg.moe_intermediate_size
sizes = {}
for K in (256, 192, 128, 96, 64, 48):
    for nb in (0, 1, 2, 3):
        layers_kept = L - 4 * nb
        sizes[f"K{K}_drop{nb}"] = round(layers_kept * K * per_expert / 1e9, 2)
save("expert_params_B", sizes=sizes, note="routed expert parameters only (billions); add ~3B non-expert, n-gram table separate")
log(stage="DONE")
