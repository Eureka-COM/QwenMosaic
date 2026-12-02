"""Associative memory and in-context learning of a converted model, next to the original.

Two synthetic tests, scored without generation (one forward pass; the answer is appended and its
tokens are checked teacher-forced):

  pairs   N key-value pairs ("ID QKVW -> 4821", one per line, random), then Q queries of keys from
          the list. A query is right when every token of its value is the top token at its position.
          N in --pairs (8 .. 512: the farthest pair is up to several thousand tokens back; 3000 is about 32k tokens). accuracy_far_half: only the queries whose pair was written in the first half of the list.
  labels  in-context learning with anonymous labels: k examples "Item: <word>\nGroup: <letter>" whose
          letters stand for hidden categories (animals, fruits, ...), the letter-to-category map drawn
          anew per prompt; then a query item not among the examples. Right when the right letter is the
          most likely of the letters in use. k in --shots.

    python scripts/mq_assoc.py --model Qwen/Qwen3.5-0.8B --student block=runs/P0-13b/delta \
        --student layer=runs/P0-13a/delta --out runs/assoc

Writes <out>/assoc.json: per model, per N / k, the accuracy (and the mean log-probability of the
answer), plus the prompt lengths.
"""

import argparse
import json
import random
import string
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

CATEGORIES = {
    "animal": "cat dog horse cow sheep goat lion tiger bear wolf fox deer rabbit mouse eagle owl duck goose frog snake "
              "whale shark dolphin camel zebra monkey panda koala otter beaver".split(),
    "fruit": "apple banana cherry grape lemon lime mango melon orange peach pear plum kiwi papaya fig date apricot "
             "coconut guava lychee raspberry strawberry blueberry pineapple pomegranate".split(),
    "vehicle": "car bus truck train bicycle motorcycle boat ship airplane helicopter tram subway scooter van taxi "
               "tractor rocket canoe yacht ferry ambulance jeep sled glider".split(),
    "color": "red blue green yellow purple orange pink brown black white gray violet indigo cyan magenta maroon navy "
             "teal olive beige ivory turquoise lavender crimson".split(),
    "tool": "hammer saw drill wrench screwdriver pliers chisel shovel rake axe ladder clamp file level tape needle "
            "scissors knife spade crowbar trowel sander mallet".split(),
    "body": "hand foot head arm leg knee elbow shoulder finger toe nose ear eye mouth tooth lip neck chest back hip "
            "ankle wrist thumb heel".split(),
}


def pairs_prompts(tok, n_pairs: int, n_prompts: int, n_queries: int, seed: int):
    rng = random.Random(seed * 1000 + n_pairs)
    out = []
    for _ in range(n_prompts):
        keys = set()
        while len(keys) < n_pairs:
            keys.add("".join(rng.choice(string.ascii_uppercase) for _ in range(4)))
        keys = list(keys)
        vals = [str(rng.randrange(1000, 10000)) for _ in keys]
        text = "Remember these codes.\n" + "".join(f"ID {k} -> {v}\n" for k, v in zip(keys, vals)) + "\nQuestions.\n"
        ids = tok(text, add_special_tokens=False).input_ids
        spans = []
        for qi in rng.sample(range(n_pairs), min(n_queries, n_pairs)):
            q = tok(f"ID {keys[qi]} ->", add_special_tokens=False).input_ids
            a = tok(f" {vals[qi]}", add_special_tokens=False).input_ids
            nl = tok("\n", add_special_tokens=False).input_ids
            ids = ids + q
            spans.append((len(ids), len(ids) + len(a), qi < n_pairs // 2))   # True: written in the first half
            ids = ids + a + nl
        out.append((ids, spans))
    return out


def labels_prompts(tok, shots: int, n_prompts: int, seed: int, n_cats: int = 4):
    rng = random.Random(seed * 7919 + shots)
    letters = list("ABCDEFGH")
    out = []
    for _ in range(n_prompts):
        cats = rng.sample(sorted(CATEGORIES), n_cats)
        labs = rng.sample(letters, n_cats)
        pool = {c: rng.sample(CATEGORIES[c], len(CATEGORIES[c])) for c in cats}
        ex = []
        for i in range(shots):
            c = cats[i % n_cats]
            ex.append((pool[c][i // n_cats], labs[cats.index(c)]))
        rng.shuffle(ex)
        qc = rng.choice(cats)
        used = {w for w, _ in ex}
        qw = next(w for w in pool[qc] if w not in used)
        text = "Sort each item into its group.\n" + "".join(f"Item: {w}\nGroup: {l}\n" for w, l in ex) + f"Item: {qw}\nGroup:"
        ids = tok(text, add_special_tokens=False).input_ids
        cand = [tok(f" {l}", add_special_tokens=False).input_ids[0] for l in labs]
        out.append((ids, cand, cand[cats.index(qc)]))
    return out


@torch.no_grad()
def logits_at(model, ids, device, positions):
    """Logits at the given positions only (the whole vocabulary at every position of a 6,000-token
    prompt would be several GB)."""
    from mmllm.mq_train import hidden_states
    h = hidden_states(model, torch.tensor([ids], device=device))[0]
    return model.lm_head(h[positions]).float()


def run_model(model, tok, device, args) -> dict:
    res = {"pairs": {}, "labels": {}}
    for n in [int(v) for v in args.pairs.split(",")]:
        right = total = far_right = far_total = 0
        lp, lens = [], []
        for ids, spans in pairs_prompts(tok, n, args.n_pairs_prompts, args.queries, args.seed):
            pos = [p for a, b, _ in spans for p in range(a - 1, b - 1)]
            lg = logits_at(model, ids, device, torch.tensor(pos, device=device))
            logp = F.log_softmax(lg, -1)
            lens.append(len(ids))
            i = 0
            for a, b, far in spans:
                tgt = torch.tensor(ids[a:b], device=device)
                pred = lg[i:i + b - a].argmax(-1)
                ok = int(bool((pred == tgt).all()))
                right += ok
                total += 1
                far_right += ok * far
                far_total += far
                lp.append(logp[i:i + b - a].gather(-1, tgt[:, None]).sum().item())
                i += b - a
        res["pairs"][n] = {"accuracy": round(right / total, 4), "mean_logp": round(sum(lp) / len(lp), 3),
                           "accuracy_far_half": round(far_right / far_total, 4) if far_total else None,
                           "queries": total, "tokens_mean": round(sum(lens) / len(lens))}
        print(json.dumps({"pairs": n, **res["pairs"][n]}), flush=True)
    for k in [int(v) for v in args.shots.split(",")]:
        right = total = 0
        lens = []
        for ids, cand, good in labels_prompts(tok, k, args.n_label_prompts, args.seed):
            lg = logits_at(model, ids, device, torch.tensor([len(ids) - 1], device=device))[0]
            best = cand[int(lg[cand].argmax())]
            right += int(best == good)
            total += 1
            lens.append(len(ids))
        res["labels"][k] = {"accuracy": round(right / total, 4), "prompts": total, "tokens_mean": round(sum(lens) / len(lens)),
                            "chance": round(1 / 4, 2)}
        print(json.dumps({"shots": k, **res["labels"][k]}), flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--student", action="append", default=[], help="NAME=DELTA_DIR")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", default="8,32,128,512")
    ap.add_argument("--queries", type=int, default=8)
    ap.add_argument("--n-pairs-prompts", type=int, default=12)
    ap.add_argument("--shots", default="4,16,64")
    ap.add_argument("--n-label-prompts", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-teacher", action="store_true", help="students only (the teacher measured in another run)")
    ap.add_argument("--zero-long", default="",
                    help="comma list of extra conditions per student with long (and cluster) memories set to 0: "
                         "gdn (the layers that were Gated DeltaNet), attn (softmax attention layers), all")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from mmllm.mosaic_qwen import load_mosaic_qwen
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    result = {"args": vars(args), "models": {}}
    t0 = time.time()
    if not args.no_teacher:
        print("== teacher", flush=True)
        m = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
        result["models"]["teacher"] = run_model(m, tok, device, args)
        del m
        (out / "assoc.json").write_text(json.dumps(result, indent=1))
    for spec in args.student:
        name, delta = spec.split("=", 1)
        print("==", name, flush=True)
        mq, _ = load_mosaic_qwen(args.model, delta, dtype=dtype, device=device)
        mq.fixed_skip()
        result["models"][name] = run_model(mq.model, tok, device, args)
        from mmllm.gdn_inject import zero_long_outputs
        saved = {i: [m.proj_out.weight.detach().clone() for m in (l.block.long_memory, l.block.cluster_memory) if m is not None]
                 for i, l in mq.layers.items()}
        for cond in [c for c in args.zero_long.split(",") if c]:
            layers = {"gdn": [i for i, l in mq.layers.items() if l.block_type == "linear_attention"],
                      "attn": [i for i, l in mq.layers.items() if l.block_type == "full_attention"],
                      "all": list(mq.layers)}[cond]
            zero_long_outputs(mq, layers)
            print(f"== {name} long memories zeroed: {cond} ({len(layers)} layers)", flush=True)
            result["models"][f"{name}/zero_{cond}"] = run_model(mq.model, tok, device, args)
            with torch.no_grad():
                for i, l in mq.layers.items():
                    for m, w in zip([m for m in (l.block.long_memory, l.block.cluster_memory) if m is not None], saved[i]):
                        m.proj_out.weight.copy_(w)
            (out / "assoc.json").write_text(json.dumps(result, indent=1))
        del mq
        torch.cuda.empty_cache() if device == "cuda" else None
        (out / "assoc.json").write_text(json.dumps(result, indent=1))
    result["minutes"] = round((time.time() - t0) / 60, 1)
    (out / "assoc.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
