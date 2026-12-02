"""A RULER-style long-context test (Hsieh et al. 2024, reduced): six single-answer tasks at several context lengths,
scored by teacher forcing (exact match on every answer token, or the best of a few candidate labels), for the teacher
and converted students. Nothing here resembles the training rows of --recall-facts (src/mmllm/mq_longfocus.py).

    python scripts/mq_ruler.py --model M --haystack pg19-test.parquet --student NAME=DELTA ... --out DIR \
        [--lengths 4096,16384,32768] [--samples 32] [--no-teacher] [--long-bandwidth-gain G]

Scoring: every content token of the answer must be the model's top prediction (the leading space and the trailing
full stop are not scored). Tasks (needles at random depths 5-90% of the context):
  niah_noise     one "special magic number" in repeated filler sentences
  niah_book      the same in book text (PG-19)
  niah_multikey  book text with 1 target and 15 distractor needles of the same form
  vartrack       a 4-step chain VAR A = 12345, VAR B = VAR A, ... spread through book text; asked for the last one
  multihop       "the <item> is kept in box <K>" ... "box <K> is in room <N>": which room holds the item
  freqword       three words written 12 / 6 / 3 times through book text: which appeared most often (3 candidates)

--long-bandwidth-gain G: at evaluation only, every long memory's bandwidth beta(n) is multiplied by (n / n0)^G for
n > n0 (--bandwidth-n0, the training row length): a sharper read beyond the lengths the memory was trained on.
"""

from __future__ import annotations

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
sys.path.insert(0, str(Path(__file__).resolve().parent))

NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
WORDS = ("apple banana cherry grape lemon mango melon olive peach pear plum berry tiger zebra horse eagle shark whale "
         "otter panda rabbit mouse sparrow falcon cobra lizard piano violin guitar trumpet flute drum harp cello "
         "rocket comet planet galaxy nebula meteor orbit crater canyon valley river island desert forest glacier "
         "marble copper silver nickel cobalt quartz amber ivory velvet cotton linen wool silk denim").split()
TASKS = ["niah_noise", "niah_book", "niah_multikey", "vartrack", "multihop", "freqword"]
# vartrack / multihop above have one chain each, so copying the only number after "VAR ... =" / "room" answers
# them without following anything; the _d versions add 3 distractor chains of the same form.
TASKS_D = ["vartrack_d", "multihop_d"]


class Haystack:
    def __init__(self, tok, parquet: str, seed: int):
        import pyarrow.parquet as pq
        texts = pq.read_table(parquet, columns=["text"]).column("text").to_pylist()
        self.tok, self.rng = tok, random.Random(seed)
        self.books = [t for t in texts if len(t) > 200_000]

    def ids(self, n: int, book: bool) -> list[int]:
        if not book:
            unit = self.tok(NOISE, add_special_tokens=False).input_ids
            return (unit * (n // len(unit) + 1))[:n]
        b = self.rng.choice(self.books)
        start = self.rng.randrange(0, max(1, len(b) - 6 * n))
        out = self.tok(b[start:start + 6 * n], add_special_tokens=False).input_ids
        while len(out) < n:                                     # a short book: append another
            out += self.tok(self.rng.choice(self.books)[: 6 * n], add_special_tokens=False).input_ids
        return out[:n]


def _num(rng, k=7):
    return str(rng.randrange(10 ** (k - 1), 10 ** k))


def _var(rng):
    return "".join(rng.choice(string.ascii_uppercase) for _ in range(5))


def build(task: str, L: int, tok, hay: Haystack, rng: random.Random):
    """(prompt ids, answer ids or None, candidates' first token ids or None, index of the right candidate)."""
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    inserts, query, answer, cands, right = [], "", "", None, None
    if task.startswith("niah"):
        keys = rng.sample(WORDS, 16)
        vals = [_num(rng) for _ in keys]
        n_needles = 16 if task == "niah_multikey" else 1
        for k, v in list(zip(keys, vals))[:n_needles]:
            inserts.append(f" One of the special magic numbers for {k} is: {v}. ")
        t = 0
        query = (f"\nWhat is the special magic number for {keys[t]} mentioned in the provided text? "
                 f"The special magic number for {keys[t]} mentioned in the provided text is")
        answer = f" {vals[t]}."
    elif task == "vartrack":
        names = [_var(rng) for _ in range(5)]
        v = _num(rng, 5)
        inserts = [f" VAR {names[0]} = {v}. "] + [f" VAR {names[i + 1]} = VAR {names[i]}. " for i in range(4)]
        query = f"\nFollow the assignments above. The value of VAR {names[-1]} is"
        answer = f" {v}."
    elif task == "vartrack_d":
        chains = [[_var(rng) for _ in range(5)] for _ in range(4)]
        vals = [_num(rng, 5) for _ in chains]
        for ch, v in zip(chains, vals):
            inserts += [f" VAR {ch[0]} = {v}. "] + [f" VAR {ch[i + 1]} = VAR {ch[i]}. " for i in range(4)]
        query = f"\nFollow the assignments above. The value of VAR {chains[0][-1]} is"
        answer = f" {vals[0]}."
    elif task == "multihop_d":
        items = rng.sample(WORDS, 4)
        boxes = rng.sample(range(10, 100), 4)
        rooms = rng.sample(range(100, 1000), 4)
        for it, b, r in zip(items, boxes, rooms):
            inserts += [f" The {it} is kept in box {b}. ", f" Box {b} is located in room {r}. "]
        query = f"\nIn which room is the {items[0]} kept? It is kept in room"
        answer = f" {rooms[0]}."
    elif task == "multihop":
        item, box, room = rng.choice(WORDS), rng.randrange(10, 100), rng.randrange(100, 1000)
        inserts = [f" The {item} is kept in box {box}. ", f" Box {box} is located in room {room}. "]
        query = f"\nIn which room is the {item} kept? It is kept in room"
        answer = f" {room}."
    elif task == "freqword":
        ws = rng.sample(WORDS, 3)
        for w, c in zip(ws, (12, 6, 3)):
            inserts += [f" Remember the word {w}. "] * c
        order = ws[:]
        rng.shuffle(order)
        query = (f"\nWhich of these words was asked to be remembered most often: {order[0]}, {order[1]} or {order[2]}? "
                 f"The word asked most often was")
        cands = [enc(f" {w}")[0] for w in order]
        right = order.index(ws[0])
    ins_ids = [enc(s) for s in inserts]
    q_ids = enc(query)
    body = hay.ids(L - sum(map(len, ins_ids)) - len(q_ids) - 8, book=(task != "niah_noise"))
    if task in ("vartrack", "multihop"):                         # in order, spread through the context
        depths = sorted(rng.uniform(0.05, 0.9) for _ in ins_ids)
    elif task in ("vartrack_d", "multihop_d"):                   # each chain in order, the chains interleaved
        per = 5 if task == "vartrack_d" else 2
        depths = [0.0] * len(ins_ids)
        for c in range(len(ins_ids) // per):
            ds = sorted(rng.uniform(0.05, 0.9) for _ in range(per))
            for j in range(per):
                depths[c * per + j] = ds[j]
    elif task == "freqword":
        depths = [rng.uniform(0.05, 0.9) for _ in ins_ids]
    else:
        depths = [rng.uniform(0.05, 0.9) for _ in ins_ids]
    order_ins = sorted(zip(depths, range(len(ins_ids))))
    ids, prev = [], 0
    for d, i in order_ins:
        p = int(d * len(body))
        ids += body[prev:p] + ins_ids[i]
        prev = p
    ids += body[prev:] + q_ids
    return ids, (enc(answer) if answer else None), cands, right


def content_positions(tok, ans: list[int]) -> list[int]:
    """The answer tokens that carry content: not the leading space or the trailing full stop (the teacher writes
    ':' or ' ' there depending on the needle's wording, which is not what is being tested)."""
    keep = [i for i, a in enumerate(ans) if tok.decode([a]).strip(" .:,\n") != ""]
    return keep or list(range(len(ans)))


@torch.no_grad()
def score_model(model, samples, device, tok) -> dict:
    from mq_assoc import logits_at
    res = {}
    for (task, L), items in samples.items():
        right = 0
        for ids, ans, cands, good in items:
            if ans is not None:
                full = ids + ans
                pos = torch.arange(len(ids) - 1, len(full) - 1, device=device)
                lg = logits_at(model, full, device, pos)
                keep = torch.tensor(content_positions(tok, ans), device=device)
                right += int(bool((lg.argmax(-1)[keep] == torch.tensor(ans, device=device)[keep]).all()))
            else:
                lg = logits_at(model, ids, device, torch.tensor([len(ids) - 1], device=device))[0]
                right += int(int(torch.tensor(cands, device=device)[lg[cands].argmax()]) == cands[good])
        res.setdefault(task, {})[L] = round(right / len(items), 4)
        print(json.dumps({"task": task, "length": L, "accuracy": res[task][L]}), flush=True)
    return res


def set_bandwidth_gain(gain: float, n0: int) -> None:
    """Every long memory's beta(n) times (n / n0)^gain beyond n0 (evaluation only); gain 0 restores the original."""
    from mmllm import official
    cls = official.MosaicsMemory
    if not hasattr(cls, "_bandwidth_orig"):
        cls._bandwidth_orig = cls._bandwidth
    orig = cls._bandwidth_orig
    if gain == 0:
        cls._bandwidth = orig
        return

    def bw(self, n, bsz, seq_len):
        b = orig(self, n, bsz, seq_len)
        if self.scope != "long":
            return b
        return b * (n.reshape(bsz, seq_len, 1, 1).float().clamp_min(n0) / n0) ** gain
    cls._bandwidth = bw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--haystack", required=True, help="a PG-19 parquet file (column text)")
    ap.add_argument("--student", action="append", default=[], help="NAME=DELTA_DIR")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default="4096,16384,32768")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-teacher", action="store_true")
    ap.add_argument("--long-bandwidth-gain", default="0", help="comma list; one pass per value for each student")
    ap.add_argument("--bandwidth-n0", type=int, default=2048)
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from mmllm.mosaic_qwen import load_mosaic_qwen
    device = "cuda"
    tok = AutoTokenizer.from_pretrained(args.model)
    hay = Haystack(tok, args.haystack, args.seed)
    rng = random.Random(args.seed)
    samples = {}
    for task in args.tasks.split(","):
        for L in [int(x) for x in args.lengths.split(",")]:
            samples[(task, L)] = [build(task, L, tok, hay, rng) for _ in range(args.samples)]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    result = {"args": vars(args), "models": {}}
    t0 = time.time()
    save = lambda: (out / "ruler.json").write_text(json.dumps(result, indent=1))
    if not args.no_teacher:
        print("== teacher", flush=True)
        m = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device).eval()
        result["models"]["teacher"] = score_model(m, samples, device, tok)
        del m; torch.cuda.empty_cache(); save()
    gains = [float(g) for g in args.long_bandwidth_gain.split(",")]
    for spec in args.student:
        name, delta = spec.split("=", 1)
        mq, _ = load_mosaic_qwen(args.model, delta, dtype=torch.bfloat16, device=device)
        mq.fixed_skip()
        for g in gains:
            set_bandwidth_gain(g, args.bandwidth_n0)
            key = name if g == 0 else f"{name}/gain{g}"
            print("==", key, flush=True)
            result["models"][key] = score_model(mq.model, samples, device, tok)
            set_bandwidth_gain(0, args.bandwidth_n0)
            save()
        del mq; torch.cuda.empty_cache()
    result["minutes"] = round((time.time() - t0) / 60, 1)
    save()


if __name__ == "__main__":
    main()
