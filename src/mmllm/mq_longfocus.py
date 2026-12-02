"""Training signal for long-range recall (docs/results/s3-2026-12-02.md: distillation on packed generic text has
almost no positions whose next token depends on something thousands of tokens back, so the student never learns to
read that far). Two ways to put such positions into stage 2:

- RecallInserter: writes a few invented facts early in a row and asks for them near its end, in formats unlike
  scripts/mq_assoc.py's test ("ID ABCD -> 1234"); the answer positions are returned so that the KL is taken there.
- long_dependency: the teacher's loss with the whole row against its loss when it only sees the last `window`
  tokens (the better of two chunkings offset by window/2, so every position has at least window/2 of context in
  one of them). Positions where the whole row helps a lot are the ones that depend on the far context (the idea of
  LongPPL / LongCE, Fang et al. 2024).
"""

from __future__ import annotations

import random

import torch
import torch.nn.functional as F

_SYL = "ka lo mi ra te su no vi da re po zu fa ki mo ne sa tu bi ga lu ze ho ri ma ve".split()
_WORDS = ("amber anchor apron arrow badge banner barrel basket beacon bucket buckle cabin candle canyon carpet castle "
          "cellar chapel cherry chimney cinder clover cobalt comet copper cotton crater crystal dagger desert dolphin "
          "ember falcon feather fiddle forest fossil garden garnet glacier goblet granite harbor harvest hazel helmet "
          "island ivory jasper kettle lagoon lantern lemon lily marble meadow mirror mitten nectar nickel oasis orchid "
          "otter paddle pebble pepper pillar pine planet plaza pocket quartz quill raven ribbon river rocket saddle "
          "salmon satin shadow silver spruce summit sunset tablet thimble thunder timber tulip tunnel velvet violin "
          "walnut willow window winter yarrow zephyr").split()


class RecallInserter:
    """Writes n_facts invented facts into the first ~30% of a row and asks for each in its last ~25%."""

    def __init__(self, tok, n_facts: int = 8, seed: int = 0):
        self.tok, self.n, self.rng = tok, n_facts, random.Random(seed)

    def _name(self) -> str:
        return "".join(self.rng.choice(_SYL) for _ in range(3)).capitalize()

    def _fact(self) -> tuple[str, str, str]:
        r, kind = self.rng, self.rng.randrange(3)
        if kind == 0:
            n, w = self._name(), r.choice(_WORDS)
            return f"Note: the access word for {n} is {w}.", f"Recall: the access word for {n} is", f" {w}."
        if kind == 1:
            v, w = "CFG_" + "".join(r.choice("ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(5)), r.choice(_WORDS)
            return f'{v} = "{w}"', f"print({v})  # prints", f' "{w}"'
        n, k = self._name(), r.randrange(100, 1000)
        return f"Fact: {n} lives in room {k}.", f"Question: which room does {n} live in? Answer: room", f" {k}."

    def _ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False).input_ids

    def apply(self, row: list[int]) -> tuple[list[int], list[int]]:
        """(new row of the same length, positions p whose next token row[p + 1] is part of an answer)."""
        T = len(row)
        facts = [self._fact() for _ in range(self.n)]
        nl = self._ids("\n")
        order = list(range(self.n))
        self.rng.shuffle(order)                       # asked in another order than written
        w_ids = [nl + self._ids(f[0]) + nl for f in facts]
        q_ids = [(nl + self._ids(facts[i][1]), self._ids(facts[i][2]) + nl) for i in order]
        added = sum(map(len, w_ids)) + sum(len(q) + len(a) for q, a in q_ids)
        if added > T // 2:
            return list(row), []
        row = row[:T - added]                         # the inserts make up the difference: nothing falls off the end
        L = len(row)
        writes = sorted(self.rng.sample(range(int(0.02 * L), int(0.30 * L)), self.n))
        asks = sorted(self.rng.sample(range(int(0.72 * L), int(0.95 * L)), self.n))
        inserts = [(p, w, None) for p, w in zip(writes, w_ids)]
        for p, (q, a) in zip(asks, q_ids):
            inserts.append((p, q, a[:len(a) - len(nl)]))
        inserts.sort(key=lambda x: x[0])
        out, focus, prev = [], [], 0
        for p, pre, ans in inserts:
            out += row[prev:p] + pre
            if ans is not None:
                focus += [len(out) - 1 + j for j in range(len(ans))]
                out += ans + nl
            prev = p
        out += row[prev:]
        out = out[:T]
        return out, [p for p in focus if p < T - 1]


@torch.no_grad()
def long_dependency(teacher, ids: torch.Tensor, nll_full: torch.Tensor, window: int, chunk: int, amp) -> torch.Tensor:
    """(B, T-1): the teacher's loss on the next token with at most `window` tokens of context (the better of two
    chunkings) minus its loss with the whole row. 0 where the position is within the first `window` tokens."""
    B, T = ids.shape
    head = teacher.lm_head()
    short = torch.full((B, T - 1), float("inf"), device=ids.device)
    for off in (0, window // 2):
        starts = list(range(off, T, window)) if off else list(range(0, T, window))
        if off:
            starts = [0] + starts
        bounds = [(s, min(T, (starts[k + 1] if k + 1 < len(starts) else T))) for k, s in enumerate(starts)]
        for s, e in bounds:
            if e - s < 2:
                continue
            seg = ids[:, s:e]
            with amp:
                h, _ = teacher.hidden(seg)
            h = h[:, :-1]
            tgt = seg[:, 1:]
            nll = torch.empty(tgt.shape, device=ids.device)
            hf, tf = h.reshape(-1, h.shape[-1]), tgt.reshape(-1)
            flat = nll.view(-1)
            for a in range(0, tf.shape[0], chunk):
                with amp:
                    lg = head(hf[a:a + chunk])
                flat[a:a + chunk] = F.cross_entropy(lg.float(), tf[a:a + chunk], reduction="none")
            short[:, s:e - 1] = torch.minimum(short[:, s:e - 1], nll)
            del h
    score = (short - nll_full).clamp_min(0)
    score[:, :window] = 0
    score[torch.isinf(score)] = 0
    return score


def pick_positions(T: int, P: int, gen: torch.Generator, recall: list[int] | None = None,
                   score: torch.Tensor | None = None, n_long: int = 0, min_score: float = 0.5) -> tuple[torch.Tensor, int, int]:
    """P positions of one row: the recall answers first, then up to n_long of the highest long-dependency scores
    (above min_score nats), then random ones. Returns (positions, n_recall, n_long_used)."""
    chosen: list[int] = []
    seen = set()
    for p in (recall or [])[:P]:
        if p not in seen:
            chosen.append(p); seen.add(p)
    n_rec = len(chosen)
    n_lg = 0
    if score is not None and n_long > 0:
        k = min(n_long, P - len(chosen))
        vals, idx = score.topk(min(k + len(chosen), score.numel()))
        for v, p in zip(vals.tolist(), idx.tolist()):
            if n_lg >= k or v < min_score:
                break
            if p not in seen:
                chosen.append(p); seen.add(p); n_lg += 1
    rest = [p for p in torch.randperm(T - 1, generator=gen).tolist() if p not in seen][: P - len(chosen)]
    return torch.tensor(chosen + rest, dtype=torch.long), n_rec, n_lg
