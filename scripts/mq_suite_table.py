"""One table from the evaluation suite (scripts/vast_suite.sh): every model of OUT/<name>/ next to the teacher.

    python scripts/mq_suite_table.py OUT > table.md      (also writes OUT/suite.json)

Columns:
  KL tr / untr  KL to the teacher on the fixed set, trained / untrained kinds, and PPL ratio (mq_ablate_long.py)
  KL ja         Japanese Wikipedia rows only
  dKL GDN-long / attn-long   rise of KL (trained) with those long memories set to 0
  ARC-E ARC-C HSwag JCQA      answer text scored (mq_mcbench.py)
  MMLU letter / text          letter after the options / answer text without options; "A share" = how often A is picked
  MMLU letter, GDN-long 0 / attn-long 0
  pairs 16k / 32k (far half)  key-value recall (mq_assoc.py)
  needle16 4k / 16k / 32k     one target among 16 needles in book text (mq_ruler.py niah_multikey)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def last_json(p: Path):
    if not p.exists() or not p.stat().st_size:
        return None
    lines = [l for l in p.read_text().splitlines() if l.startswith("{")]
    return json.loads(lines[-1]) if lines else None


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def main() -> None:
    out = Path(sys.argv[1])
    names = ["teacher"] + sorted(d.name for d in out.iterdir() if d.is_dir() and d.name != "teacher")
    rows = {}
    for n in names:
        d = out / n
        r = {}
        a = last_json(d / "ablate_long.json")
        if a:
            t = a["as_trained"]
            r["kl"] = (t.get("kl_trained"), t.get("kl_untrained"))
            r["ppl"] = (t.get("ppl_ratio_trained"), t.get("ppl_ratio_untrained"))
            r["kl_ja"] = t.get("kl_by_kind", {}).get("wiki-ja")
            for k, lab in (("long_zeroed_gdn", "dkl_gdn"), ("long_zeroed_attn", "dkl_attn")):
                if k in a and t.get("kl_trained") is not None:
                    r[lab] = a[k]["kl_trained"] - t["kl_trained"]
        b = load(d / "bench" / "bench.json")
        if b:
            r["bench"] = next(iter(b["models"].values()))
        m = load(d / "mmlu.json")
        if m:
            key = n if n in m else next(iter(m))
            base = m.get(key) or m.get("teacher")
            r["mmlu"] = base
            for c in ("gdn", "attn"):
                if f"{key}/zero_{c}" in m:
                    r[f"mmlu_zero_{c}"] = m[f"{key}/zero_{c}"]["letter_acc"]
        s = load(d / "assoc" / "assoc.json")
        if s:
            v = s["models"].get(n) or s["models"].get("teacher")
            if v:
                r["pairs"] = {k: (x["accuracy"], x.get("accuracy_far_half")) for k, x in v["pairs"].items()}
        u = load(d / "ruler" / "ruler.json")
        if u:
            v = u["models"].get(n) or u["models"].get("teacher")
            if v and "niah_multikey" in v:
                r["needle16"] = v["niah_multikey"]
        rows[n] = r
    (out / "suite.json").write_text(json.dumps(rows, indent=1))

    f = lambda x, d=3: "—" if x is None else f"{x:.{d}f}"
    def a_share(mm):
        if not mm:
            return "—"
        p = mm.get("pred_letters", {})
        tot = sum(p.values()) or 1
        return f"{p.get('A', 0) / tot:.2f}"
    print("| model | KL tr / untr | PPL tr | KL ja | dKL GDN-long | dKL attn-long | ARC-E | ARC-C | HSwag | JCQA | MMLU letter | MMLU text | A share | MMLU GDN-long 0 | MMLU attn-long 0 | pairs 16k | pairs 32k | needle16 4k/16k/32k |")
    print("|" + "---|" * 19)
    for n, r in rows.items():
        kl = r.get("kl", (None, None)); b = r.get("bench", {}); mm = r.get("mmlu") or {}
        p = r.get("pairs", {}); nd = r.get("needle16", {})
        pr = lambda k: "—" if k not in p else f"{p[k][0]:.2f} ({f(p[k][1], 2)})"
        print(f"| {n} | {f(kl[0])} / {f(kl[1])} | {f(r.get('ppl', (None,))[0], 2)} | {f(r.get('kl_ja'))} | "
              f"{f(r.get('dkl_gdn'))} | {f(r.get('dkl_attn'))} | {f(b.get('ARC-Easy'), 2)} | {f(b.get('ARC-Challenge'), 2)} | "
              f"{f(b.get('HellaSwag'), 2)} | {f(b.get('JCQA'), 2)} | {f(mm.get('letter_acc'), 2)} | {f(mm.get('text_acc'), 2)} | "
              f"{a_share(mm)} | {f(r.get('mmlu_zero_gdn'), 2)} | {f(r.get('mmlu_zero_attn'), 2)} | {pr('1500')} | {pr('3000')} | "
              f"{' / '.join(f(nd.get(L), 2) for L in ('4096', '16384', '32768')) if nd else '—'} |")


if __name__ == "__main__":
    main()
