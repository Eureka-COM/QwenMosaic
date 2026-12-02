"""Run the generator over corpus/lm prompts (docs/plan-lm-data-2026-12-02.md section 2).

    python corpus/lm/generate.py --model M --out OUT [--stage qa|closed] [--shard I/N] [--engine vllm|hf]

Reads OUT/prompts.jsonl.gz (stage qa) or OUT/closed.jsonl.gz (stage closed); writes
OUT/gen[.I].jsonl.gz or OUT/closed_gen[.I].jsonl.gz with {"key", "lang", "out", "model"}. Shards are merged by
`--merge`. Non-thinking chat mode, temperature 0.3 (qa) / 0 (closed). Progress goes to OUT/gen_progress.jsonl.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import read_jsonl, write_jsonl  # noqa: E402

NAMES = {"qa": ("prompts.jsonl.gz", "gen"), "closed": ("closed.jsonl.gz", "closed_gen")}


def chat(tok, prompt: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def run_vllm(model: str, texts: list[str], temp: float, max_tokens: int, util: float, max_len: int) -> list[str]:
    from vllm import LLM, SamplingParams
    llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=util, max_model_len=max_len,
              limit_mm_per_prompt={"image": 0, "video": 0}, enable_prefix_caching=False)
    sp = SamplingParams(temperature=temp, top_p=0.95 if temp > 0 else 1.0, max_tokens=max_tokens, seed=0)
    return [o.outputs[0].text for o in llm.generate(texts, sp)]


def run_hf(model: str, texts: list[str], temp: float, max_tokens: int, bsz: int, prog) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model)
    tok.padding_side = "left"
    m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))      # similar lengths together: little padding
    texts = [texts[i] for i in order]
    outs = []
    for i in range(0, len(texts), bsz):
        enc = tok(texts[i:i + bsz], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with torch.no_grad():
            g = m.generate(**enc, max_new_tokens=max_tokens, do_sample=temp > 0, temperature=temp or None,
                           top_p=0.95 if temp > 0 else None, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        outs += tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        if (i // bsz) % 10 == 0:
            prog({"done": len(outs), "of": len(texts)})
    back = [""] * len(outs)
    for k, i in enumerate(order):
        back[i] = outs[k]
    return back


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", choices=list(NAMES), default="qa")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--engine", choices=["vllm", "hf"], default="hf")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bsz", type=int, default=16, help="hf engine only")
    ap.add_argument("--util", type=float, default=0.85, help="vllm gpu_memory_utilization")
    ap.add_argument("--merge", action="store_true", help="merge the shard files into one and stop")
    args = ap.parse_args()
    out = Path(args.out)
    src, dst = NAMES[args.stage]
    if args.merge:
        rows = [r for f in sorted(out.glob(f"{dst}.*.jsonl.gz")) for r in read_jsonl(f)]
        print(json.dumps({"merged": write_jsonl(out / f"{dst}.jsonl.gz", rows)}))
        return
    i, n = (int(x) for x in args.shard.split("/"))
    rows = [r for k, r in enumerate(read_jsonl(out / src)) if k % n == i]
    if args.limit:
        rows = rows[: args.limit]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    texts = [chat(tok, r["prompt"]) for r in rows]
    temp, max_tokens = (0.3, 200) if args.stage == "qa" else (0.0, 40)
    logf = out / "gen_progress.jsonl"
    prog = lambda d: open(logf, "a").write(json.dumps({"t": time.strftime("%H:%M:%S"), "stage": args.stage,
                                                        "shard": args.shard, **d}) + "\n")
    prog({"start": len(rows), "engine": args.engine})
    t0 = time.time()
    if args.engine == "vllm":
        outs = run_vllm(args.model, texts, temp, max_tokens, args.util, 2048)
    else:
        outs = run_hf(args.model, texts, temp, max_tokens, args.bsz, prog)
    name = Path(args.model).name
    res = [{"key": r["key"], "lang": r["lang"], "out": o, "model": name} for r, o in zip(rows, outs)]
    dst_f = out / (f"{dst}.jsonl.gz" if n == 1 else f"{dst}.{i}.jsonl.gz")
    write_jsonl(dst_f, res)
    prog({"finished": len(res), "minutes": round((time.time() - t0) / 60, 2)})
    print(json.dumps({"wrote": str(dst_f), "rows": len(res), "minutes": round((time.time() - t0) / 60, 2)}))


if __name__ == "__main__":
    main()
