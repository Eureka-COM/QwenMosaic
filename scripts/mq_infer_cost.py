"""Inference cost of reading a long text: the original model against a Memory Mosaics student.

    python scripts/mq_infer_cost.py --model M --haystack PG19.parquet --student NAME=DELTA --out DIR \
        [--lengths 8192,32768,65536,131072] [--no-teacher]

For each length: one forward over the whole text (no gradient), the logits of the last position only.
Reported: wall time (after a warm-up pass at the same length), peak GPU memory, and the memory a generation cache would have to keep
per token, counted from the configuration (no cache is implemented for the students yet):
  teacher: the full-attention layers' keys and values (GDN layers keep a fixed-size state);
  student: every layer's long-memory keys and values (the windowed attention keeps a fixed number of tokens).
A length that does not fit in memory is recorded as "oom" and the longer ones are skipped.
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


def text_ids(tok, haystack: str, n: int) -> list[int]:
    import pyarrow.parquet as pq
    ids: list[int] = []
    for t in pq.read_table(haystack, columns=["text"]).column("text").to_pylist():
        ids += tok(t, add_special_tokens=False).input_ids
        if len(ids) >= n:
            break
    return ids[:n]


def cache_bytes_per_token(model_cfg, mq_cfg: dict | None) -> dict:
    t = getattr(model_cfg, "text_config", model_cfg)
    types = list(t.layer_types)
    attn = types.count("full_attention")
    teacher = attn * 2 * t.num_key_value_heads * t.head_dim * 2
    out = {"teacher_full_attention_layers": attn, "teacher_bytes_per_token": teacher}
    if mq_cfg:
        layers = len(mq_cfg.get("layers") or range(len(types)))
        student = layers * mq_cfg["n_long_heads"] * 2 * mq_cfg["head_dim"] * 2
        out.update({"student_long_memory_layers": layers, "student_bytes_per_token": student,
                    "student_fixed_window_tokens": mq_cfg.get("window")})
    return out


@torch.no_grad()
def measure(model, ids, device, lengths) -> dict:
    from mq_assoc import logits_at
    res = {}
    for L in lengths:
        x = ids[:L]
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            logits_at(model, x, device, torch.tensor([L - 1], device=device))      # warm-up: kernels built for L
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            logits_at(model, x, device, torch.tensor([L - 1], device=device))
            torch.cuda.synchronize()
            res[L] = {"seconds": round(time.time() - t0, 2),
                      "peak_gib_over_weights": round((torch.cuda.max_memory_allocated() - base) / 2 ** 30, 2),
                      "tokens_per_s": round(L / (time.time() - t0))}
        except torch.OutOfMemoryError:
            res[L] = "oom"
            torch.cuda.empty_cache()
            break
        print(json.dumps({"length": L, **(res[L] if isinstance(res[L], dict) else {"oom": True})}), flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--haystack", required=True)
    ap.add_argument("--student", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default="8192,32768,65536,131072")
    ap.add_argument("--no-teacher", action="store_true")
    args = ap.parse_args()
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    device = "cuda"
    lengths = [int(v) for v in args.lengths.split(",")]
    tok = AutoTokenizer.from_pretrained(args.model)
    ids = text_ids(tok, args.haystack, max(lengths))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    result = {"args": vars(args), "gpu": torch.cuda.get_device_name(0), "models": {}}
    save = lambda: (out / "infer_cost.json").write_text(json.dumps(result, indent=1))
    cfg = AutoConfig.from_pretrained(args.model)
    if not args.no_teacher:
        m = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device).eval()
        print("teacher", flush=True)
        result["models"]["teacher"] = measure(m, ids, device, lengths)
        result["cache"] = cache_bytes_per_token(cfg, None)
        save(); del m; torch.cuda.empty_cache()
    from mmllm.mosaic_qwen import load_mosaic_qwen
    for spec in args.student:
        name, delta = spec.split("=", 1)
        mq, _ = load_mosaic_qwen(args.model, delta, dtype=torch.bfloat16, device=device)
        mq.fixed_skip()
        print(name, flush=True)
        result["models"][name] = measure(mq.model, ids, device, lengths)
        mqc = json.loads((Path(delta) / "mq_config.json").read_text())["mq_config"]
        result["cache"] = cache_bytes_per_token(cfg, mqc)
        save(); del mq; torch.cuda.empty_cache()
    print(json.dumps(result["cache"]))


if __name__ == "__main__":
    main()
