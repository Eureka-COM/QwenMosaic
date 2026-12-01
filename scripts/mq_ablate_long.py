"""How much a converted model relies on its long memories: the fixed evaluation set as trained, then
again with every converted layer's long (and cluster) memory set to output 0.

    python scripts/mq_ablate_long.py --model M --delta RUN/delta --evalset evalset.pt [--rows 16]

Prints one JSON line: {"as_trained": summary, "long_zeroed": summary (every converted layer),
"long_zeroed_gdn" / "long_zeroed_attn": only the layers that were Gated DeltaNet / softmax attention,
"delta_kl_trained": ...}.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mmllm.gdn_inject import zero_long_outputs  # noqa: E402
from mmllm.mosaic_qwen import MQConfig, convert_to_mosaic_qwen  # noqa: E402
from mmllm.mq_train import Teacher, evaluate_set, evalset_summary, load_base, load_evalset, pick_device, pick_dtype  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--delta", required=True)
    ap.add_argument("--evalset", required=True)
    ap.add_argument("--rows", type=int, default=16, help="rows per kind")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = pick_device(args.device)
    model, _tok = load_base(args.model, pick_dtype("auto", device), device)
    meta = json.loads((Path(args.delta) / "mq_config.json").read_text())
    known = set(MQConfig.__dataclass_fields__)
    cfg = MQConfig(**{k: v for k, v in meta["mq_config"].items() if k in known})
    mq = convert_to_mosaic_qwen(model, cfg, keep_teacher=True)
    mq.load_delta(args.delta)
    model.eval()
    teacher = Teacher(mq)
    evalset, es_meta = load_evalset(args.evalset)
    trained = es_meta.get("trained")
    def run():
        return evalset_summary(evaluate_set(mq, teacher, evalset, device, rows_per_kind=args.rows), trained)

    saved = {i: [m.proj_out.weight.detach().clone() for m in (l.block.long_memory, l.block.cluster_memory) if m is not None]
             for i, l in mq.layers.items()}

    def restore():
        with torch.no_grad():
            for i, l in mq.layers.items():
                for m, w in zip([m for m in (l.block.long_memory, l.block.cluster_memory) if m is not None], saved[i]):
                    m.proj_out.weight.copy_(w)

    a = run()
    out = {"as_trained": a}
    groups = {"long_zeroed": list(mq.layers),
              "long_zeroed_gdn": [i for i, l in mq.layers.items() if l.block_type == "linear_attention"],
              "long_zeroed_attn": [i for i, l in mq.layers.items() if l.block_type == "full_attention"]}
    for name, layers in groups.items():
        if not layers:
            continue
        zero_long_outputs(mq, layers)
        out[name] = run()
        restore()
    b = out["long_zeroed"]
    for k in ("kl_trained", "kl_untrained"):
        if k in a and k in b and a[k] is not None and b[k] is not None:
            out["delta_" + k] = round(b[k] - a[k], 5)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
