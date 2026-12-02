"""MosaicQwen stage 1: train the new memories of every converted layer, layer by layer.

Convert the model (every attention layer -> one official Memory Mosaics block), then run
the ORIGINAL model once per batch (no gradient). At each converted layer, the layer's
input x and the output of its original mixer m(x) are handed to that layer's new memories,
which take one gradient step on

    | short(h) + long(h) - m(x) |^2 / | m(x) |^2          h = attention_norm(x)

Every layer has its own loss and its own parameters, so nothing is back-propagated through
the rest of the model: one forward pass of the base model per batch, and the memories of
all layers learn at once. (Same idea as step 1 of RADLADS, arXiv:2505.03005.)

    python scripts/mq_stage1.py --model Qwen/Qwen3.5-0.8B --data data/cosmopedia-100k \
        --seq-len 2048 --bsz 4 --tokens 20e6 --out runs/s1

Output in --out: progress.jsonl (one line per logged step / evaluation), delta/ (the
trained memories: safetensors shards + mq_config.json), optim.pt (to resume), result.json.
Resume with --resume <an earlier --out>.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mmllm import official  # noqa: E402
from mmllm.mosaic_qwen import MQConfig, convert_to_mosaic_qwen  # noqa: E402
from mmllm.mq_data import load_source, make_packer, sep_token_id  # noqa: E402
from mmllm.mq_train import (Budget, Progress, Teacher, evaluate, evaluate_set, evalset_summary, gpu_stats,  # noqa: E402
                            load_base, load_evalset, load_optimizer, lr_at, pick_device, pick_dtype, resume_point,
                            save_optimizer, write_json)
from mmllm.store import open_store  # noqa: E402


def add_conversion_args(ap: argparse.ArgumentParser) -> None:
    d = MQConfig.from_upstream_mmv2()
    ap.add_argument("--short-heads", type=int, default=d.n_short_heads)
    ap.add_argument("--long-heads", type=int, default=d.n_long_heads)
    ap.add_argument("--head-dim", type=int, default=d.head_dim)
    ap.add_argument("--window", type=int, default=d.window)
    ap.add_argument("--skip", type=int, default=d.skip)
    ap.add_argument("--random-skip", type=int, default=d.random_skip)
    ap.add_argument("--layout", default=d.layout, choices=["flat", "short_flat", "short_long_cluster"])
    ap.add_argument("--replace", default="attention", help="attention | all | layers:i,j,... (exactly those layers)")
    ap.add_argument("--long-key-feature", default=None, choices=["leaky_average", "plain"],
                    help="the long memory's key (default: upstream MMv2's)")
    ap.add_argument("--init-seed", type=int, default=42)
    ap.add_argument("--linear-short", default="mosaics", choices=["mosaics", "deltanet", "gdn"],
                    help="deltanet: the short memory of the layers that were Gated DeltaNet is upstream's DeltaNet (M+); "
                         "gdn: it is a copy of the layer's own Gated DeltaNet (T1)")
    ap.add_argument("--linear-short-heads", type=int, default=None)
    ap.add_argument("--gdn-shared", action="store_true",
                    help="with --linear-short gdn: run the original GDN modules in place (no copies, never trained; large models)")
    ap.add_argument("--attn-short", default="mosaics", choices=["mosaics", "orig"],
                    help="orig (T2): the attention layers' short memory is the layer's own attention over the last --window "
                         "tokens (0 = all), frozen with --freeze-gdn-short; the Mosaics long memory reads beyond")
    ap.add_argument("--gdn-horizon", type=int, default=0,
                    help="with --linear-short gdn: cap the GDN's decay so it keeps at most 1%% of what it wrote H tokens "
                         "ago; the rest has to come from the layer's Mosaics long memory (0 = the teacher's GDN)")
    ap.add_argument("--short-sinks", type=int, default=0,
                    help="the short memory also reads the first N tokens of the row (attention sinks)")
    ap.add_argument("--freeze-gdn-short", action="store_true",
                    help="with --linear-short gdn: the copied Gated DeltaNets are not trained (only the new parts are)")
    # rows of several documents (plan section 10, step 2)
    ap.add_argument("--bias", default="causal", choices=["causal", "doc_causal"],
                    help="doc_causal: short and long memories read the current document only")
    ap.add_argument("--cluster-heads", type=int, default=0,
                    help="heads of the cluster memory, which reads the earlier documents of the row (needs --bias doc_causal)")
    ap.add_argument("--cluster-key-feature", default="leaky_average", choices=["leaky_average", "plain"])


def add_row_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--rows", default="random", choices=["random", "cluster"],
                    help="random: documents in random order; cluster: every row holds related documents (one k-means cluster)")
    ap.add_argument("--cluster-size", type=int, default=60, help="documents per cluster on average (--rows cluster)")
    ap.add_argument("--holdout-frac", type=float, default=0.05, help="share of the documents, as whole clusters, kept for evaluation")
    ap.add_argument("--cluster-cache", default=None, help="directory where the clusters are kept between runs")
    ap.add_argument("--holdout-docs", type=int, default=64,
                    help="documents per source kept away from training (the last ones read; --rows random). Use the "
                         "same --docs and --holdout-docs as scripts/mq_evalset.py so its rows are never trained on")


def add_schedule_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--lr-schedule", default="cosine", choices=["cosine", "constant"],
                    help="after the warm-up: cosine decay to lr * --lr-min-ratio, or the peak held")
    ap.add_argument("--evalset", default=None, help="the fixed evaluation set (scripts/mq_evalset.py), measured with every evaluation")
    ap.add_argument("--evalset-rows", type=int, default=16, help="rows per kind in the evaluations during training "
                    "(the last evaluation uses --evalset-final-rows)")
    ap.add_argument("--evalset-final-rows", type=int, default=0, help="rows per kind in the last evaluation (0 = all)")


def row_packer(args, tok, sources, max_doc=None, seed=None):
    kw = ({"cluster_size": args.cluster_size, "holdout_frac": args.holdout_frac, "cache_dir": args.cluster_cache}
          if args.rows == "cluster" else {})
    if args.rows != "cluster":
        kw["holdout"] = args.holdout_docs
        kw["whole_chats"] = bool(getattr(args, "focus_answers", 0)) or getattr(args, "whole_chats", False)
    return make_packer(args.rows, tok, sources, args.seq_len, seed=args.seed if seed is None else seed, max_doc=max_doc, **kw)


def conversion_config(args, tok=None) -> MQConfig:
    if args.cluster_heads and args.bias != "doc_causal":
        raise SystemExit("--cluster-heads needs --bias doc_causal (the cluster memory reads earlier documents)")
    docs = {}
    if args.bias == "doc_causal":
        if tok is None:
            raise SystemExit("--bias doc_causal needs the tokenizer (where documents end)")
        docs = dict(attn_bias_type="doc_causal", n_cluster_heads=args.cluster_heads,
                    cluster_key_feature=args.cluster_key_feature, eos_token_id=sep_token_id(tok))
    return MQConfig.from_upstream_mmv2(
        n_short_heads=args.short_heads, n_long_heads=args.long_heads, head_dim=args.head_dim, window=args.window,
        skip=args.skip, random_skip=args.random_skip, layout=args.layout, replace=args.replace,
        init_seed=args.init_seed, base_model=args.model,
        linear_short=getattr(args, "linear_short", "mosaics"), linear_short_heads=getattr(args, "linear_short_heads", None),
        short_sinks=getattr(args, "short_sinks", 0), gdn_shared=getattr(args, "gdn_shared", False),
        gdn_horizon=getattr(args, "gdn_horizon", 0), attn_short=getattr(args, "attn_short", "mosaics"),
        **({"long_key_feature": args.long_key_feature} if getattr(args, "long_key_feature", None) else {}), **docs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", action="append", required=True, help="PATH[:FIELD][@WEIGHT], repeatable")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--store", default=None, help="dir:PATH or github-release:TAG: every save is also pushed there, "
                    "and a run starts from what is there (large models; see mmllm/store.py)")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--max-doc", type=int, default=None)
    ap.add_argument("--bsz", type=int, default=4)
    ap.add_argument("--tokens", type=float, default=None, help="total training tokens (overrides --steps)")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-min-ratio", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--no-train-norms", action="store_true")
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-rows", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every-min", type=float, default=20)
    ap.add_argument("--save-dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--shard-mb", type=int, default=90)
    ap.add_argument("--no-optim-save", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-quantum", type=int, default=64, help="random long-memory skip in multiples of this (1 = upstream)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp32"])
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--docs", type=int, default=200_000, help="documents read per source")
    ap.add_argument("--init-gain", action="store_true", help="with --init teacher-*: fit one output gain per layer by "
                    "least squares on real inputs (the error before training is then at most 1)")
    ap.add_argument("--init", default="upstream", choices=["upstream", "teacher-ov", "teacher-ovk", "gdn"],
                    help="where the memories start: upstream's random values, or the original mixer's weights "
                         "(values and output; with -ovk the keys too). See mmllm/teacher_init.py")
    ap.add_argument("--unit", default="layer", choices=["layer", "block"],
                    help="layer: the memories learn the original mixer's output (RADLADS step 1). block: the whole "
                         "converted block (memories + its FFN through LoRA + norms) learns the original layer's output, "
                         "on the original model's input to that layer")
    ap.add_argument("--lora-r", type=int, default=32, help="--unit block: rank of the LoRA on the block's FFN")
    add_conversion_args(ap)
    add_row_args(ap)
    add_schedule_args(ap)
    args = ap.parse_args()

    device = pick_device(args.device)
    dtype = pick_dtype(args.dtype, device)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    prog = Progress(out, resume=bool(args.resume) and Path(args.resume).resolve() == out.resolve())
    budget = Budget(args.max_minutes)

    model, tok = load_base(args.model, dtype, device)
    mq = convert_to_mosaic_qwen(model, conversion_config(args, tok), keep_teacher=True)
    block_unit = args.unit == "block"
    if block_unit and args.lora_r > 0:      # --lora-r 0: the FFN stays exactly Qwen's (no LoRA at all)
        mq.add_lora(r=args.lora_r)
    mq.set_trainable(memories=True, norms=not args.no_train_norms, lora=False)
    norm_names = ("attention_norm", "short_norm", "cluster_norm") + (("ffn_norm",) if block_unit else ())
    frozen = ({id(p) for l in mq.layers.values() if type(l.block.short_memory).__name__ in ("GDNShort", "AttnShort")
               for p in l.block.short_memory.parameters()} if getattr(args, "freeze_gdn_short", False) else set())
    by_layer = {i: [p for m in l.memories() for p in m.parameters() if id(p) not in frozen] +
                   ([] if args.no_train_norms else [p for n in norm_names if getattr(l.block, n, None) is not None
                                                    for p in getattr(l.block, n).parameters()])
                for i, l in mq.layers.items()}
    if block_unit:          # the LoRA of the converted blocks' FFN (other layers' LoRA stays zero and frozen)
        for key, w in (getattr(mq, "lora", None) or {}).items():
            li = int(key.split(".")[1])
            if li in by_layer:
                by_layer[li] += [w.lora_A, w.lora_B]
    else:                   # the layer unit never changes ffn_norm (the FFN is not part of its loss)
        for l in mq.layers.values():
            l.block.ffn_norm.weight.requires_grad_(False)
    for p in mq.model.parameters():
        p.requires_grad_(False)
    params = [p for ps in by_layer.values() for p in ps]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    sources = [load_source(s, args.docs) for s in args.data]
    packer = row_packer(args, tok, sources, max_doc=args.max_doc)
    eval_rows = packer.eval_rows(args.eval_rows)
    tokens_per_step = args.bsz * args.seq_len
    total_steps = int(args.tokens // tokens_per_step) if args.tokens else args.steps
    teacher = Teacher(mq)
    evalset, evalset_meta = load_evalset(args.evalset) if args.evalset else (None, None)
    init_report = None
    if args.init == "gdn" and not args.resume:
        # M+: the GDN layers' DeltaNet short memories start as the original GDN (mmllm/gdn_inject.py),
        # their long memories at zero output; one output gain per layer fitted on held-out rows
        from mmllm.gdn_inject import inject, short_error, zero_long_outputs
        t1 = getattr(args, "linear_short", "mosaics") == "gdn"
        init_report = {"inject": {} if t1 else inject(mq)}
        gdn = ([i for i, l in mq.layers.items() if type(l.block.short_memory).__name__ in ("GDNShort", "AttnShort")] if t1
               else list(init_report["inject"]))
        init_report["long_zeroed"] = zero_long_outputs(mq, gdn)
        init_report["short_error"] = short_error(mq, model, packer.eval_rows(4, seed=4242), device, fit=not t1)
        prog.log("init", 0, **{k: v for k, v in init_report.items() if k != "inject"})
    elif args.init != "upstream" and not args.resume:
        from mmllm.teacher_init import calibrate_value_scale, teacher_init
        init_report = teacher_init(mq, args.init.split("-")[1])
        init_report["value_scale"] = calibrate_value_scale(mq, model, packer.eval_rows(4, seed=4242), device)
        if args.init_gain:
            from mmllm.teacher_init import fit_output_gain
            init_report["gain"] = fit_output_gain(mq, model, packer.eval_rows(4, seed=4242), device)

    store = open_store(args.store)
    resume_dir = Path(args.resume) if args.resume else None
    if resume_dir is None and store is not None and store.pull(out / "delta"):
        resume_dir = out
    step, tokens, resumed_step = 0, 0, None
    if resume_dir is not None:
        mq.load_delta(resume_dir / "delta")
        step, tokens = resume_point(resume_dir, opt, stage=1)
        resumed_step = step if not (resume_dir / "optim.pt").exists() else None
        for _ in range(step):                        # same data order as an uninterrupted run
            packer.batch(args.bsz)

    info = {"stage": 1, "args": vars(args), "device": str(device), "dtype": str(dtype),
            "backends": official.backends(device), "mq_config": mq.cfg.__dict__,
            "memory_parameters": mq.num_memory_parameters(), "trainable": sum(p.numel() for p in params),
            "attention_parameters_in_student": len(mq.attention_parameters()),
            "data": packer.describe(), "total_steps": total_steps, "tokens_per_step": tokens_per_step,
            "init": args.init, "init_report": init_report, "unit": args.unit, "lr_schedule": args.lr_schedule,
            "evalset": args.evalset}
    write_json(out / "run.json", info)
    prog.log("start", step, layers=mq.cfg.layers, memory_parameters=info["memory_parameters"],
             total_steps=total_steps, backends=info["backends"],
             resumed_from=str(resume_dir) if resume_dir is not None else None, store=store.describe() if store else None)

    def save(tag: str) -> None:
        mq.save_delta(out / "delta", dtype=torch.bfloat16 if args.save_dtype == "bf16" else None,
                      shard_mb=args.shard_mb, extra={"stage": 1, "step": step, "tokens": tokens, "tag": tag})
        if not args.no_optim_save:
            save_optimizer(opt, out / "optim.pt", step, tokens)
        if store is not None:
            store.push(out / "delta")

    def run_eval(final: bool = False) -> dict:
        m = evaluate(mq, teacher, eval_rows, device)
        prog.log("eval", step, tokens=tokens, **m, **gpu_stats())
        if evalset is not None:
            es = evaluate_set(mq, teacher, evalset, device,
                              rows_per_kind=(args.evalset_final_rows or None) if final else args.evalset_rows)
            summ = evalset_summary(es, evalset_meta.get("trained"))
            prog.log("evalset", step, tokens=tokens, final=final, **summ,
                     **({"by_kind": es} if final else {}))
            m["evalset"] = {"summary": summ, **({"by_kind": es} if final else {})}
        return m

    losses: dict[int, float] = {}

    def local_step(i, x, mixed, out):
        with torch.enable_grad():
            if block_unit:
                # the converted block on the original model's input to the layer, against the original
                # layer's output; the error is measured on what the layer adds (out - x), as the layer unit does
                st = mq.state
                st.teacher = False                   # LoRA on (it is off in teacher mode)
                try:
                    pred = mq.layers[i](x.detach())
                finally:
                    st.teacher = True
                xd = x.detach().float()
                target = out.detach().float() - xd
                pred = pred.float() - xd
            else:
                pred = mq.layers[i].memory_residual(x.detach()).float()
                target = mixed.detach().float()
            loss = (pred - target).pow(2).mean() / target.pow(2).mean().clamp_min(1e-12)
            loss.backward()
        losses[i] = loss.item()

    last_eval = run_eval() if step == 0 else None
    last_save = time.time()
    t_log, tok_log = time.time(), tokens
    stopped = "done"
    model.eval()
    while step < total_steps:
        if budget.exhausted():
            stopped = "budget"
            break
        lr = lr_at(step, total_steps, args.lr, args.warmup, args.lr_min_ratio, args.lr_schedule)
        if resumed_step is not None:                 # no optimizer state: ease back in
            lr *= min(1.0, (step - resumed_step + 1) / 20)
        for g in opt.param_groups:
            g["lr"] = lr
        ids = packer.batch(args.bsz).to(device)
        mq.sample_skip(step, args.seed, quantum=args.skip_quantum)
        losses.clear()
        with torch.no_grad(), mq.teacher(capture=local_step):
            model(input_ids=ids, use_cache=False)
        if not all(torch.isfinite(torch.tensor(v)) for v in losses.values()):
            opt.zero_grad(set_to_none=True)
            prog.log("nonfinite", step, loss_layers={str(k): v for k, v in losses.items()})
            raise SystemExit("non-finite loss: stopping")
        if args.clip > 0:
            for ps in by_layer.values():
                torch.nn.utils.clip_grad_norm_(ps, args.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        tokens += tokens_per_step
        if step % args.log_every == 0 or step == total_steps:
            now = time.time()
            prog.log("step", step, tokens=tokens, loss=round(sum(losses.values()) / len(losses), 5),
                     loss_layers={str(k): round(v, 4) for k, v in sorted(losses.items())}, lr=round(lr, 7),
                     tok_per_s=round((tokens - tok_log) / max(now - t_log, 1e-6), 1), **gpu_stats())
            t_log, tok_log = now, tokens
        if step % args.eval_every == 0 and step < total_steps:
            last_eval = run_eval()
        if (time.time() - last_save) / 60 >= args.save_every_min:
            save("periodic"); last_save = time.time()
            prog.log("saved", step, tokens=tokens)

    mq.fixed_skip()
    last_eval = run_eval(final=True)
    save(stopped)
    write_json(out / "result.json", {"stage": 1, "status": stopped, "step": step, "total_steps": total_steps,
                                     "tokens": tokens, "eval": last_eval, "minutes": round(budget.minutes(), 1),
                                     "backends": official.backends(device)})
    prog.log("done" if stopped == "done" else "stopped", step, tokens=tokens, status=stopped)


if __name__ == "__main__":
    main()
