"""M+: put a Qwen3.5 / Qwen3.8 Gated DeltaNet into the official DeltaNet short memory of a
converted block (MQConfig.linear_short = "deltanet"), so that the block starts close to the
original layer instead of from random weights.

What the two compute (per head; Qwen: transformers Qwen3_5GatedDeltaNet, official:
third_party/MemoryMosaics/model/common/deltanet.py):

    Qwen      q, k, v = SiLU(causal_conv4(W_qkv x))      q, k unit length (in the kernel)
              beta = sigmoid(W_b x),  g = -exp(A_log) softplus(W_a x + dt_bias)
              o = RMSNorm_w(S^T q / sqrt(d)) * SiLU(W_z x)             out = W_o o
    official  q = W_q x,  k = unit(W_k x),  v = W_v x
              beta = sigmoid(W_beta x),  g = -softplus(W_decay x + dt_bias) exp(A_log)
              o = (S^T q / sqrt(d)) * exp(value_scale) * sigmoid(W_gate x)  out = W_out o

Copied exactly: W_q, W_k, W_v (the rows of W_qkv), W_beta = W_b, W_decay = W_a, A_log, dt_bias.
W_out = W_o with the gated norm's weight w folded into its columns. Not representable (left
to training): the short convolution and its SiLU, the query's unit length, the RMS normalisation
of the output and its element-wise SiLU(z) gate. The gate starts at W_gate = 0 (sigmoid = 1/2)
and value_scale at log 2, then one gain per layer is fitted on real inputs by least squares
(fit_gains), so the output starts at the right size.

When the original has fewer key heads than value heads (Qwen3.8-27B: 16 and 48), the official
memory gets as many heads as value heads and each key head's rows of W_q, W_k are repeated
(Qwen repeats q and k the same way).
"""

from __future__ import annotations

import math

import torch

from .mosaic_qwen import MosaicQwen


def _gdn_layers(mq: MosaicQwen) -> list[int]:
    return [i for i, l in mq.layers.items()
            if l.block_type == "linear_attention" and type(l.block.short_memory).__name__ in ("DeltaNet", "GDNShort")]


@torch.no_grad()
def inject(mq: MosaicQwen) -> dict:
    """Copy every converted GDN layer's weights into its DeltaNet short memory. Needs the teacher
    (the original layers kept by the conversion). Returns what was done per layer."""
    report = {}
    for i in _gdn_layers(mq):
        if type(mq.layers[i].block.short_memory).__name__ == "GDNShort":
            continue                     # T1: already the layer's own GDN
        gdn = mq.state.orig[i].linear_attn
        dn = mq.layers[i].block.short_memory
        Hk, Hv, dk, dv = gdn.num_k_heads, gdn.num_v_heads, gdn.head_k_dim, gdn.head_v_dim
        if dn.n_heads != Hv or dn.head_dim != dk or dk != dv:
            raise ValueError(f"layer {i}: DeltaNet {dn.n_heads}x{dn.head_dim} does not match the GDN "
                             f"({Hv} value heads, key dim {dk}, value dim {dv})")
        W = gdn.in_proj_qkv.weight
        kd = Hk * dk
        wq, wk, wv = W[:kd], W[kd:2 * kd], W[2 * kd:]
        rep = Hv // Hk
        if rep > 1:     # repeat each key head's rows (Qwen's repeat_interleave on heads)
            wq = wq.view(Hk, dk, -1).repeat_interleave(rep, 0).reshape(Hv * dk, -1)
            wk = wk.view(Hk, dk, -1).repeat_interleave(rep, 0).reshape(Hv * dk, -1)
        dt = dn.proj_q.weight.dtype
        dn.proj_q.weight.copy_(wq.to(dt))
        dn.proj_k.weight.copy_(wk.to(dt))
        dn.proj_v.weight.copy_(wv.to(dt))
        dn.proj_beta.weight.copy_(gdn.in_proj_b.weight.to(dt))
        dn.proj_decay.weight.copy_(gdn.in_proj_a.weight.to(dt))
        dn.A_log.copy_(gdn.A_log.float().to(dn.A_log.dtype))
        dn.dt_bias.copy_(gdn.dt_bias.float().to(dn.dt_bias.dtype))
        w = gdn.norm.weight.float()                                     # (dv,), the same for every head
        wo = gdn.out_proj.weight.float().view(-1, Hv, dv) * w.view(1, 1, dv)
        dn.proj_out.weight.copy_(wo.reshape(-1, Hv * dv).to(dt))
        dn.value_scale.fill_(math.log(2.0))
        if getattr(dn, "memory_gate", False):
            dn.proj_gate.weight.zero_()
        report[i] = {"heads": Hv, "key_heads": Hk, "repeated": rep}
    return report


@torch.no_grad()
def zero_long_outputs(mq: MosaicQwen, layers=None) -> int:
    """Start the long (and cluster) memories of these layers at zero output (proj_out = 0): the
    block then adds what its short memory adds. Their values still get gradients."""
    n = 0
    for i, l in mq.layers.items():
        if layers is not None and i not in layers:
            continue
        for m in (l.block.long_memory, l.block.cluster_memory):
            if m is not None:
                m.proj_out.weight.zero_(); n += 1
    return n


@torch.no_grad()
def short_error(mq: MosaicQwen, model, rows: torch.Tensor, device, fit: bool = False) -> dict:
    """Per converted GDN layer, on the original model's inputs: the relative error of the short
    memory alone against the original mixer, |short(norm(x)) - mixer(x)|^2 / |mixer(x)|^2.
    With fit=True, first scale each layer's output by the least-squares gain (into value_scale)."""
    layers = _gdn_layers(mq)
    num = {i: 0.0 for i in layers}; den = {i: 0.0 for i in layers}; dot = {i: 0.0 for i in layers}
    oo = {i: 0.0 for i in layers}
    st = mq.state

    def cap(i, x, mixed, _out):
        if i not in num:
            return
        blk = mq.layers[i].block
        norm = blk.short_norm if blk.layout != "flat" else blk.attention_norm
        B, T, _ = x.shape
        o, _ = blk.short_memory(norm(x), None, st.positions(B, T, x.device), None)
        o, m = o.float(), mixed.float()
        num[i] += (o - m).pow(2).sum().item(); den[i] += m.pow(2).sum().item()
        dot[i] += (o * m).sum().item(); oo[i] += o.pow(2).sum().item()

    def run():
        for r in range(rows.shape[0]):
            with mq.teacher(capture=cap):
                model(input_ids=rows[r:r + 1].to(device), use_cache=False)

    run()
    out = {"before": {i: round(num[i] / max(den[i], 1e-30), 4) for i in layers}}
    if fit:
        gains = {}
        for i in layers:
            g = dot[i] / max(oo[i], 1e-30)
            gains[i] = g
            if g > 0:
                dn = mq.layers[i].block.short_memory
                dn.value_scale.add_(math.log(g))
        for d in (num, den, dot, oo):
            for i in layers:
                d[i] = 0.0
        run()
        out["gain"] = {i: round(gains[i], 4) for i in layers}
        out["after_fit"] = {i: round(num[i] / max(den[i], 1e-30), 4) for i in layers}
    key = "after_fit" if fit else "before"
    out["mean"] = round(sum(out[key].values()) / max(len(layers), 1), 4)
    return out
