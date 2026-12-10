"""Qwen3.8-Flash-Next MTP draft block (T=1) and draft head.

The target graph exposes its final residual (before the output HC mixer) as
``h_nextn``.  The MTP block concatenates ``norm(embedding(q))`` with
``norm(h_{q-1})`` per HC stream, projects through ``nextn.eh_proj``, and then
runs the same HC-attention / QSA / HC-FFN / MoE stack as a decode layer, on the
MTP block's own paged QSA state.  The draft head is the nextn HC mixer followed
by the shared NVFP4 lm_head.

Draft-side weights are always NVFP4 in the kernel contract: the loader
quantises any source tensor that is still BF16 (notably ``eh_proj`` and, for
the r13q ``best`` GGUF, the MTP QSA projections).  Quantisation errors only
change the acceptance rate; every drafted token is verified by the target.
"""

from __future__ import annotations

import numpy as np
import torch

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.attention.attn_utils.common import rmsnorm
from sgl_kernel_axera.models.kernel import create_kernel
from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.qwen38_fn.model import (
    BRANCHES,
    HIDDEN,
    _hc_write_tiled,
    _moe_layer,
    _view,
    lm_head_value,
)
from sgl_kernel_axera.models.qwen38_fn.ops import bank_linear
from sgl_kernel_axera.models.qwen38_fn.qsa_layer import qsa_layer_value

HC_SCALE = (
    "hc_attn_down_scale", "hc_attn_down_scale2",
    "hc_attn_up_scale", "hc_attn_up_scale2",
    "hc_ffn_down_scale", "hc_ffn_down_scale2",
    "hc_ffn_up_scale", "hc_ffn_up_scale2",
)
QSA_SCALE = tuple(
    f"qsa_w_{name}_{suffix}"
    for name in ("q", "k", "v", "o")
    for suffix in ("scale", "scale2")
) + (
    "qsa_w_index_qk_scale", "qsa_w_index_q_scale2", "qsa_w_index_k_scale2",
)
SHARED_SCALE = tuple(
    f"moe_shared_{name}_proj_{suffix}"
    for name in ("gate", "up", "down")
    for suffix in ("scale", "scale2")
)

HC_NAMES = (
    "hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject",
    "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject",
) + HC_SCALE
QSA_NAMES = (
    "qsa_w_q", "qsa_w_k", "qsa_w_v", "qsa_w_o", "qsa_q_norm", "qsa_k_norm",
    "qsa_w_index_qk", "qsa_index_q_norm", "qsa_index_k_norm",
    "qsa_cache", "qsa_raw", "qsa_pooled",
) + QSA_SCALE
MOE_NAMES = (
    "moe_route", "moe_route_scale", "moe_route_scale2",
    "moe_shared_gate", "moe_shared_gate_proj", "moe_shared_up_proj",
    "moe_shared_down_proj", "moe_expert_gate_up",
    "moe_expert_gate_up_scale", "moe_expert_gate_up_scale2",
    "moe_expert_down", "moe_expert_down_scale",
    "moe_expert_down_scale2",
) + SHARED_SCALE
BLOCK_EXTRA = (
    "eh_proj", "eh_proj_scale", "eh_proj_scale2", "enorm", "hnorm",
)
BLOCK_WEIGHTS = HC_NAMES + QSA_NAMES + MOE_NAMES + BLOCK_EXTRA

HEAD_WEIGHTS = (
    "final_hc_norm", "final_hc_down", "final_hc_up",
    "final_hc_down_scale", "final_hc_down_scale2",
    "final_hc_up_scale", "final_hc_up_scale2",
    "lm_head", "lm_head_scale", "lm_head_scale2",
)

QSA_STATE_SHAPES = {
    "qsa_cache": (1, 32, 2, 256, 2, 256),
    "qsa_raw": (1, 1, 32 * 256 + 4, 128),
    "qsa_pooled": (1, 1, 32 * 64, 128),
}

QSA_CTX_NAMES = (
    "positions", "prefix", "kv_length", "query_count", "cache_location",
    "pages", "q_cos", "q_sin", "index_cos", "index_sin", "cos_block_base",
)


def _stage(value):
    if getattr(value, "memory_type", None) == ax.MemoryType.DDR:
        return ax.dsl.load(value)
    return value


def _at(weights, index, names):
    return {
        name: (None if weights.get(name) is None else _view({}, weights[name], index))
        for name in names
    }


def _hc_tuple(w):
    return (
        w["hc_norm"], w["hc_down"], w["hc_up"], w["hc_inject"],
        w.get("hc_down_scale"), w.get("hc_down_scale2"),
        w.get("hc_up_scale"), w.get("hc_up_scale2"),
    )


def _qsa_list(w):
    return {
        "w_q": w["w_q"], "w_k": w["w_k"], "w_v": w["w_v"], "w_o": w["w_o"],
        "q_norm": w["q_norm"], "k_norm": w["k_norm"],
        "w_index_qk": w["w_index_qk"], "index_q_norm": w["index_q_norm"],
        "index_k_norm": w["index_k_norm"], "cache": w["cache"],
        "raw": w["raw"], "pooled": w["pooled"],
        "w_q_scale": w.get("w_q_scale"), "w_q_scale2": w.get("w_q_scale2"),
        "w_k_scale": w.get("w_k_scale"), "w_k_scale2": w.get("w_k_scale2"),
        "w_v_scale": w.get("w_v_scale"), "w_v_scale2": w.get("w_v_scale2"),
        "w_o_scale": w.get("w_o_scale"), "w_o_scale2": w.get("w_o_scale2"),
        "w_index_qk_scale": w.get("w_index_qk_scale"),
        "w_index_q_scale2": w.get("w_index_q_scale2"),
        "w_index_k_scale2": w.get("w_index_k_scale2"),
    }


def _decode_qsa_tiling():
    return {"attention_tile": 64, "attention_query_batch": 1}


def _qsa_block(mixed, branch, qw, banks, ctx):
    rows = mixed.shape[0]
    q_all = ax.dsl.create_tensor(
        (rows, 24, 256), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q38fn_mtp_q_all",
    )
    selected = ax.dsl.create_tensor(
        (rows, 2051), ax.int32, ax.MemoryType.SHARED_OCM,
        name="q38fn_mtp_selected",
    )
    attention = ax.dsl.create_tensor(
        (rows, 24, 256), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q38fn_mtp_attention",
    )
    qsa_layer_value(
        mixed, ctx["positions"], ctx["pages"], ctx["kv_length"],
        ctx["query_count"], ctx["cache_location"], ctx["prefix"],
        ctx["q_cos"], ctx["q_sin"], ctx["index_cos"], ctx["index_sin"],
        qw["cache"], qw["raw"], qw["pooled"],
        q_all, selected, attention, branch.reshape(1, rows, HIDDEN),
        w_q=qw["w_q"], w_k=qw["w_k"], w_v=qw["w_v"], w_o=qw["w_o"],
        q_norm=qw["q_norm"], k_norm=qw["k_norm"],
        w_index_qk=qw["w_index_qk"], index_q_norm=qw["index_q_norm"],
        index_k_norm=qw["index_k_norm"], banks=banks,
        valid_tokens=None,
        cos_block_base=ctx["cos_block_base"],
        indexer_clamp_idle_pool=True,
        dynamic_attention_slots=True,
        **_decode_qsa_tiling(),
        **{key: qw[key] for key in (
            "w_q_scale", "w_q_scale2", "w_k_scale", "w_k_scale2",
            "w_v_scale", "w_v_scale2", "w_o_scale", "w_o_scale2",
            "w_index_qk_scale", "w_index_q_scale2", "w_index_k_scale2",
        ) if qw.get(key) is not None},
    )
    axd.pub(branch)
    axd.sub(branch)


def mtp_block_value(
    h_in,
    e_in,
    layer_index,
    qsa_index,
    positions,
    prefix,
    kv_length,
    query_count,
    cache_location,
    pages,
    q_cos,
    q_sin,
    index_cos,
    index_sin,
    cos_block_base,
    h_nextn,
    res_mid,
    mixed_attn,
    injection_attn,
    mixed_ffn,
    injection_ffn,
    moe_out,
    **weights,
):
    """One MTP draft step: (h_{q-1}, embedding(q)) -> h_nextn and QSA state."""
    assert h_in.shape == (1, BRANCHES, HIDDEN), h_in.shape
    assert e_in.shape == (1, 1, HIDDEN), e_in.shape
    assert h_nextn.shape == (1, BRANCHES, HIDDEN), h_nextn.shape
    rows = 1
    layer_index = _stage(layer_index)
    qsa_index = _stage(qsa_index)
    banks = {}

    hw = _at(weights, layer_index, (
        "hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject",
        "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject",
    ) + HC_SCALE)
    hc_attn = _hc_tuple({
        "hc_norm": hw["hc_attn_norm"], "hc_down": hw["hc_attn_down"],
        "hc_up": hw["hc_attn_up"], "hc_inject": hw["hc_attn_inject"],
        "hc_down_scale": hw["hc_attn_down_scale"],
        "hc_down_scale2": hw["hc_attn_down_scale2"],
        "hc_up_scale": hw["hc_attn_up_scale"],
        "hc_up_scale2": hw["hc_attn_up_scale2"],
    })
    hc_ffn = _hc_tuple({
        "hc_norm": hw["hc_ffn_norm"], "hc_down": hw["hc_ffn_down"],
        "hc_up": hw["hc_ffn_up"], "hc_inject": hw["hc_ffn_inject"],
        "hc_down_scale": hw["hc_ffn_down_scale"],
        "hc_down_scale2": hw["hc_ffn_down_scale2"],
        "hc_up_scale": hw["hc_ffn_up_scale"],
        "hc_up_scale2": hw["hc_ffn_up_scale2"],
    })
    moe_w = _at(weights, layer_index, MOE_NAMES)
    moe_w = {
        "shared_gate": moe_w["moe_shared_gate"],
        "shared_gate_proj": moe_w["moe_shared_gate_proj"],
        "shared_up_proj": moe_w["moe_shared_up_proj"],
        "shared_down_proj": moe_w["moe_shared_down_proj"],
        "shared_gate_proj_scale": moe_w["moe_shared_gate_proj_scale"],
        "shared_gate_proj_scale2": moe_w["moe_shared_gate_proj_scale2"],
        "shared_up_proj_scale": moe_w["moe_shared_up_proj_scale"],
        "shared_up_proj_scale2": moe_w["moe_shared_up_proj_scale2"],
        "shared_down_proj_scale": moe_w["moe_shared_down_proj_scale"],
        "shared_down_proj_scale2": moe_w["moe_shared_down_proj_scale2"],
        "route": moe_w["moe_route"], "route_scale": moe_w["moe_route_scale"],
        "route_scale2": moe_w["moe_route_scale2"],
        "gate": moe_w["moe_expert_gate_up"],
        "gate_scale": moe_w["moe_expert_gate_up_scale"],
        "gate_scale2": moe_w["moe_expert_gate_up_scale2"],
        "down": moe_w["moe_expert_down"],
        "down_scale": moe_w["moe_expert_down_scale"],
        "down_scale2": moe_w["moe_expert_down_scale2"],
    }
    qw = _at(weights, qsa_index, QSA_NAMES)
    qw = {
        "w_q": qw["qsa_w_q"], "w_k": qw["qsa_w_k"], "w_v": qw["qsa_w_v"],
        "w_o": qw["qsa_w_o"], "q_norm": qw["qsa_q_norm"],
        "k_norm": qw["qsa_k_norm"], "w_index_qk": qw["qsa_w_index_qk"],
        "index_q_norm": qw["qsa_index_q_norm"],
        "index_k_norm": qw["qsa_index_k_norm"], "cache": qw["qsa_cache"],
        "raw": qw["qsa_raw"], "pooled": qw["qsa_pooled"],
        "w_q_scale": qw["qsa_w_q_scale"], "w_q_scale2": qw["qsa_w_q_scale2"],
        "w_k_scale": qw["qsa_w_k_scale"], "w_k_scale2": qw["qsa_w_k_scale2"],
        "w_v_scale": qw["qsa_w_v_scale"], "w_v_scale2": qw["qsa_w_v_scale2"],
        "w_o_scale": qw["qsa_w_o_scale"], "w_o_scale2": qw["qsa_w_o_scale2"],
        "w_index_qk_scale": qw["qsa_w_index_qk_scale"],
        "w_index_q_scale2": qw["qsa_w_index_q_scale2"],
        "w_index_k_scale2": qw["qsa_w_index_k_scale2"],
    }

    # enorm(e) broadcast over the four HC streams, hnorm(h) per stream.
    e = _stage(e_in).reshape(1, 1, HIDDEN)
    en_gain = _stage(weights["enorm"]).reshape(1, 1, HIDDEN)
    en = rmsnorm(
        e, ax.dsl.add(en_gain, ax.dsl.full((1,), ax.fp32, 1.0), output_dtype=ax.fp32),
        eps=1e-6, output_dtype=ax.bf16,
    )
    en = ax.dsl.expand(en, shape=(1, BRANCHES, HIDDEN))
    h = _stage(h_in).reshape(1, BRANCHES, HIDDEN)
    hn_gain = _stage(weights["hnorm"]).reshape(1, BRANCHES, HIDDEN)
    hn = rmsnorm(
        h, ax.dsl.add(hn_gain, ax.dsl.full((1,), ax.fp32, 1.0), output_dtype=ax.fp32),
        eps=1e-6, output_dtype=ax.bf16,
    )
    flat = ax.dsl.concat(en, hn, dim=-1).reshape(BRANCHES, 2 * HIDDEN)
    eh_proj = _view(banks, weights["eh_proj"], 0)
    eh_proj_scale = _view(banks, weights["eh_proj_scale"], 0)
    eh_proj_scale2 = _view(banks, weights["eh_proj_scale2"], 0)
    projected = bank_linear(
        flat, eh_proj, "q38fn_mtp_eh_proj", banks=banks,
        oc_tile=256, weight_scale=eh_proj_scale,
        weight_scale2=eh_proj_scale2, output_dtype=ax.bf16,
    )
    residual = projected.reshape(1, BRANCHES, HIDDEN)

    # HC attention read -> QSA -> HC write (res_mid), then FFN/MoE.
    mixed, injection = _hc_read_core0(
        residual, hc_attn, banks, rows, "mtp_attn",
        io_mixed=mixed_attn, io_inj=injection_attn,
    )
    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q38fn_mtp_branch",
    )
    ctx = {
        "positions": positions, "pages": pages, "kv_length": kv_length,
        "query_count": query_count, "cache_location": cache_location,
        "prefix": prefix, "q_cos": q_cos, "q_sin": q_sin,
        "index_cos": index_cos, "index_sin": index_sin,
        "cos_block_base": cos_block_base,
    }
    _qsa_block(mixed, branch, qw, banks, ctx)
    _hc_write_tiled(
        residual, branch, injection, hc_attn, banks, rows, "mtp_attn",
        out=res_mid,
    )
    mixed, injection = _hc_read_core0(
        res_mid, hc_ffn, banks, rows, "mtp_ffn",
        io_mixed=mixed_ffn, io_inj=injection_ffn,
    )
    _moe_layer(mixed, moe_out, moe_w, banks, rows)
    _hc_write_tiled(
        res_mid, moe_out, injection, hc_ffn, banks, rows, "mtp_ffn",
        out=h_nextn,
    )
    return h_nextn


def _hc_read_core0(residual, weights, banks, rows, tag, io_mixed=None, io_inj=None):
    """Single-reader HC read used by the MTP draft and head."""
    core = ax.program_id(0)
    mixed = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q38fn_mtp_hc_mixed_{tag}",
    )
    injection = None
    if weights[3] is not None:
        injection = ax.dsl.create_tensor(
            (rows, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f"q38fn_mtp_hc_inject_{tag}",
        )
    if core == 0:
        from sgl_kernel_axera.models.qwen38_fn.ops import hc_read
        local_mixed, local_injection = hc_read(
            residual[0:rows], weights[0], weights[1], weights[2], weights[3],
            banks=banks,
            w_down_scale=weights[4] if len(weights) > 4 else None,
            w_down_scale2=weights[5] if len(weights) > 5 else None,
            w_up_scale=weights[6] if len(weights) > 6 else None,
            w_up_scale2=weights[7] if len(weights) > 7 else None,
        )
        ax.dsl.move(local_mixed, r=mixed)
        if injection is not None:
            ax.dsl.move(local_injection, r=injection)
    axd.pub(mixed)
    axd.sub(mixed)
    if injection is not None:
        axd.pub(injection)
        axd.sub(injection)
    if io_mixed is not None:
        ax.dsl.store(mixed, r=io_mixed)
    if io_inj is not None and injection is not None:
        ax.dsl.store(injection, r=io_inj)
    return mixed, injection


def mtp_head_value(h_in, mixed, logits, **weights):
    """Nextn HC head mixer followed by the shared lm_head."""
    assert h_in.shape == (1, BRANCHES, HIDDEN), h_in.shape
    assert logits.shape == (1, weights["lm_head"].shape[0]), logits.shape
    banks = {}
    final = (
        weights["final_hc_norm"], weights["final_hc_down"],
        weights["final_hc_up"], None,
        weights["final_hc_down_scale"], weights["final_hc_down_scale2"],
        weights["final_hc_up_scale"], weights["final_hc_up_scale2"],
    )
    _hc_read_core0(h_in, final, banks, 1, "mtp_final", io_mixed=mixed)
    lm_head_value(
        mixed, weights["lm_head"], logits,
        weight_scale=weights["lm_head_scale"],
        weight_scale2=weights["lm_head_scale2"],
    )
    return logits


mtp_block_kernel = create_kernel(mtp_block_value, set(BLOCK_WEIGHTS), run_mode=RUN_MODE)
mtp_head_kernel = create_kernel(mtp_head_value, set(HEAD_WEIGHTS), run_mode=RUN_MODE)


# --------------------------------------------------------------------------
# Runtime weight loader
# --------------------------------------------------------------------------

_MTP_PREFIX = "blk.48."


def _nvfp4_pack(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """[N,K] BF16/FP32 -> packed nibbles, E4M3 block scales, FP32 scale2."""
    from sgl_kernel_axera.quantization import quantize_nvfp4

    src = x.float().contiguous()
    quant, scale, global_scale = quantize_nvfp4(src)
    # ``quantize_nvfp4`` already returns the two-nibbles-per-byte tensor in
    # the exact layout consumed by the AX matmul, plus E4M3 scales.
    return quant.contiguous(), scale.contiguous(), global_scale.contiguous()


def _dense_any(tensors, name: str, meta: bool):
    """Load one 2-D dense tensor as NVFP4, quantising BF16 sources on the fly."""
    from sgl_kernel_axera.models.qwen38_fn.weights import (
        _dense_weight, _meta_shape, _bf16, _f32, _tensor,
    )

    t = _tensor(tensors, name)
    if meta:
        w, s, s2 = _dense_weight(tensors, name, meta=True)
        if s is not None:
            return w, s, s2
        out, k = _meta_shape(tensors, name)
        return (
            torch.empty((out, k // 2), dtype=torch.float4_e2m1fn_x2),
            torch.empty((out, k // 16), dtype=torch.float8_e4m3fn),
            torch.empty((1,), dtype=torch.float32),
        )
    w, s, s2 = _dense_weight(tensors, name, meta=False)
    if s is not None:
        return w, s, s2
    return _nvfp4_pack(_bf16(tensors, name))


def load_mtp_weights(path: str, *, meta: bool = False, with_experts: bool = True):
    """Load blk.48 + nextn head + shared lm_head into MTP kernel banks.

    Layer-stacked banks keep a leading axis of one so the same ``_view`` helper
    used by the target decode path selects row zero.  The head banks are 2-D,
    matching ``dec_head``.  ``token_embd`` is returned as a raw GGUF tensor and
    is gathered by the host / test harness.
    """
    from sgl_kernel_axera.models.qwen38_fn.weights import (
        _reader, _tensor, _bf16, _bf16_from_f32, _f32, _zero_centered,
        _dense_weight, _meta_shape, _expert_nvfp4,
    )

    _, tensors = _reader(path)
    out: dict[str, torch.Tensor | None] = {}

    def stack1(value):
        return value.unsqueeze(0).contiguous()

    # HC banks (always NVFP4 for the draft).
    for prefix in ("hc_attn", "hc_ffn"):
        out[f"{prefix}_norm"] = stack1(_zero_centered(tensors, _MTP_PREFIX + f"{prefix}_norm.weight"))
        out[f"{prefix}_inject"] = stack1(_bf16(tensors, _MTP_PREFIX + f"{prefix}_inject.weight"))
        for direction in ("down", "up"):
            w, s, s2 = _dense_any(
                tensors, _MTP_PREFIX + f"{prefix}_{direction}.weight", meta
            )
            out[f"{prefix}_{direction}"] = stack1(w)
            out[f"{prefix}_{direction}_scale"] = stack1(s)
            out[f"{prefix}_{direction}_scale2"] = stack1(s2)

    # QSA block (always NVFP4).
    for bank, source in (
        ("qsa_w_q", "attn_q"), ("qsa_w_k", "attn_k"),
        ("qsa_w_v", "attn_v"), ("qsa_w_o", "attn_output"),
    ):
        w, s, s2 = _dense_any(
            tensors, _MTP_PREFIX + f"{source}.weight", meta
        )
        out[bank] = stack1(w)
        out[bank + "_scale"] = stack1(s)
        out[bank + "_scale2"] = stack1(s2)
    out["qsa_q_norm"] = stack1(_zero_centered(tensors, _MTP_PREFIX + "attn_q_norm.weight"))
    out["qsa_k_norm"] = stack1(_zero_centered(tensors, _MTP_PREFIX + "attn_k_norm.weight"))
    iq_w, iq_s, iq_s2 = _dense_any(
        tensors, _MTP_PREFIX + "indexer.q_proj.weight", meta
    )
    ik_w, ik_s, ik_s2 = _dense_any(
        tensors, _MTP_PREFIX + "indexer.k_proj.weight", meta
    )
    out["qsa_w_index_qk"] = stack1(torch.cat((iq_w, ik_w), dim=0))
    out["qsa_w_index_qk_scale"] = stack1(torch.cat((iq_s, ik_s), dim=0))
    out["qsa_w_index_q_scale2"] = stack1(iq_s2)
    out["qsa_w_index_k_scale2"] = stack1(ik_s2)
    out["qsa_index_q_norm"] = stack1(_zero_centered(tensors, _MTP_PREFIX + "indexer.q_norm.weight"))
    out["qsa_index_k_norm"] = stack1(_zero_centered(tensors, _MTP_PREFIX + "indexer.k_norm.weight"))

    # MoE router / shared / routed experts.
    out["moe_route"] = stack1(_bf16_from_f32(tensors, _MTP_PREFIX + "ffn_gate_inp.weight"))
    out["moe_route_scale"] = torch.ones((1, 512), dtype=torch.float32)
    out["moe_route_scale2"] = torch.ones((1, 1), dtype=torch.float32)
    out["moe_shared_gate"] = stack1(
        _bf16_from_f32(tensors, _MTP_PREFIX + "ffn_gate_inp_shexp.weight").T.contiguous()
    )
    for bank, source in (
        ("moe_shared_gate_proj", "ffn_gate_shexp"),
        ("moe_shared_up_proj", "ffn_up_shexp"),
        ("moe_shared_down_proj", "ffn_down_shexp"),
    ):
        w, s, s2 = _dense_any(tensors, _MTP_PREFIX + f"{source}.weight", meta)
        out[bank] = stack1(w)
        out[bank + "_scale"] = stack1(s)
        out[bank + "_scale2"] = stack1(s2)

    if with_experts:
        for kind, k, name in (
            ("gate_up_exps", 2560, "moe_expert_gate_up"),
            ("down_exps", 640, "moe_expert_down"),
        ):
            shape = _meta_shape(tensors, _MTP_PREFIX + f"ffn_{kind}.weight")
            experts, channels, logical_k = shape
            if meta:
                out[name] = torch.empty(
                    (1, experts, channels, logical_k // 2),
                    dtype=torch.float4_e2m1fn_x2,
                )
                out[name + "_scale"] = torch.empty(
                    (1, experts, channels, logical_k // 16),
                    dtype=torch.float8_e4m3fn,
                )
            else:
                data = np.asarray(
                    _tensor(tensors, _MTP_PREFIX + f"ffn_{kind}.weight").data
                )
                packed, scales = _expert_nvfp4(data, k)
                out[name] = packed.unsqueeze(0).contiguous()
                out[name + "_scale"] = scales.unsqueeze(0).contiguous()
        if meta:
            out["moe_expert_gate_up_scale2"] = torch.empty((1, 512, 2), dtype=torch.float32)
            out["moe_expert_down_scale2"] = torch.empty((1, 512), dtype=torch.float32)
        else:
            gate = _f32(tensors, _MTP_PREFIX + "ffn_gate_up_exps.scale")
            down = _f32(tensors, _MTP_PREFIX + "ffn_down_exps.scale")
            out["moe_expert_gate_up_scale2"] = torch.stack(
                (gate, gate), dim=-1
            ).unsqueeze(0).contiguous()
            out["moe_expert_down_scale2"] = down.unsqueeze(0).contiguous()

    # Draft head: nextn mixer + shared lm_head.
    out["final_hc_norm"] = _zero_centered(tensors, _MTP_PREFIX + "nextn.hc_head_norm.weight")
    for bank, source in (
        ("final_hc_down", _MTP_PREFIX + "nextn.hc_head_down.weight"),
        ("final_hc_up", _MTP_PREFIX + "nextn.hc_head_up.weight"),
        ("lm_head", "output.weight"),
    ):
        w, s, s2 = _dense_any(tensors, source, meta)
        out[bank] = w
        out[bank + "_scale"] = s
        out[bank + "_scale2"] = s2

    # nextn projections.
    for bank, source in (
        ("eh_proj", _MTP_PREFIX + "nextn.eh_proj.weight"),
    ):
        w, s, s2 = _dense_any(tensors, source, meta)
        out[bank] = stack1(w) if bank.startswith("eh") else w
        out[bank + "_scale"] = stack1(s) if bank.startswith("eh") else s
        out[bank + "_scale2"] = stack1(s2) if bank.startswith("eh") else s2
    out["enorm"] = stack1(_zero_centered(tensors, _MTP_PREFIX + "nextn.enorm.weight"))
    out["hnorm"] = stack1(_zero_centered(tensors, _MTP_PREFIX + "nextn.hnorm.weight"))

    # MTP QSA state (leading axis one).
    for name, shape in QSA_STATE_SHAPES.items():
        dtype = torch.bfloat16
        out[name] = (
            torch.zeros(shape, dtype=dtype) if not meta
            else torch.empty(shape, dtype=dtype)
        )
    out["_token_embd"] = _tensor(tensors, "token_embd.weight")
    out["_has_all_blocks"] = False
    return out


def gather_token_embedding(tensor, token_ids, hidden: int = HIDDEN) -> torch.Tensor:
    """Q8_0 row gather matching the host's ``q8_row`` conversion."""
    if hasattr(tensor, "data"):
        raw = np.asarray(tensor.data).view(np.uint8)
    else:
        raw = np.asarray(tensor).view(np.uint8)
    rows = raw.reshape(raw.shape[0], -1) if raw.ndim > 1 else raw.reshape(-1, 34 * (hidden // 32))
    out = torch.empty((len(token_ids), hidden), dtype=torch.bfloat16)
    for i, token in enumerate(token_ids):
        block = rows[int(token)]
        words = np.frombuffer(block[: hidden // 32 * 34].tobytes(), dtype=np.uint8)
        scale = words[0::34].copy().view("<f2").astype(np.float32)
        quants = words.reshape(-1, 34)[:, 2:].view(np.int8).astype(np.float32)
        values = quants * scale[:, None]
        out[i] = torch.from_numpy(values.reshape(hidden)).to(torch.bfloat16)
    return out


__all__ = [
    "BLOCK_WEIGHTS", "HEAD_WEIGHTS", "QSA_STATE_SHAPES",
    "mtp_block_value", "mtp_head_value", "mtp_block_kernel", "mtp_head_kernel",
    "load_mtp_weights", "gather_token_embedding",
]
