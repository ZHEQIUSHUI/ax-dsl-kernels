"""Fused Qwen3.8-Flash-Next text model for one 4-core AX8860 graph.

A graph launch walks 12 runtime blocks.  Block 0 is peeled because layer 1
carries the PLE injection; blocks 1..11 run through one dynamic ``range``.  Each
block is three GDN layers plus one QSA layer, and every layer is

    PLE? -> HC read(attn) -> GDN/QSA -> HC write
         -> HC read(ffn)  -> MoE      -> HC write

All routed-expert and dense weights arrive as runtime banks whose leading axis
is the physical layer index, so the loop body is recorded once.
"""

import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd
import os as _os
Q38_FRESH_PREFILL = _os.environ.get("Q38_FRESH_PREFILL", "1") == "1"

from ax_kernels.utils import linear
from sgl_kernel_axera.attention.gdn import gdn_kernel
from sgl_kernel_axera.moe.m_qwen3 import moe_experts, verify_moe
from sgl_kernel_axera.models.bank_access import load_tile
from sgl_kernel_axera.models.qwen38_fn.indexer import ROTARY_DIM
from sgl_kernel_axera.models.qwen38_fn import dense_nvfp4
from sgl_kernel_axera.models.qwen38_fn.ops import hc_read, hc_write
from sgl_kernel_axera.models.qwen38_fn.ple import CONV_STATE, ple_value
from sgl_kernel_axera.models.qwen38_fn.qsa_layer import qsa_layer_value
from sgl_kernel_axera.models.qwen38_fn.qwen4_config import ACTIVE

QSA_PREFILL_TILE = 64
PLE_PREFILL_TILE = 64

HIDDEN = ACTIVE.hidden_size
BRANCHES = 4
HC_TILE = 8
# Prefill row-tile for the hyper-connection read/write.  Larger than the decode
# tile so the HC projections are reloaded 4x instead of 32x per layer/core.
# All cores still compute every row, so there is no cross-core DDR dependency.
HC_PREFILL_TILE = int(_os.environ.get("Q38_HC_PREFILL_TILE", "64"))
MOE_TOP_K = ACTIVE.num_experts_per_tok
NUM_EXPERTS = ACTIVE.num_experts
SELECTED_SLOTS = ACTIVE.selected_slots
QSA_HEADS = ACTIVE.num_attention_heads
QSA_DIM = ACTIVE.head_dim


def _affine(index, factor, offset):
    """Return ``factor * index + offset`` for a static or runtime coordinate."""
    if isinstance(index, int):
        return factor * index + offset
    value = ax.dsl.mul(
        index, ax.dsl.full((1,), ax.int32, factor), output_dtype=ax.int32
    )
    if offset:
        value = ax.dsl.add(
            value, ax.dsl.full((1,), ax.int32, offset), output_dtype=ax.int32
        )
    return value


def _view(banks, bank, index):
    """Register a runtime bank-layer coordinate and return the 0-th template.

    ``index`` is local to this bank, not the physical transformer layer: the
    GDN bank has 36 rows and the QSA bank 12, while HC/MoE have 48.
    """
    if isinstance(index, int):
        index = ax.dsl.full((1,), ax.int32, index)
    rows = bank.shape_size // bank.shape[0] // bank.shape[-1]
    banks[bank.name] = (bank, (index, rows, 0))
    return bank[0:1].reshape(*bank.shape[1:])


def _view_layer(banks, bank, block, phase, layers_per_block):
    """Select ``block * layers_per_block + phase`` with one shared block scalar.

    All phase weights use the same runtime index tensor.  The phase lives in
    the static row start, so a scheduler that reuses the small INT32 index
    buffer between phases cannot make two layer families disagree.
    """
    if isinstance(block, int):
        block = ax.dsl.full((1,), ax.int32, block)
    rows = bank.shape_size // bank.shape[0] // bank.shape[-1]
    banks[bank.name] = (bank, (block, layers_per_block * rows, phase * rows))
    return bank[0:1].reshape(*bank.shape[1:])


def _hc_read_tiled(residual, weights, banks, rows, tag, io_mixed=None, io_inj=None,
                   hc_tile=HC_TILE):
    core_id = ax.program_id(0)
    # Downstream GDN/QSA/MoE kernels take the activation through their
    # published DDR-input path.  Keeping the HC read result in shared OCM
    # makes those consumers read a producer tile whose full-tensor lifetime is
    # not ordered on AX8860, so the 2560-wide vector is materialized in DDR.
    # It is 5 KiB per decode token and 1.3 MiB per 256-row prefill page.
    # io_mixed/io_inj: IO-buffer views for graphs that run this inside a runtime Range, where a
    # kernel-internal DDR tensor written and read back in the loop body comes out wrong.
    mixed_ddr = io_mixed if io_mixed is not None else ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.DDR,
        name=f"q38fn_hc_mixed_{tag}",
    )
    injection_ddr = None
    if weights[3] is not None:
        injection_ddr = io_inj if io_inj is not None else ax.dsl.create_tensor(
            (rows, BRANCHES), ax.bf16, ax.MemoryType.DDR,
            name=f"q38fn_hc_inject_{tag}",
        )
    def _publish(mixed_ddr, injection_ddr):
        if rows > 1 and _os.environ.get("Q38_HC_READ_BARRIER", "0") == "1":
            axd.pub(mixed_ddr)
            axd.sub(mixed_ddr)
            if injection_ddr is not None:
                axd.pub(injection_ddr)
                axd.sub(injection_ddr)
        return mixed_ddr, injection_ddr

    if rows <= hc_tile:
        local_mixed, local_injection = hc_read(
            residual[0:rows], weights[0], weights[1], weights[2], weights[3],
            banks=banks,
            w_down_scale=weights[4] if len(weights) > 4 else None,
            w_down_scale2=weights[5] if len(weights) > 5 else None,
            w_up_scale=weights[6] if len(weights) > 6 else None,
            w_up_scale2=weights[7] if len(weights) > 7 else None,
        )
        ax.dsl.store(local_mixed, r=mixed_ddr)
        if local_injection is not None:
            ax.dsl.store(local_injection, r=injection_ddr)
        return _publish(mixed_ddr, injection_ddr)
    for start in range(0, rows, hc_tile):
        stop = min(start + hc_tile, rows)
        tile_mixed, tile_injection = hc_read(
            residual[start:stop], weights[0], weights[1], weights[2], weights[3],
            banks=banks,
            w_down_scale=weights[4] if len(weights) > 4 else None,
            w_down_scale2=weights[5] if len(weights) > 5 else None,
            w_up_scale=weights[6] if len(weights) > 6 else None,
            w_up_scale2=weights[7] if len(weights) > 7 else None,
        )
        ax.dsl.store(tile_mixed, r=mixed_ddr[start:stop])
        if tile_injection is not None:
            if injection_ddr.dtype != tile_injection.dtype:
                tile_injection = ax.dsl.cast(tile_injection, dtype=injection_ddr.dtype)
            ax.dsl.store(tile_injection, r=injection_ddr[start:stop])
    return _publish(mixed_ddr, injection_ddr)


def _hc_write_tiled(residual, branch, injection, weights, banks, rows, tag,
                    shared=True, out=None, hc_tile=HC_TILE):
    if out is not None:
        # Caller-provided DDR (IO view) destination, see _run_block(io=...).
        for start in range(0, rows, hc_tile):
            stop = min(start + hc_tile, rows)
            hc_write(residual[start:stop], branch[start:stop], injection[start:stop], out[start:stop])
        return out
    if rows <= hc_tile:
        out = ax.dsl.create_tensor(
            (rows, BRANCHES, HIDDEN), ax.bf16,
            ax.MemoryType.SHARED_OCM if shared else ax.MemoryType.DDR,
            name=f"q38fn_hc_out_{tag}",
        )
        hc_write(residual[0:rows], branch[0:rows], injection[0:rows], out)
        if out.memory_type != ax.MemoryType.DDR:
            axd.pub(out)
            axd.sub(out)
        return out
    out = ax.dsl.create_tensor(
        (rows, BRANCHES, HIDDEN), ax.bf16,
        ax.MemoryType.SHARED_OCM if shared else ax.MemoryType.DDR,
        name=f"q38fn_hc_out_{tag}",
    )
    for start in range(0, rows, hc_tile):
        stop = min(start + hc_tile, rows)
        hc_write(
            residual[start:stop], branch[start:stop], injection[start:stop],
            out[start:stop],
        )
    if out.memory_type != ax.MemoryType.DDR:
        axd.pub(out)
        axd.sub(out)
    return out


def _gdn_layer(mixed, branch, weights, banks, rows, valid_tokens,
               prior_state_scale=None, fresh_prefill=None, name_suffix="",
               chunk_size=32, state_rows_out=None, q_conv_rows_out=None,
               k_conv_rows_out=None, v_conv_rows_out=None,
               direct_state_bank=None, direct_state_layer_idx=None,
               direct_row_state_banks=None):
    if fresh_prefill is None:
        fresh_prefill = rows > 1 and Q38_FRESH_PREFILL
    gdn_kernel(
        mixed.reshape(1, rows, HIDDEN),
        None,
        None,
        weights["w_q"], weights["w_k"], weights["w_v"], weights["w_z"],
        weights["w_a"], weights["w_b"], None,
        weights["q_conv"], weights["k_conv"], weights["v_conv"],
        weights["a_log"], weights["dt_bias"], weights["o_norm"], weights["w_o"],
        weights["state"], weights["q_state"], weights["k_state"], weights["v_state"],
        None,
        weights["state"], weights["q_state"], weights["k_state"], weights["v_state"],
        branch.reshape(1, rows, HIDDEN),
        w_q_scale=weights.get("w_q_scale"),
        w_q_scale2=weights.get("w_q_scale2"),
        w_k_scale=weights.get("w_k_scale"),
        w_k_scale2=weights.get("w_k_scale2"),
        w_v_scale=weights.get("w_v_scale"),
        w_v_scale2=weights.get("w_v_scale2"),
        w_z_scale=weights.get("w_z_scale"),
        w_z_scale2=weights.get("w_z_scale2"),
        w_a_scale=weights.get("w_a_scale"),
        w_a_scale2=weights.get("w_a_scale2"),
        w_b_scale=weights.get("w_b_scale"),
        w_b_scale2=weights.get("w_b_scale2"),
        w_o_scale=weights.get("w_o_scale"),
        w_o_scale2=weights.get("w_o_scale2"),
        chunk_size=chunk_size,
        output_gate="sigmoid",
        add_o_residual=False,
        banks=banks,
        valid_tokens=valid_tokens,
        # The first chunk's zero recurrent state used to be skipped because a
        # zero-valued BF16 staging tensor is not reliably materialized in the
        # fused graph.  gdn.py now initializes the OCM staging tile explicitly,
        # so the state product can always be computed; this also makes a
        # prefill continuation page (nonzero state at prefix > 0) correct.
        # Board finding (2026-12-01): in the full fused prefill graph the first
        # chunk's state product still reads a bad BF16 staging tile for the last
        # 4-head group on core 0 (state -> +inf).  The host only launches the
        # prefill kernel at prefix == 0, so take the fresh path: the first
        # chunk skips the state product and the old state is not read.
        fresh_prefill=fresh_prefill,
        prior_state_scale=(None if fresh_prefill else prior_state_scale),
        name_suffix=name_suffix,
        state_rows_out=state_rows_out,
        q_conv_rows_out=q_conv_rows_out,
        k_conv_rows_out=k_conv_rows_out,
        v_conv_rows_out=v_conv_rows_out,
        direct_state_bank=direct_state_bank,
        direct_state_layer_idx=direct_state_layer_idx,
        direct_row_state_banks=direct_row_state_banks,
    )
    if branch.memory_type == ax.MemoryType.DDR:
        axd.pub(branch)
        axd.sub(branch)


def _qsa_layer(mixed, branch, weights, banks, rows, ctx):
    q_all = ax.dsl.create_tensor((rows, QSA_HEADS, QSA_DIM), ax.bf16, ax.MemoryType.SHARED_OCM)
    selected = ax.dsl.create_tensor((rows, SELECTED_SLOTS), ax.int32, ax.MemoryType.SHARED_OCM)
    attention = ax.dsl.create_tensor((rows, QSA_HEADS, QSA_DIM), ax.bf16, ax.MemoryType.SHARED_OCM)
    # Multi-row verify bounds the sparse-attention loop per row; the static
    # path scans all 2048 slots and overruns the 7 MiB shared OCM arena.
    verify = 1 < rows < 256
    qsa_layer_value(
        mixed, ctx["positions"], ctx["pages"], ctx["kv_length"], ctx["query_count"],
        ctx["cache_location"], ctx["prefix"], ctx["q_cos"], ctx["q_sin"],
        ctx["index_cos"], ctx["index_sin"],
        weights["cache"], weights["raw"], weights["pooled"],
        q_all, selected, attention, branch.reshape(1, rows, HIDDEN),
        w_q=weights["w_q"], w_k=weights["w_k"], w_v=weights["w_v"], w_o=weights["w_o"],
        q_norm=weights["q_norm"], k_norm=weights["k_norm"],
        w_index_qk=weights["w_index_qk"], index_q_norm=weights["index_q_norm"],
        index_k_norm=weights["index_k_norm"],
        w_q_scale=weights.get("w_q_scale"), w_q_scale2=weights.get("w_q_scale2"),
        w_k_scale=weights.get("w_k_scale"), w_k_scale2=weights.get("w_k_scale2"),
        w_v_scale=weights.get("w_v_scale"), w_v_scale2=weights.get("w_v_scale2"),
        w_o_scale=weights.get("w_o_scale"), w_o_scale2=weights.get("w_o_scale2"),
        w_index_qk_scale=weights.get("w_index_qk_scale"),
        w_index_q_scale2=weights.get("w_index_q_scale2"),
        w_index_k_scale2=weights.get("w_index_k_scale2"),
        banks=banks, valid_tokens=ctx["valid_tokens"],
        indexer_clamp_idle_pool=verify,
        dynamic_attention_slots=verify,
    )
    if branch.memory_type == ax.MemoryType.DDR:
        axd.pub(branch)
        axd.sub(branch)


def _qsa_layer_tiled(mixed, branch, weights, banks, rows, ctx):
    """Prefill QSA in row tiles so q_all/selected/attention fit shared OCM."""
    def stage(value):
        return (
            ax.dsl.load(value)
            if value.memory_type == ax.MemoryType.DDR
            else value
        )

    for start in range(0, rows, QSA_PREFILL_TILE):
        stop = min(start + QSA_PREFILL_TILE, rows)
        tile = stop - start
        location = ax.dsl.add(
            stage(ctx["cache_location"]),
            ax.dsl.from_numpy(np.array([0, start], dtype=np.int32)),
            output_dtype=ax.int32,
        )
        prefix = ax.dsl.add(
            stage(ctx["prefix"]), ax.dsl.full((1,), ax.int32, start),
            output_dtype=ax.int32,
        )
        block_base = ax.dsl.add(
            stage(ctx["cos_block_base"]), ax.dsl.full((1,), ax.int32, start // 4),
            output_dtype=ax.int32,
        )
        tile_ctx = dict(ctx)
        tile_ctx.update({
            "positions": ctx["positions"][start:stop],
            "cache_location": location,
            "prefix": prefix,
            "q_cos": ctx["q_cos"][start:stop],
            "q_sin": ctx["q_sin"][start:stop],
            "index_cos": ctx["index_cos"][start // 4 :],
            "index_sin": ctx["index_sin"][start // 4 :],
            "cos_block_base": block_base,
            "query_count": ax.dsl.full((1,), ax.int32, tile),
        })
        _qsa_layer(
            mixed[start:stop], branch[start:stop], weights, banks, tile, tile_ctx
        )


def _moe_layer(mixed, branch, weights, banks, rows, chunk_size=None, valid_tokens=None):
    moe_kwargs = {} if chunk_size is None else {"chunk_size": chunk_size}
    args = (
        mixed, weights["shared_gate"],
        weights["shared_gate_proj"],
        weights.get("shared_gate_proj_scale"),
        weights.get("shared_gate_proj_scale2"),
        weights["shared_up_proj"],
        weights.get("shared_up_proj_scale"),
        weights.get("shared_up_proj_scale2"),
        weights["shared_down_proj"],
        weights.get("shared_down_proj_scale"),
        weights.get("shared_down_proj_scale2"),
        weights["route"], weights["route_scale"], weights["route_scale2"],
        weights["gate"], weights["gate_scale"], weights["gate_scale2"],
        weights["gate"], weights["gate_scale"], weights["gate_scale2"],
        weights["down"], weights["down_scale"], weights["down_scale2"],
    )
    if 1 < rows < 256:
        # K+1 verify rows: visit the union of selected experts once.  This is
        # the only multi-row shape that must not take the 256-row prefill tile.
        verify_moe(
            *args,
            top_k=MOE_TOP_K, num_experts=NUM_EXPERTS, norm_topk_prob=True,
            output_ax=branch, rows=rows, add_residual=False,
            input_norm_w=None, banks=banks, valid_tokens=valid_tokens,
        )
    else:
        moe_experts(
            *args,
            top_k=MOE_TOP_K, num_experts=NUM_EXPERTS, norm_topk_prob=True,
            output_ax=branch, add_residual=False, input_norm_w=None, banks=banks,
            **moe_kwargs,
        )


def _layer_weights(weights, banks, block, phase):
    def v(name):
        return _view_layer(banks, weights[name], block, phase, 4)
    hc_attn = tuple(v(name) for name in (
        "hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject",
        *dense_nvfp4.names("hc", dense_nvfp4.HC_SCALE_NAMES)[:4],
    ))
    hc_ffn = tuple(v(name) for name in (
        "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject",
        *dense_nvfp4.names("hc", dense_nvfp4.HC_SCALE_NAMES)[4:],
    ))
    moe = {
        "shared_gate": v("moe_shared_gate"),
        "shared_gate_proj": v("moe_shared_gate_proj"),
        "shared_up_proj": v("moe_shared_up_proj"),
        "shared_down_proj": v("moe_shared_down_proj"),
        "route": v("moe_route"),
        "route_scale": v("moe_route_scale"),
        "route_scale2": v("moe_route_scale2"),
        "gate": v("moe_expert_gate_up"),
        "gate_scale": v("moe_expert_gate_up_scale"),
        "gate_scale2": v("moe_expert_gate_up_scale2"),
        "down": v("moe_expert_down"),
        "down_scale": v("moe_expert_down_scale"),
        "down_scale2": v("moe_expert_down_scale2"),
    }
    if dense_nvfp4.enabled("shared"):
        moe.update({
            "shared_gate_proj_scale": v("moe_shared_gate_proj_scale"),
            "shared_gate_proj_scale2": v("moe_shared_gate_proj_scale2"),
            "shared_up_proj_scale": v("moe_shared_up_proj_scale"),
            "shared_up_proj_scale2": v("moe_shared_up_proj_scale2"),
            "shared_down_proj_scale": v("moe_shared_down_proj_scale"),
            "shared_down_proj_scale2": v("moe_shared_down_proj_scale2"),
        })
    return hc_attn, hc_ffn, moe


def _gdn_weights(weights, banks, block, phase):
    def v(name):
        return _view_layer(banks, weights[name], block, phase, 3)
    result = {
        "w_q": v("gdn_w_q"),
        "w_k": v("gdn_w_k"),
        "w_v": v("gdn_w_v"),
        "w_z": v("gdn_w_z"),
        "w_a": v("gdn_w_a"),
        "w_b": v("gdn_w_b"),
        "w_o": v("gdn_w_o"),
        "q_conv": v("gdn_w_q_conv"),
        "k_conv": v("gdn_w_k_conv"),
        "v_conv": v("gdn_w_v_conv"),
        "a_log": v("gdn_a_log"),
        "dt_bias": v("gdn_dt_bias"),
        "o_norm": v("gdn_o_norm"),
        "state": v("gdn_state"),
        "q_state": v("gdn_conv")[:, :, 0:ACTIVE.gdn_q_width],
        "k_state": v("gdn_conv")[:, :, ACTIVE.gdn_q_width:2 * ACTIVE.gdn_q_width],
        "v_state": v("gdn_conv")[:, :, 2 * ACTIVE.gdn_q_width:ACTIVE.gdn_width],
    }
    if dense_nvfp4.enabled("gdn"):
        result.update({
            name: v(name) for name in dense_nvfp4.GDN_SCALE_NAMES
        })
    return result


def _qsa_weights(weights, banks, block):
    def v(name):
        return _view_layer(banks, weights[name], block, 0, 1)
    result = {
        "w_q": v("qsa_w_q"),
        "w_k": v("qsa_w_k"),
        "w_v": v("qsa_w_v"),
        "w_o": v("qsa_w_o"),
        "q_norm": v("qsa_q_norm"),
        "k_norm": v("qsa_k_norm"),
        "w_index_qk": v("qsa_w_index_qk"),
        "index_q_norm": v("qsa_index_q_norm"),
        "index_k_norm": v("qsa_index_k_norm"),
        "cache": v("qsa_cache"),
        "raw": v("qsa_raw"),
        "pooled": v("qsa_pooled"),
    }
    if dense_nvfp4.enabled("qsa"):
        result.update({
            "w_q_scale": v("qsa_w_q_scale"),
            "w_q_scale2": v("qsa_w_q_scale2"),
            "w_k_scale": v("qsa_w_k_scale"),
            "w_k_scale2": v("qsa_w_k_scale2"),
            "w_v_scale": v("qsa_w_v_scale"),
            "w_v_scale2": v("qsa_w_v_scale2"),
            "w_o_scale": v("qsa_w_o_scale"),
            "w_o_scale2": v("qsa_w_o_scale2"),
            "w_index_qk_scale": v("qsa_w_index_qk_scale"),
            "w_index_q_scale2": v("qsa_w_index_q_scale2"),
            "w_index_k_scale2": v("qsa_w_index_k_scale2"),
        })
    return result


def _run_block(hidden, weights, banks, rows, phase_offset, valid_tokens,
               ctx=None, tag="x", ple_embd=None, trace=None, trace_base=0,
               branch_trace=None, mixed_trace=None, stop_phases=4,
               gdn_state_trace=None, phase_start=0, io=None, out_last=None, probe=None,
               gdn_chunk_size=None):
    """io (prefill block loop): {"res": 8 FP32 [rows,BRANCHES,HIDDEN], "inj": 8 FP32 [rows,BRANCHES],
    "mixed": 3 BF16 [rows,HIDDEN]} IO-buffer views.  HC write k of the block goes to res[(k+1) % 8],
    so a block reads res[0] and leaves its result in res[0] again.  out_last: destination of the
    block's last HC write only (hands the static first block's result to the loop)."""
    core, cores = ax.program_id(0), ax.num_programs(0)
    if io is not None or out_last is not None:
        assert phase_start == 0 and stop_phases == 4
    def _io(kind, k):
        if io is None:
            return out_last if (kind == "res" and k == 8) else None
        return io[kind][k % len(io[kind])]
    def _materialize_mixed(mixed, tag):
        if _os.environ.get("Q38_HC_MIXED_OCM", "0") != "1" or not (1 < rows < 256):
            return mixed
        staged = ax.dsl.create_tensor(
            (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f"q38fn_hc_mixed_ocm_{tag}",
        )
        ax.dsl.load(mixed, r=staged)
        axd.pub(staged)
        axd.sub(staged)
        return staged
    for phase in range(phase_start, stop_phases):
        layer = _affine(phase_offset, 4, phase)
        if ple_embd is not None and layer == ACTIVE.ple_layer_id:
            hidden = _ple(hidden, ple_embd, weights, rows, core, cores)
        hc_attn, hc_ffn, moe_w = _layer_weights(weights, banks, phase_offset, phase)
        mixed, injection = _hc_read_tiled(hidden, hc_attn, banks, rows, f"{tag}_{phase}",
                                          _io("mixed", 2 * phase), _io("inj", 2 * phase))
        mixed = _materialize_mixed(mixed, f"a_{tag}_{phase}")
        if mixed_trace is not None:
            slot = trace_base + phase
            staged = ax.dsl.load(mixed) if mixed.memory_type == ax.MemoryType.DDR else mixed
            ax.dsl.store(staged, r=mixed_trace[slot : slot + 1])
        branch = ax.dsl.create_tensor(
            (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f"q38fn_branch_{tag}_{phase}",
        )
        if phase == 3:
            qsa_w = _qsa_weights(weights, banks, phase_offset)
            if rows > QSA_PREFILL_TILE:
                _qsa_layer_tiled(mixed, branch, qsa_w, banks, rows, ctx)
            else:
                _qsa_layer(mixed, branch, qsa_w, banks, rows, ctx)
        else:
            gdn_w = _gdn_weights(weights, banks, phase_offset, phase)
            if gdn_state_trace is not None and phase == 1:
                ax.dsl.store(load_tile(gdn_w["state"], banks=banks),
                             r=gdn_state_trace)
            _gdn_layer(
                mixed, branch, gdn_w, banks, rows, valid_tokens,
                prior_state_scale=(
                    ctx.get("state_active") if ctx is not None else None
                ),
                chunk_size=(32 if gdn_chunk_size is None else gdn_chunk_size),
            )
        if probe is not None:
            probe(4 * phase + 0, branch)
        if branch_trace is not None:
            slot = trace_base + phase
            src = ax.dsl.load(branch.reshape(HIDDEN)) if branch.memory_type == ax.MemoryType.DDR else branch.reshape(HIDDEN)
            ax.dsl.store(
                src,
                r=branch_trace[slot : slot + 1].reshape(HIDDEN),
            )
        hidden = _hc_write_tiled(
            hidden, branch, injection, hc_attn, banks, rows,
            f"a_{tag}_{phase}", shared=hidden.memory_type != ax.MemoryType.DDR,
            out=_io("res", 2 * phase + 1),
        )
        if probe is not None:
            probe(4 * phase + 1, hidden)

        mixed, injection = _hc_read_tiled(hidden, hc_ffn, banks, rows, f"f_{tag}_{phase}",
                                          _io("mixed", 2 * phase + 1), _io("inj", 2 * phase + 1))
        mixed = _materialize_mixed(mixed, f"b_{tag}_{phase}")
        # The prefill MoE path writes its normalized input through
        # ``store_tile``, which requires a DDR destination.  Decode keeps the
        # branch in shared OCM.
        if ctx is not None and ctx.get("moe_out") is not None and hidden.memory_type == ax.MemoryType.DDR:
            # The prefill MoE writes a wrong result into a kernel-internal DDR output (CRUN too; an IO
            # buffer is correct), so it writes into an IO view the host hands in (see prefill.py).
            branch = ctx["moe_out"]
        else:
            branch = ax.dsl.create_tensor(
                (rows, HIDDEN), ax.bf16,
                ax.MemoryType.DDR if (hidden.memory_type == ax.MemoryType.DDR
                                      or 1 < rows < 256)
                else ax.MemoryType.SHARED_OCM,
                name=f"q38fn_moe_{tag}_{phase}",
            )
        _moe_layer(mixed, branch, moe_w, banks, rows)
        if probe is not None:
            probe(4 * phase + 2, branch)
        hidden = _hc_write_tiled(
            hidden, branch, injection, hc_ffn, banks, rows,
            f"b_{tag}_{phase}", shared=hidden.memory_type != ax.MemoryType.DDR,
            out=_io("res", 2 * phase + 2),
        )
        if probe is not None:
            probe(4 * phase + 3, hidden)
        if trace is not None:
            slot = trace_base + phase
            ax.dsl.store(
                hidden.reshape(BRANCHES, HIDDEN),
                r=trace[slot : slot + 1].reshape(BRANCHES, HIDDEN),
            )
    return hidden


def _ple(hidden, ple_embd, weights, rows, core, cores, out=None,
         row_shard_ddr=False):
    """PLE layer 1, row-sharded across the four cores exactly like ple_kernel."""
    width = (rows + cores - 1) // cores
    start = core * width
    stop = min(start + width, rows)
    ddr = hidden.memory_type == ax.MemoryType.DDR
    if ddr:
        if row_shard_ddr:
            # Layered prefill: give every core a disjoint row shard.  The
            # per-shard history is recomputed from the input, exactly like the
            # standalone ple_kernel, so no cross-core ordering is required.
            width = (rows + cores - 1) // cores
            start = core * width
            stop = min(start + width, rows)
            history = min(CONV_STATE, start)
            pre = start - history
            state_out = weights["ple_state"] if stop == rows else None
            result = ple_value(
                hidden[pre:stop].reshape(1, stop - pre, BRANCHES, HIDDEN),
                ple_embd[:, pre:stop],
                weights["ple_key"], weights["ple_value"],
                weights["ple_norm_key"], weights["ple_norm_query"], weights["ple_norm_conv"],
                weights["ple_conv"], weights["ple_state"], state_out, history=history,
                w_key_scale=weights.get("ple_key_scale"),
                w_key_scale2=weights.get("ple_key_scale2"),
                w_value_scale=weights.get("ple_value_scale"),
                w_value_scale2=weights.get("ple_value_scale2"),
                output_dtype=hidden.dtype,
            )
            dst = hidden if out is None else out
            ax.dsl.store(
                result.reshape(stop - start, BRANCHES, HIDDEN),
                r=dst[start:stop],
            )
            return dst
        # A 256-row PLE needs a [1, 256, 4, 2560] FP32 normalization buffer,
        # which exceeds the 6.9 MiB OCM job budget.  Tile rows and let every
        # core repeat the same DDR writes, so no cross-core barrier is needed.
        # The causal conv of tile t reads CONV_STATE rows of tile t-1 as history, so writing the
        # result back in place feeds already-transformed rows into the next tile's history; with
        # ``out`` the result goes to a separate buffer and the history stays the layer input.
        dst = hidden if out is None else out
        if out is None and rows > PLE_PREFILL_TILE:
            dst = ax.dsl.create_tensor(hidden.shape, hidden.dtype, ax.MemoryType.DDR, name="q38fn_ple_out")
        for tile_start in range(0, rows, PLE_PREFILL_TILE):
            tile_stop = min(tile_start + PLE_PREFILL_TILE, rows)
            history = min(CONV_STATE, tile_start)
            pre = tile_start - history
            state_out = weights["ple_state"] if tile_stop == rows else None
            result = ple_value(
                hidden[pre:tile_stop].reshape(1, tile_stop - pre, BRANCHES, HIDDEN),
                ple_embd[:, pre:tile_stop],
                weights["ple_key"], weights["ple_value"],
                weights["ple_norm_key"], weights["ple_norm_query"], weights["ple_norm_conv"],
                weights["ple_conv"], weights["ple_state"], state_out, history=history,
                w_key_scale=weights.get("ple_key_scale"),
                w_key_scale2=weights.get("ple_key_scale2"),
                w_value_scale=weights.get("ple_value_scale"),
                w_value_scale2=weights.get("ple_value_scale2"),
                output_dtype=dst.dtype,
            )
            ax.dsl.store(
                result.reshape(tile_stop - tile_start, BRANCHES, HIDDEN),
                r=dst[tile_start:tile_stop],
            )
        return dst
    if start < stop:
        history = min(9, start)
        pre = start - history
        state_out = weights["ple_state"] if stop == rows else None
        result = ple_value(
            hidden[pre:stop].reshape(1, stop - pre, BRANCHES, HIDDEN),
            ple_embd[:, pre:stop],
            weights["ple_key"], weights["ple_value"],
            weights["ple_norm_key"], weights["ple_norm_query"], weights["ple_norm_conv"],
            weights["ple_conv"], weights["ple_state"], state_out, history=history,
            w_key_scale=weights.get("ple_key_scale"),
            w_key_scale2=weights.get("ple_key_scale2"),
            w_value_scale=weights.get("ple_value_scale"),
            w_value_scale2=weights.get("ple_value_scale2"),
            output_dtype=hidden.dtype,
        )
        target = hidden[start:stop]
        if target.memory_type == ax.MemoryType.DDR:
            ax.dsl.store(result.reshape(stop - start, BRANCHES, HIDDEN), r=target)
        else:
            ax.dsl.move(result.reshape(stop - start, BRANCHES, HIDDEN), r=target)
    if not ddr:
        axd.pub(hidden)
        axd.sub(hidden)
    return hidden


def _reduce_argmax_lists(vals_list, idxs_list):
    if len(vals_list) == 1:
        return vals_list[0], idxs_list[0]
    cat_v = ax.dsl.concat(*vals_list, dim=1)
    cat_i = ax.dsl.concat(*idxs_list, dim=1)
    win = ax.dsl.argmax(cat_v, dim=1, keepdim=1)
    return ax.dsl.gather(cat_v, win, dim=1), ax.dsl.gather(cat_i, win, dim=1)


def lm_head_value(hidden, weight, output, tile_n=None,
                  weight_scale=None, weight_scale2=None,
                  name_prefix="q38fn_lm_head",
                  top_ids=None, top_vals=None, write_logits=True,
                  max_vocab=None):
    """Row-parallel BF16 LM head with optional fused in-OCM greedy argmax."""
    if tile_n is None:
        tile_n = int(_os.environ.get("Q38_HEAD_TILE_N", "256"))
    rows = hidden.shape[0]
    if hidden.memory_type == ax.MemoryType.DDR:
        hidden = ax.dsl.load(hidden)
    cores, core = ax.num_programs(0), ax.program_id(0)
    vocabulary = weight.shape[0]
    if max_vocab is not None and 0 < max_vocab < vocabulary:
        vocabulary = max_vocab
    tiles = (vocabulary + tile_n - 1) // tile_n
    do_argmax = top_ids is not None and top_vals is not None
    grp_vals, grp_idxs = [], []
    cur_vals, cur_idxs = [], []
    for tile in range(core, tiles, cores):
        start = tile * tile_n
        stop = min(start + tile_n, vocabulary)
        if weight_scale is None:
            staged = ax.dsl.load(weight[start:stop, :])
            logits = ax.dsl.matmul(
                hidden, staged, transposed=True, output_dtype=ax.fp32
            )
        else:
            logits = linear(
                hidden,
                weight[start:stop, :],
                weight_scale[start:stop, :],
                f"{name_prefix}_{start}",
                weight_scale2=weight_scale2,
                output_dtype=ax.fp32,
            )
        if write_logits and output is not None:
            ax.dsl.store(logits, r=output[:, start:stop])
        if do_argmax:
            t_idx = ax.dsl.argmax(logits, dim=1, keepdim=1)
            t_val = ax.dsl.gather(logits, t_idx, dim=1)
            if start != 0:
                t_idx = ax.dsl.add(
                    t_idx,
                    ax.dsl.full((1,), ax.int32, fill_value=start),
                    output_dtype=ax.int32,
                )
            cur_vals.append(t_val)
            cur_idxs.append(t_idx)
            if len(cur_vals) >= 16:
                gv, gi = _reduce_argmax_lists(cur_vals, cur_idxs)
                grp_vals.append(gv)
                grp_idxs.append(gi)
                cur_vals, cur_idxs = [], []
    if do_argmax:
        if cur_vals:
            gv, gi = _reduce_argmax_lists(cur_vals, cur_idxs)
            grp_vals.append(gv)
            grp_idxs.append(gi)
        best_v, best_i = _reduce_argmax_lists(grp_vals, grp_idxs)
        # Contiguous per-core rows (padded to 64 cols = 256B line) in SHARED_OCM avoid any strided write hazards.
        pad_cols = 64
        shared_vals = ax.dsl.create_tensor(
            (cores, pad_cols), ax.fp32, ax.MemoryType.SHARED_OCM,
            name=f"{name_prefix}_argmax_vals",
        )
        shared_idxs = ax.dsl.create_tensor(
            (cores, pad_cols), ax.int32, ax.MemoryType.SHARED_OCM,
            name=f"{name_prefix}_argmax_idxs",
        )
        ax.dsl.move(best_v.reshape(1, rows), r=shared_vals[core : core + 1, :rows])
        ax.dsl.move(best_i.reshape(1, rows), r=shared_idxs[core : core + 1, :rows])
        axd.pub(shared_vals)
        axd.pub(shared_idxs)
        axd.sub(shared_vals)
        axd.sub(shared_idxs)
        if core == 0:
            cand_v = ax.dsl.transpose(shared_vals[:, :rows], perm=(1, 0))
            cand_i = ax.dsl.transpose(shared_idxs[:, :rows], perm=(1, 0))
            win = ax.dsl.argmax(cand_v, dim=1, keepdim=1)
            out_i = ax.dsl.gather(cand_i, win, dim=1).reshape(rows)
            out_v = ax.dsl.gather(cand_v, win, dim=1).reshape(rows)
            ax.dsl.store(out_i, r=top_ids)
            ax.dsl.store(out_v, r=top_vals)
    return output
