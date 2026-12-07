"""R12 decode bandwidth probes and block-looped layer graph.

The projection probes isolate the board-only gap between simulator cycles and
wall time for the M=1 GDN projections.  They keep the exact FP8 arithmetic but
compare split runtime banks, one core-major packed bank, read-only traffic and
the NVFP4 variant.

The layer probe follows the Qwen3.6-35B decode organization: four layer phases
per dynamic block, one runtime loop for all ten blocks, private/shared hidden
handoffs, and no host round trip between layers.  Its random-weight package
repeats one four-layer block so the transport stays below the package budget;
this is a structure/timing probe, not a checkpoint conversion format.
"""

import os

import numpy as np

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from ax_kernels.utils import linear

from sgl_kernel_axera.attention.gdn import (
    GDN_MXFP4_DECODE_IC_TILE_WIDTH,
    GDN_MXFP8_DECODE_IC_TILE_WIDTH,
    GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH,
    GDN_NVFP4_PROJECTION_TILE_WIDTH,
    load_pre_attention_residual,
    prepare_projection_input,
    project_normed_input,
    project_normed_pair,
    slice_fc_scale,
)
from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.kernel import create_kernel
from sgl_kernel_axera.models.bank_access import gather_rows
from sgl_kernel_axera.models.qwen38_fn.layered_decode import (
    _PLE,
    _hc_read_colshard,
    dec_ple_value,
)
from sgl_kernel_axera.models.qwen38_fn.layered_decode_r11 import (
    _HC_MOE_NAMES,
    _moe_routed_probe,
    _publish,
)
from sgl_kernel_axera.models.qwen38_fn.layered_decode_r9 import (
    _GDN_NAMES,
    _HC_NAMES,
    _MOE_NAMES,
    _QSA_NAMES,
)
from sgl_kernel_axera.models.qwen38_fn.layered_gdn import (
    _gdn_weights_at,
    _hc_weights_at,
    _weights_at,
)
from sgl_kernel_axera.models.qwen38_fn.layered_decode import _qsa_weights_at
from sgl_kernel_axera.models.qwen38_fn import dense_nvfp4
from sgl_kernel_axera.models.qwen38_fn.model import (
    BRANCHES,
    HIDDEN,
    _affine,
    _gdn_layer,
    _hc_read_tiled,
    _hc_write_tiled,
    _moe_layer,
    _ple,
    _run_block,
    _view,
)
from sgl_kernel_axera.models.qwen38_fn.qwen4_config import ACTIVE
from sgl_kernel_axera.moe.m_qwen3 import verify_moe


def _projection_geometry(cores):
    key_width = ACTIVE.gdn_q_width // cores
    value_width = ACTIVE.gdn_v_width // cores
    head_width = ACTIVE.linear_num_value_heads // cores
    total = 2 * key_width + 2 * value_width + 2 * head_width
    return key_width, value_width, head_width, total


def _packed_shards(packed, packed_scale, core):
    cores = ax.num_programs(0)
    key_width, value_width, head_width, total = _projection_geometry(cores)
    row = core * total
    q0 = row
    k0 = q0 + key_width
    v0 = k0 + key_width
    z0 = v0 + value_width
    a0 = z0 + value_width
    b0 = a0 + head_width

    def w(start, width):
        return packed[start:start + width, :]

    def s(start, width):
        return None if packed_scale is None else packed_scale[start:start + width, :]

    return (
        w(q0, key_width), s(q0, key_width),
        w(k0, key_width), s(k0, key_width),
        w(v0, value_width), s(v0, value_width),
        w(z0, value_width), s(z0, value_width),
        w(a0, head_width), s(a0, head_width),
        w(b0, head_width), s(b0, head_width),
        head_width,
    )


def _project_packed(mixed, out, packed, packed_scale):
    core = ax.program_id(0)
    cores = ax.num_programs(0)
    (w_q, s_q, w_k, s_k, w_v, s_v, w_z, s_z, w_a, s_a, w_b, s_b,
     head_width) = _packed_shards(packed, packed_scale, core)
    key_width = w_q.shape[0]
    value_width = w_v.shape[0]
    pre_attn = load_pre_attention_residual(
        mixed, None, core, cores, "r12_packed_pre_attn",
    )
    x_scaled, x_rstd = prepare_projection_input(pre_attn, None, 1e-6)
    q_projected, k_projected = project_normed_pair(
        x_scaled, x_rstd, w_q, s_q, None, w_k, s_k, None,
        ic_tile_width=GDN_MXFP4_DECODE_IC_TILE_WIDTH,
        mxfp4_oc_tile_width=GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH,
        mxfp8_ic_tile_width=GDN_MXFP8_DECODE_IC_TILE_WIDTH,
        nvfp4_ic_tile_width=1536,
        nvfp4_oc_tile_width=GDN_NVFP4_PROJECTION_TILE_WIDTH,
    )
    v_projected, z = project_normed_pair(
        x_scaled, x_rstd, w_v, s_v, None, w_z, s_z, None,
        ic_tile_width=GDN_MXFP4_DECODE_IC_TILE_WIDTH,
        mxfp4_oc_tile_width=GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH,
        mxfp8_ic_tile_width=GDN_MXFP8_DECODE_IC_TILE_WIDTH,
        nvfp4_ic_tile_width=1536,
        nvfp4_oc_tile_width=GDN_NVFP4_PROJECTION_TILE_WIDTH,
    )
    a = project_normed_input(
        x_scaled, x_rstd, w_a, s_a, None,
        GDN_NVFP4_PROJECTION_TILE_WIDTH,
    )
    b = project_normed_input(
        x_scaled, x_rstd, w_b, s_b, None,
        GDN_NVFP4_PROJECTION_TILE_WIDTH,
    )
    packed_out = ax.dsl.concat(
        q_projected.reshape(1, key_width),
        k_projected.reshape(1, key_width), dim=-1,
    )
    packed_out = ax.dsl.concat(
        packed_out, v_projected.reshape(1, value_width), dim=-1,
    )
    packed_out = ax.dsl.concat(
        packed_out, z.reshape(1, value_width), dim=-1,
    )
    packed_out = ax.dsl.concat(
        packed_out, a.reshape(1, head_width), dim=-1,
    )
    packed_out = ax.dsl.concat(
        packed_out, b.reshape(1, head_width), dim=-1,
    )
    local = _projection_geometry(cores)[3]
    ax.dsl.store(packed_out, r=out[:, core * local:(core + 1) * local])
    return out


def r12_gdn_proj_packed_value(mixed, out, **weights):
    _project_packed(
        mixed, out, weights["gdn_w_packed"], weights.get("gdn_w_packed_scale"),
    )
    return out


def r12_read_packed_value(sink, **weights):
    """Read one core's packed projection bank and discard all but one value."""
    core = ax.program_id(0)
    cores = ax.num_programs(0)
    total = _projection_geometry(cores)[3]
    row = core * total
    packed = weights["gdn_w_packed"]
    tile_rows, tile_cols = 256, 512
    sink_width = sink.shape[-1]
    for index, start in enumerate(range(0, total, tile_rows)):
        stop = min(start + tile_rows, total)
        for col_start in range(0, packed.shape[-1], tile_cols):
            col_stop = min(col_start + tile_cols, packed.shape[-1])
            tile = ax.dsl.load(
                packed[row + start:row + stop, col_start:col_stop],
            )
            slot = index % sink_width
            ax.dsl.store(
                ax.dsl.cast(tile[0:1, 0:1], dtype=sink.dtype),
                r=sink[:, slot:slot + 1],
            )
    return sink


def r12_read_split_value(sink, **weights):
    """Same read-only traffic through the six separate runtime banks."""
    core = ax.program_id(0)
    cores = ax.num_programs(0)
    key_width, value_width, head_width, _ = _projection_geometry(cores)
    row_k = core * key_width
    row_v = core * value_width
    row_h = core * head_width
    banks = (
        ("gdn_w_q", row_k, key_width),
        ("gdn_w_k", row_k, key_width),
        ("gdn_w_v", row_v, value_width),
        ("gdn_w_z", row_v, value_width),
        ("gdn_w_a", row_h, head_width),
        ("gdn_w_b", row_h, head_width),
    )
    tile_rows, tile_cols = 256, 512
    slot = 0
    for name, row, width in banks:
        bank = weights[name]
        for start in range(0, width, tile_rows):
            stop = min(start + tile_rows, width)
            for col_start in range(0, bank.shape[-1], tile_cols):
                col_stop = min(col_start + tile_cols, bank.shape[-1])
                tile = ax.dsl.load(
                    bank[0:1, row + start:row + stop, col_start:col_stop],
                ).reshape(stop - start, col_stop - col_start)
                col = slot % sink.shape[-1]
                ax.dsl.store(
                    ax.dsl.cast(tile[0:1, 0:1], dtype=sink.dtype),
                    r=sink[:, col:col + 1],
                )
                slot += 1
    return sink


def _ocm_residual(tag, rows=1):
    return ax.dsl.create_tensor(
        (rows, BRANCHES, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r12_res_{tag}",
    )


def _select_state_into(banks, bank, index, out):
    """Copy ``bank[index]`` (runtime scalar) into the DDR scratch ``out``.

    The un-looped 5-D bank cannot be reached by the generic ``_view`` gather
    inside a runtime Range body on AX8860, and a pure ``index_select`` leaves
    the result in OCM.  Flatten the trailing axes into one row and gather into
    a host-provided DDR IO slot: the recurrent kernel then reads/writes a plain
    DDR tensor, and ``_scatter_state_back`` writes the updated row into the
    exact physical layer slot the next prefill page reads.
    """
    banks.pop(bank.name, None)
    per_layer = bank.shape_size // bank.shape[0]
    flat = bank.reshape(bank.shape[0], per_layer)
    ax.dsl.index_select(flat, index, dim=0, r=out.reshape(1, per_layer))
    return out


def _scatter_state_back(banks, bank, index, src):
    """Write the updated ``src`` row into ``bank[index]`` (runtime scalar)."""
    per_layer = bank.shape_size // bank.shape[0]
    flat = bank.reshape(bank.shape[0], per_layer)
    # The scatter engine only raises its selection indices/updates from OCM;
    # DDR operands hit ``npu_dmaocm_cfg_t has no field sel_ddr``.
    if isinstance(index, int):
        idx = ax.dsl.full((1,), ax.int32, index)
    else:
        idx = ax.dsl.load(index) if index.memory_type == ax.MemoryType.DDR else index
    upd = ax.dsl.load(src) if src.memory_type == ax.MemoryType.DDR else src
    ax.dsl.select_scatter(upd.reshape(1, per_layer), idx, dim=0, r=flat)


def _scatter_state_shard(bank, index, src, core, cores):
    """Write one core's contiguous quarter of a staged state row into ``bank``.

    ``src`` is the DDR staging row filled by GDN (``gdn_state_sel``).  The bank
    is viewed as ``[layers * cores, per_layer / cores]`` so each core writes a
    single named-bank row with ``select_scatter``, the same engine the release
    uses for its core-0 writeback.  Shards are disjoint and the trailing
    concrete ``pub/sub(state_bank)`` publishes the completed row.
    """
    per_layer = bank.shape_size // bank.shape[0]
    assert per_layer % cores == 0, (per_layer, cores)
    shard = per_layer // cores
    flat = bank.reshape(bank.shape[0] * cores, shard)
    if isinstance(index, int):
        idx = ax.dsl.full((1,), ax.int32, index * cores + core)
    else:
        idx = _affine(index, cores, core)
    upd = ax.dsl.load(src.reshape(cores, shard)[core:core + 1])
    ax.dsl.select_scatter(upd, idx, dim=0, r=flat)


def _gdn_weights_at_flat(weights, banks, gdn_index, three_d=False,
                         row_plane=False):
    """Runtime-select GDN state rows after collapsing only the leading layer axis.

    The generic ``_view`` path cannot describe a 5-D state bank because its
    row arithmetic includes the trailing spatial axes.  A ``[layers, rows,
    last]`` view is the same physical layout and makes the runtime
    bank-coordinate gather well formed, so GDN reads and writes the production
    row directly (no DDR scratch and no core-0 scatter).  ``three_d`` keeps the
    final axis at 128/8192 instead of flattening the row completely; the
    resulting bank view exposes the same shape as the un-looped per-layer path
    and lets bank_access issue ordinary row tiles.
    """
    raw = _weights_at(
        weights,
        banks,
        gdn_index,
        (
            "gdn_w_q", "gdn_w_k", "gdn_w_v", "gdn_w_z", "gdn_w_a",
            "gdn_w_b", "gdn_w_o", "gdn_w_q_conv", "gdn_w_k_conv",
            "gdn_w_v_conv", "gdn_a_log", "gdn_dt_bias", "gdn_o_norm",
            *dense_nvfp4.names("gdn", dense_nvfp4.GDN_SCALE_NAMES),
        ),
    )
    state_bank = weights["gdn_state"]
    conv_bank = weights["gdn_conv"]
    if row_plane:
        # Keep one complete head plane per bank row: [layers, heads, plane].
        # The runtime gather then selects 30 layer rows for a slice of 8
        # contiguous head rows instead of splitting a too-wide row into the
        # two-column groups the AX8860 gather builder cannot reshape.
        state_heads = (state_bank.shape_size // state_bank.shape[0]
                       // (state_bank.shape[-2] * state_bank.shape[-1]))
        conv_rows = (conv_bank.shape_size // conv_bank.shape[0]
                     // conv_bank.shape[-1])
        state_flat = state_bank.reshape(
            state_bank.shape[0], state_heads,
            state_bank.shape[-2] * state_bank.shape[-1])
        conv_flat = conv_bank.reshape(
            conv_bank.shape[0], conv_rows, conv_bank.shape[-1])
        raw["gdn_state"] = _view(
            banks, state_flat, gdn_index).reshape(*state_bank.shape[1:])
        raw["gdn_conv"] = _view(
            banks, conv_flat, gdn_index).reshape(*conv_bank.shape[1:])
    elif three_d:
        state_rows = (state_bank.shape_size // state_bank.shape[0]
                      // state_bank.shape[-1])
        conv_rows = (conv_bank.shape_size // conv_bank.shape[0]
                     // conv_bank.shape[-1])
        state_flat = state_bank.reshape(
            state_bank.shape[0], state_rows, state_bank.shape[-1])
        conv_flat = conv_bank.reshape(
            conv_bank.shape[0], conv_rows, conv_bank.shape[-1])
    else:
        state_flat = state_bank.reshape(
            state_bank.shape[0],
            state_bank.shape_size // state_bank.shape[0])
        conv_flat = conv_bank.reshape(
            conv_bank.shape[0],
            conv_bank.shape_size // conv_bank.shape[0])
    if not row_plane:
        raw["gdn_state"] = _view(
            banks, state_flat, gdn_index).reshape(*state_bank.shape[1:])
        raw["gdn_conv"] = _view(
            banks, conv_flat, gdn_index).reshape(*conv_bank.shape[1:])
    result = {
        "w_q": raw["gdn_w_q"],
        "w_k": raw["gdn_w_k"],
        "w_v": raw["gdn_w_v"],
        "w_z": raw["gdn_w_z"],
        "w_a": raw["gdn_w_a"],
        "w_b": raw["gdn_w_b"],
        "w_o": raw["gdn_w_o"],
        "q_conv": raw["gdn_w_q_conv"],
        "k_conv": raw["gdn_w_k_conv"],
        "v_conv": raw["gdn_w_v_conv"],
        "a_log": raw["gdn_a_log"],
        "dt_bias": raw["gdn_dt_bias"],
        "o_norm": raw["gdn_o_norm"],
        "state": raw["gdn_state"],
        "q_state": raw["gdn_conv"][:, :, 0:ACTIVE.gdn_q_width],
        "k_state": raw["gdn_conv"][:, :, ACTIVE.gdn_q_width:2 * ACTIVE.gdn_q_width],
        "v_state": raw["gdn_conv"][:, :, 2 * ACTIVE.gdn_q_width:ACTIVE.gdn_width],
    }
    if dense_nvfp4.enabled("gdn"):
        for name in dense_nvfp4.names("gdn", dense_nvfp4.GDN_SCALE_NAMES):
            result[name.removeprefix("gdn_")] = raw[name]
    return result


def _gdn_weights_at_r12(weights, banks, gdn_index, state_sel=None, conv_sel=None,
                        state_bank=None, conv_bank=None):
    """``layered_gdn._gdn_weights_at`` with runtime recurrent-state selection.

    The shared helper only special-cases a static layer index for
    ``gdn_state``/``gdn_conv``.  A looped block passes a runtime scalar, so the
    state banks must be flattened and gathered explicitly; all other GDN banks
    keep the existing ``_view`` runtime-layer path.
    """
    if isinstance(gdn_index, int):
        return _gdn_weights_at(weights, banks, gdn_index)
    raw = _weights_at(
        weights,
        banks,
        gdn_index,
        (
            "gdn_w_q", "gdn_w_k", "gdn_w_v", "gdn_w_z", "gdn_w_a",
            "gdn_w_b", "gdn_w_o", "gdn_w_q_conv", "gdn_w_k_conv",
            "gdn_w_v_conv", "gdn_a_log", "gdn_dt_bias", "gdn_o_norm",
            *dense_nvfp4.names("gdn", dense_nvfp4.GDN_SCALE_NAMES),
        ),
    )
    state_bank = weights["gdn_state"] if state_bank is None else state_bank
    conv_bank = weights["gdn_conv"] if conv_bank is None else conv_bank
    raw["gdn_state"] = _select_state_into(
        banks, state_bank, gdn_index, state_sel,
    )
    raw["gdn_conv"] = _select_state_into(
        banks, conv_bank, gdn_index, conv_sel,
    )
    result = {
        "w_q": raw["gdn_w_q"],
        "w_k": raw["gdn_w_k"],
        "w_v": raw["gdn_w_v"],
        "w_z": raw["gdn_w_z"],
        "w_a": raw["gdn_w_a"],
        "w_b": raw["gdn_w_b"],
        "w_o": raw["gdn_w_o"],
        "q_conv": raw["gdn_w_q_conv"],
        "k_conv": raw["gdn_w_k_conv"],
        "v_conv": raw["gdn_w_v_conv"],
        "a_log": raw["gdn_a_log"],
        "dt_bias": raw["gdn_dt_bias"],
        "o_norm": raw["gdn_o_norm"],
        "state": raw["gdn_state"],
        "q_state": None if raw["gdn_conv"] is None else raw["gdn_conv"][
            :, :, 0:ACTIVE.gdn_q_width],
        "k_state": None if raw["gdn_conv"] is None else raw["gdn_conv"][
            :, :, ACTIVE.gdn_q_width:2 * ACTIVE.gdn_q_width],
        "v_state": None if raw["gdn_conv"] is None else raw["gdn_conv"][
            :, :, 2 * ACTIVE.gdn_q_width:ACTIVE.gdn_width],
    }
    if dense_nvfp4.enabled("gdn"):
        for name in dense_nvfp4.names("gdn", dense_nvfp4.GDN_SCALE_NAMES):
            result[name.removeprefix("gdn_")] = raw[name]
    return result


_BISECT_STATE_MODES = {
    # Read and write paths are selected independently so one board run can
    # attribute the non-repeatable decode state to the read or the write side.
    "static_release_scratch": {
        # r46 G control: keep the release's exact scratch read + core-0
        # select_scatter writeback, but make every block a static layer.  The
        # bisect helper wraps the static layer index in a [1] tensor so the
        # release index_select path is used instead of the direct slice.
        "state_read": "scratch", "conv_read": "scratch",
        "state_write": "release", "conv_write": "release",
    },
    "direct_read_release_write": {
        "state_read": "direct", "conv_read": "direct",
        "state_write": "release", "conv_write": "release",
    },
    "scratch_read_slots_write": {
        "state_read": "scratch", "conv_read": "scratch",
        "state_write": "slots", "conv_write": "slots",
    },
    "direct_prebarrier": {
        "state_read": "direct", "conv_read": "direct",
        "state_write": "direct", "conv_write": "direct",
        "prebarrier": True,
    },
    "conv_direct": {
        "state_read": "scratch", "conv_read": "direct",
        "state_write": "release", "conv_write": "direct",
    },
    "state_direct": {
        "state_read": "direct", "conv_read": "scratch",
        "state_write": "direct", "conv_write": "release",
    },
    "static_shard_write": {
        # r46 K control: G's static expansion but the release core-0 whole-row
        # select_scatter is replaced by one named-bank shard write per core.
        # Together with G / I / H this gives the {static,runtime} x
        # {core0-write,shard-write} 2x2 that separates static expansion from
        # the writeback RMW.
        "state_read": "scratch", "conv_read": "scratch",
        "state_write": "shard", "conv_write": "release",
    },
}


def _gdn_weights_at_bisect(
    weights, banks, gdn_index, *, state_bank, conv_bank,
    state_read_buf, conv_read_buf, state_write_buf, conv_write_buf,
    state_read, conv_read,
):
    """Assemble GDN weights with independent recurrent-state read/write paths."""
    if not isinstance(gdn_index, int):
        raise AssertionError("bisect state modes currently require a static layer")
    select_index = (
        gdn_index if not isinstance(gdn_index, int)
        else ax.dsl.full((1,), ax.int32, gdn_index)
    )
    gdn_w = _gdn_weights_at(weights, banks, gdn_index)
    if state_read == "scratch":
        gdn_w["state"] = _select_state_into(
            banks, state_bank, select_index, state_read_buf,
        )
    elif state_read != "direct":
        raise AssertionError(f"unknown state read path {state_read}")
    if conv_read == "scratch":
        conv = _select_state_into(
            banks, conv_bank, select_index, conv_read_buf,
        )
        gdn_w["q_state"] = conv[:, :, 0:ACTIVE.gdn_q_width]
        gdn_w["k_state"] = conv[
            :, :, ACTIVE.gdn_q_width:2 * ACTIVE.gdn_q_width]
        gdn_w["v_state"] = conv[
            :, :, 2 * ACTIVE.gdn_q_width:ACTIVE.gdn_width]
    elif conv_read != "direct":
        raise AssertionError(f"unknown conv read path {conv_read}")
    if state_write_buf is not None:
        gdn_w["state_out"] = state_write_buf
    if conv_write_buf is not None:
        gdn_w["q_state_out"] = conv_write_buf[
            :, :, 0:ACTIVE.gdn_q_width]
        gdn_w["k_state_out"] = conv_write_buf[
            :, :, ACTIVE.gdn_q_width:2 * ACTIVE.gdn_q_width]
        gdn_w["v_state_out"] = conv_write_buf[
            :, :, 2 * ACTIVE.gdn_q_width:ACTIVE.gdn_width]
    return gdn_w


def _qsa_weights_at_r12(weights, banks, qsa_index):
    """``layered_decode._qsa_weights_at`` with runtime KV-cache selection."""
    result = _qsa_weights_at(weights, banks, qsa_index)
    if not isinstance(qsa_index, int):
        for key, name in (
            ("cache", "qsa_cache"),
            ("raw", "qsa_raw"),
            ("pooled", "qsa_pooled"),
        ):
            bank = weights.get(name)
            if bank is None:
                result[key] = None
            elif bank.shape[0] == 1:
                result[key] = _view(banks, bank, 0)
            else:
                result[key] = _view(banks, bank, qsa_index)
    return result


def _block_phase(
    phase, block, src, state_active, ctx, weights, tag, colshard,
    share_qsa_state=False,
):
    # ``block`` is an int for the static first block and a runtime scalar for
    # the nine looped blocks.  The four physical layers in one block are
    # (3 GDN + 1 QSA); GDN/QSA banks therefore use different strides.
    if os.environ.get("R12_TEMPLATE_LAYERS", "0") == "1":
        layer = phase
        if os.environ.get("R12_TEMPLATE_RUNTIME_INDEX", "0") == "1":
            # A/B hook: keep the one-layer sparse bank but force GDN through
            # the runtime bank-coordinate path used by the real loop.
            gdn_index = ax.dsl.zeros((1,), ax.int32)
        else:
            gdn_index = phase
        qsa_index = 0
    else:
        layer = _affine(block, 4, phase)
        gdn_index = _affine(block, 3, phase)
        qsa_index = block
    suffix = f"{tag}_p{phase}"
    banks = {}
    hc_attn, hc_ffn, moe_w = _hc_weights_at(weights, banks, layer)
    mixed = ax.dsl.create_tensor(
        (1, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r12_mixed_{suffix}",
    )
    injection = ax.dsl.create_tensor(
        (1, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r12_inj_{suffix}",
    )
    branch = ax.dsl.create_tensor(
        (1, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r12_branch_{suffix}",
    )
    scratch = ax.dsl.create_tensor(
        (1, ACTIVE.hc_lowrank), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r12_hc_scratch_{suffix}",
    )
    if colshard:
        _hc_read_colshard(
            src, hc_attn, banks, 1, f"r12_{suffix}_attn",
            mixed, injection, scratch,
        )
    else:
        raise AssertionError("R12 layer probe uses the colshard HC read")
    if phase == 3:
        qsa_w = _qsa_weights_at_r12(weights, banks, qsa_index)
        if share_qsa_state:
            # The probe shares one paged KV/raw/pooled buffer across all ten
            # QSA layers.  State values do not change cycles or the cmp
            # criterion (ref and board use the same buffer), and a real
            # per-layer 32-page cache would add ~190 MB to the package.
            for name in ("qsa_cache", "qsa_raw", "qsa_pooled"):
                qsa_w[name.removeprefix("qsa_")] = _view(
                    banks, weights[name], 0,
                )
        from sgl_kernel_axera.models.qwen38_fn.layered_decode import (
            _qsa_layer_decode,
        )
        _qsa_layer_decode(mixed, branch, qsa_w, banks, 1, ctx)
    else:
        state_mode = ctx.get("state_mode", "scratch")
        state_bank = ctx.get("gdn_state_bank", weights["gdn_state"])
        conv_bank = ctx.get("gdn_conv_bank", weights["gdn_conv"])
        bisect_cfg = _BISECT_STATE_MODES.get(state_mode)
        if bisect_cfg is not None:
            if not isinstance(gdn_index, int) and not bisect_cfg.get("runtime"):
                raise AssertionError("bisect state modes require a static layer")
            state_sel = ctx.get("gdn_state_sel")
            conv_sel = ctx.get("gdn_conv_sel")
            if state_sel is None or conv_sel is None:
                raise AssertionError(
                    "bisect state modes need gdn_state_sel/gdn_conv_sel")
            state_read = bisect_cfg["state_read"]
            conv_read = bisect_cfg["conv_read"]
            state_write = bisect_cfg["state_write"]
            conv_write = bisect_cfg["conv_write"]
            state_read_buf = state_sel if state_read == "scratch" else None
            conv_read_buf = conv_sel if conv_read == "scratch" else None
            state_write_buf = (
                state_sel if state_write in ("release", "shard") else None)
            conv_write_buf = conv_sel if conv_write == "release" else None
            if state_write == "slots":
                state_write_buf = axd.shmem_create_tensor(
                    state_sel.shape, state_sel.dtype,
                    name=f"q4a35_r12_state_stage_{suffix}",
                )
            if conv_write == "slots":
                conv_write_buf = axd.shmem_create_tensor(
                    conv_sel.shape, conv_sel.dtype,
                    name=f"q4a35_r12_conv_stage_{suffix}",
                )
            gdn_w = _gdn_weights_at_bisect(
                weights, banks, gdn_index,
                state_bank=state_bank, conv_bank=conv_bank,
                state_read_buf=state_read_buf,
                conv_read_buf=conv_read_buf,
                state_write_buf=state_write_buf,
                conv_write_buf=conv_write_buf,
                state_read=state_read, conv_read=conv_read,
            )
            if bisect_cfg.get("prebarrier"):
                # Make the previous producer's named-bank row visible to this
                # core before the static direct slice is read.
                axd.pub(state_bank)
                axd.pub(conv_bank)
                axd.sub(state_bank)
                axd.sub(conv_bank)
        elif state_mode == "direct":
            # A/B path: keep the recurrent state in its production 5-D bank
            # and let the existing runtime bank-coordinate gather address the
            # row directly, as the per-layer dec_gdn kernel does.  No explicit
            # DDR scratch and no scatter-back.
            gdn_w = _gdn_weights_at(weights, banks, gdn_index)
        elif state_mode == "directview":
            # Same direct read/write of the production state row as
            # ``direct``, but keep the registered bank view so ``gdn_state``/
            # ``gdn_conv`` are addressed through their real tensor name.  The
            # concrete pub/sub below then orders the actual store target; the
            # ``direct`` static slice is a derived tensor whose writes are not
            # covered by ``pub(state_bank)`` on AX8860.
            gdn_w = _gdn_weights_at(
                weights, banks, gdn_index, state_view=True)
        elif state_mode in ("staged", "staged_slots"):
            # Read the production row directly; stage the updated row in the
            # existing decode scratch inputs and write it back with one
            # named-bank scatter per contiguous core shard.  The release's
            # core-0 scatter path is deterministic on AX8860; direct static
            # stores of the same row are not.
            state_sel = ctx.get("gdn_state_sel")
            conv_sel = ctx.get("gdn_conv_sel")
            if state_sel is None or conv_sel is None:
                raise AssertionError("staged state needs gdn_state_sel/gdn_conv_sel")
            if state_mode == "staged_slots":
                # Reusing the two host staging rows across all GDN layers lets
                # a later layer overwrite a row while another core is still
                # scattering the previous one.  CRUN is globally ordered and
                # cannot expose that WAR hazard.  Give every static layer its
                # own internal DDR row; layer count is known on this path.
                state_sel = axd.shmem_create_tensor(
                    state_sel.shape, state_sel.dtype,
                    name=f"q4a35_r12_state_stage_{suffix}",
                )
                conv_sel = axd.shmem_create_tensor(
                    conv_sel.shape, conv_sel.dtype,
                    name=f"q4a35_r12_conv_stage_{suffix}",
                )
            gdn_w = _gdn_weights_at(weights, banks, gdn_index)
            gdn_w["state_out"] = state_sel
            gdn_w["q_state_out"] = conv_sel[:, :, 0:ACTIVE.gdn_q_width]
            gdn_w["k_state_out"] = conv_sel[
                :, :, ACTIVE.gdn_q_width:2 * ACTIVE.gdn_q_width]
            gdn_w["v_state_out"] = conv_sel[
                :, :, 2 * ACTIVE.gdn_q_width:ACTIVE.gdn_width]
        elif state_mode == "flat":
            gdn_w = _gdn_weights_at_flat(weights, banks, gdn_index)
        elif state_mode == "flat3d":
            gdn_w = _gdn_weights_at_flat(
                weights, banks, gdn_index, three_d=True)
        elif state_mode == "shardview":
            # Runtime layer coordinate plus one contiguous bank row per head
            # plane: each GDN core loads/stores only its own 8-head slice.
            gdn_w = _gdn_weights_at_flat(
                weights, banks, gdn_index, row_plane=True)
        elif state_mode == "runtime_shard_write":
            # r46 H fallback for the runtime loop.  A direct dynamic-index
            # gather of the 5-D/8-head state bank does not lower on AX8860
            # (see REPORT.r46.md), so keep the release's DDR scratch read
            # (gdn_state_sel/gdn_conv_sel) but replace the core-0 whole-row
            # select_scatter with a per-core named-bank shard write.
            state_sel = ctx.get("gdn_state_sel")
            conv_sel = ctx.get("gdn_conv_sel")
            if state_sel is None or conv_sel is None:
                raise AssertionError(
                    "runtime_shard_write needs scratch state inputs")
            gdn_w = _gdn_weights_at_r12(
                weights, banks, gdn_index, state_sel=state_sel,
                conv_sel=conv_sel, state_bank=state_bank,
                conv_bank=conv_bank,
            )
        else:
            state_sel = ctx.get("gdn_state_sel")
            conv_sel = ctx.get("gdn_conv_sel")
            gdn_w = _gdn_weights_at_r12(
                weights, banks, gdn_index, state_sel=state_sel, conv_sel=conv_sel,
                state_bank=state_bank, conv_bank=conv_bank,
            )
        _gdn_layer(
            mixed, branch, gdn_w, banks, 1, None,
            prior_state_scale=state_active, fresh_prefill=False,
            name_suffix=f"_r12_{suffix}",
        )
        if bisect_cfg is not None:
            if state_write != "direct":
                axd.pub(state_write_buf)
                axd.sub(state_write_buf)
            if conv_write != "direct":
                axd.pub(conv_write_buf)
                axd.sub(conv_write_buf)
            core = ax.program_id(0)
            if state_write == "release" and core == 0:
                _scatter_state_back(
                    banks, state_bank,
                    ax.dsl.full((1,), ax.int32, gdn_index), state_write_buf)
            elif state_write in ("slots", "shard"):
                _scatter_state_shard(
                    state_bank, gdn_index, state_write_buf, core, 4)
            if conv_write in ("release", "slots") and core == 0:
                _scatter_state_back(
                    banks, conv_bank,
                    ax.dsl.full((1,), ax.int32, gdn_index), conv_write_buf)
        elif state_mode == "runtime_shard_write":
            state_sel = ctx.get("gdn_state_sel")
            conv_sel = ctx.get("gdn_conv_sel")
            # Every GDN core's quarter of the updated row is complete before
            # any core scatters it back; each core targets a disjoint row of
            # the named gdn_state bank, so there is no shared-row RMW.
            axd.pub(state_sel)
            axd.pub(conv_sel)
            axd.sub(state_sel)
            axd.sub(conv_sel)
            core = ax.program_id(0)
            _scatter_state_shard(state_bank, gdn_index, state_sel, core, 4)
            if core == 0:
                # The 48 KiB conv row stays single-writer (separate J probe).
                _scatter_state_back(banks, conv_bank, gdn_index, conv_sel)
        elif state_mode == "scratch" and not isinstance(gdn_index, int):
            # GDN partitions the row across all four cores.  ``sync_all`` is
            # only a marker on AX8860; without a real publication the core-0
            # scatter can read another core's stale DDR tile.  This is the
            # board-only multi-token drift: CRUN is globally ordered.
            axd.pub(state_sel)
            axd.pub(conv_sel)
            axd.sub(state_sel)
            axd.sub(conv_sel)
            core0 = ax.program_id(0)
            if core0 == 0:
                _scatter_state_back(banks, state_bank, gdn_index, state_sel)
                _scatter_state_back(banks, conv_bank, gdn_index, conv_sel)
        elif state_mode in ("staged", "staged_slots") and not isinstance(gdn_index, int):
            raise AssertionError("staged state currently requires a static layer")
        elif state_mode in ("staged", "staged_slots"):
            if state_mode == "staged":
                state_sel = ctx.get("gdn_state_sel")
                conv_sel = ctx.get("gdn_conv_sel")
            # Every GDN shard of the updated row is complete before any core
            # scatters it back; the write target is the named gdn_state bank.
            axd.pub(state_sel)
            axd.pub(conv_sel)
            axd.sub(state_sel)
            axd.sub(conv_sel)
            core = ax.program_id(0)
            _scatter_state_shard(state_bank, gdn_index, state_sel, core, 4)
            if core == 0:
                # The 48 KiB conv row is cheap and stays single-writer.
                _scatter_state_back(
                    banks, conv_bank,
                    ax.dsl.full((1,), ax.int32, gdn_index), conv_sel)
        # Make the completed recurrent rows visible to the next token (the
        # in-kernel chain package runs two tokens from one launch) and to any
        # later in-graph reader.  Direct/static blocks also write the bank row
        # from every core, so they use the same publication.
        axd.pub(state_bank)
        axd.pub(conv_bank)
        axd.sub(state_bank)
        axd.sub(conv_bank)

    res_mid = _ocm_residual(f"{suffix}_mid")
    _hc_write_tiled(
        src, branch, injection, hc_attn, banks, 1,
        f"r12_{suffix}_attn", out=res_mid,
    )
    _publish(res_mid)

    mixed2 = ax.dsl.create_tensor(
        (1, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r12_mixed_ffn_{suffix}",
    )
    injection2 = ax.dsl.create_tensor(
        (1, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r12_inj_ffn_{suffix}",
    )
    scratch2 = ax.dsl.create_tensor(
        (1, ACTIVE.hc_lowrank), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r12_hc_scratch_ffn_{suffix}",
    )
    _hc_read_colshard(
        res_mid, hc_ffn, banks, 1, f"r12_{suffix}_ffn",
        mixed2, injection2, scratch2,
    )
    moe_out = ax.dsl.create_tensor(
        (1, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r12_moe_{suffix}",
    )
    if os.environ.get("R12_REAL_MOE", "0") == "1":
        _moe_layer(mixed2, moe_out, moe_w, banks, 1, chunk_size=16)
    else:
        _moe_routed_probe(mixed2, moe_out, moe_w, banks=banks)
    dst = _ocm_residual(f"{suffix}_out")
    _hc_write_tiled(
        res_mid, moe_out, injection2, hc_ffn, banks, 1,
        f"r12_{suffix}_ffn", out=dst,
    )
    return _publish(dst)


def _block(block, current, state_active, ctx, weights, tag, share_qsa_state):
    for phase in range(4):
        current = _block_phase(
            phase, block, current, state_active, ctx, weights, tag, True,
            share_qsa_state=share_qsa_state,
        )
        axd.sync_all()
    return current


def _tag_name(tag, name):
    return f"{tag}_{name}" if tag else name


def _loop40_body(
    res_in, state_active, positions, prefix, kv_length, query_count,
    cache_location, pages, q_cos, q_sin, index_cos, index_sin,
    cos_block_base, ple_embd, ple_tmp, gdn_state_sel, gdn_conv_sel,
    weights, tag="", blocks=10, state_mode="scratch",
    state_bank=None, conv_bank=None,
):
    """One token through ``blocks`` four-layer blocks; return the residual."""
    share_qsa_state = os.environ.get("R12_SHARE_QSA_STATE", "0") == "1"
    state_bank = weights["gdn_state"] if state_bank is None else state_bank
    conv_bank = weights["gdn_conv"] if conv_bank is None else conv_bank
    ctx = {
        "positions": positions, "prefix": prefix, "kv_length": kv_length,
        "query_count": query_count, "cache_location": cache_location,
        "pages": pages, "q_cos": q_cos, "q_sin": q_sin,
        "index_cos": index_cos, "index_sin": index_sin,
        "cos_block_base": cos_block_base, "valid_tokens": None,
        "gdn_state_sel": gdn_state_sel, "gdn_conv_sel": gdn_conv_sel,
        "gdn_state_bank": state_bank, "gdn_conv_bank": conv_bank,
        "state_mode": state_mode,
    }
    state_scale = ax.dsl.create_tensor(
        (1,), ax.fp32, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r12_state_scale{('_' + tag) if tag else ''}",
    )
    ax.dsl.load(state_active, r=state_scale)
    stage = _ocm_residual(_tag_name(tag, "entry"))
    ax.dsl.load(res_in, r=stage)
    _publish(stage)

    # The PLE update is only after physical layer 1.  Emit block zero
    # explicitly, then keep the remaining blocks in one runtime loop.
    current = stage
    for phase in range(4):
        current = _block_phase(
            phase, 0, current, state_scale, ctx, weights,
            _tag_name(tag, "pre"), True,
            share_qsa_state=share_qsa_state,
        )
        # ``ple_layer_id`` is the 0-based layer whose *input* receives the PLE
        # update.  Consume the residual of the preceding layer, matching
        # ``model._run_block`` rather than applying PLE after this layer.
        if phase + 1 == ACTIVE.ple_layer_id:
            ple_out = _ocm_residual(_tag_name(tag, "post_ple"))
            dec_ple_value(current, ple_embd, ple_tmp, **weights)
            # PLE branches are DDR writes by one core each, but every core
            # reloads the whole ple_tmp row into its shared residual.  Without
            # this publication the board can read another core's stale branch
            # (CRUN is globally ordered and hides it).
            axd.pub(ple_tmp)
            axd.sub(ple_tmp)
            ax.dsl.load(ple_tmp, r=ple_out)
            current = _publish(ple_out)
        axd.sync_all()

    if blocks > 1 and os.environ.get("R12_STATIC_BLOCKS", "0") == "1":
        # Unrolled path: each block has a static layer coordinate, so GDN can
        # address its recurrent-state row directly and write it from the same
        # core that owns the state tile.  This avoids the runtime Range path's
        # DDR state_out -> core-0 scatter, which is a cross-core read of freshly
        # written DDR on AX8860 (CRUN cannot reproduce the stale read).
        for block in range(1, blocks):
            current = _block(
                block, current, state_scale, ctx, weights,
                _tag_name(tag, f"static{block}"), share_qsa_state,
            )
            axd.sync_all()
    elif blocks > 1:
        one = ax.dsl.full((1,), ax.int32, 1)
        start = ax.dsl.full((1,), ax.int32, 1)
        stop = ax.dsl.full((1,), ax.int32, blocks)
        loop_index = ax.dsl.zeros((1,), ax.int32)

        # Carry the recurrent banks explicitly.  The body mutates them through
        # views; without a loop-carried edge the next iteration's first GDN
        # can select the bank before the previous iteration's last scatter
        # completes (board: gdn index 3b state/conv and 3b+2 conv were bad).
        def body(block, hidden, carried_state, carried_conv):
            iter_ctx = dict(ctx)
            iter_ctx["gdn_state_bank"] = carried_state
            iter_ctx["gdn_conv_bank"] = carried_conv
            return (
                _block(
                    block, hidden, state_scale, iter_ctx, weights,
                    _tag_name(tag, "loop"), share_qsa_state,
                ),
                carried_state,
                carried_conv,
            )

        (current, state_bank, conv_bank) = ax.dsl.range(
            loop_index, start, stop, one, body, current, state_bank, conv_bank,
            unroll_factor=1,
        )
    return current


def r12_loop40_value(
    res_in, state_active, positions, prefix, kv_length, query_count,
    cache_location, pages, q_cos, q_sin, index_cos, index_sin,
    cos_block_base, ple_embd, ple_tmp, gdn_state_sel, gdn_conv_sel, res_out,
    **weights,
):
    """One token through ten four-layer blocks in one kernel launch."""
    state_mode = os.environ.get("R12_STATE_MODE", "scratch")
    # The packaged kernel always uses ten blocks.  The test override builds a
    # smaller real-input subgraph so the recurrent-state path can be compared
    # without the full-loop CRUN exceeding the 30 GB RSS cap.
    blocks = int(os.environ.get("R12_TEST_BLOCKS", "10"))
    current = _loop40_body(
        res_in, state_active, positions, prefix, kv_length, query_count,
        cache_location, pages, q_cos, q_sin, index_cos, index_sin,
        cos_block_base, ple_embd, ple_tmp, gdn_state_sel, gdn_conv_sel,
        weights, tag="", blocks=blocks, state_mode=state_mode,
    )
    ax.dsl.store(current, r=res_out)
    return res_out


def r12_loop40_chain_value(
    res_in, state_active, positions, prefix, kv_length, query_count,
    cache_location, pages, q_cos, q_sin, index_cos, index_sin,
    cos_block_base, ple_embd, ple_tmp, gdn_state_sel, gdn_conv_sel, res_out,
    gdn_state_dbg, gdn_conv_dbg, qsa_cache_dbg, qsa_raw_dbg, qsa_pooled_dbg,
    gdn_state_sel_dbg, gdn_conv_sel_dbg,
    **weights,
):
    """N consecutive decode tokens in one launch, sharing live state banks."""
    tokens = int(res_in.shape[0])
    assert state_active.shape[0] == tokens
    blocks = int(os.environ.get("R12_CHAIN_BLOCKS", "10"))
    state_mode = os.environ.get("R12_STATE_MODE", "scratch")
    token_sub = os.environ.get("R12_CHAIN_TOKEN_SUB", "1") == "1"
    for t in range(tokens):
        if t and token_sub:
            # Token t's first selector must wait for token t-1's last GDN
            # scatter.  Host launches get this ordering for free; an in-graph
            # chain needs an explicit subscription.  With the loop-carried
            # state banks (the ``ax.dsl.range`` operands) the data edge
            # already orders the two token ranges, and an explicit cross-range
            # pub/sub is rejected by the one-pass scheduler, so allow turning
            # this off.
            axd.sub(weights["gdn_state"])
            axd.sub(weights["gdn_conv"])
        current = _loop40_body(
            res_in[t:t + 1], state_active[t:t + 1],
            positions[t:t + 1], prefix[t:t + 1],
            kv_length[t:t + 1], query_count[t:t + 1],
            cache_location[t:t + 1].reshape(2), pages,
            q_cos[t:t + 1], q_sin[t:t + 1],
            index_cos[t:t + 1].reshape(4, 32),
            index_sin[t:t + 1].reshape(4, 32),
            cos_block_base[t:t + 1], ple_embd[t:t + 1], ple_tmp,
            gdn_state_sel, gdn_conv_sel, weights,
            tag=f"t{t}", blocks=blocks, state_mode=state_mode,
        )
        ax.dsl.store(current, r=res_out[t:t + 1])
        axd.sync_all()

    gdn_rows = [int(x) for x in
                os.environ.get("R12_CHAIN_GDN_ROWS", "0,1,2,3,14,15,16,27,28,29").split(",")]
    qsa_rows = [int(x) for x in
                os.environ.get("R12_CHAIN_QSA_ROWS", "0,1,5,9").split(",")]
    for slot, row in enumerate(gdn_rows):
        ax.dsl.move(weights["gdn_state"][row:row + 1],
                    r=gdn_state_dbg[slot:slot + 1])
        ax.dsl.move(weights["gdn_conv"][row:row + 1],
                    r=gdn_conv_dbg[slot:slot + 1])
    for slot, row in enumerate(qsa_rows):
        ax.dsl.move(weights["qsa_cache"][row:row + 1],
                    r=qsa_cache_dbg[slot:slot + 1])
        ax.dsl.move(weights["qsa_raw"][row:row + 1],
                    r=qsa_raw_dbg[slot:slot + 1])
        ax.dsl.move(weights["qsa_pooled"][row:row + 1],
                    r=qsa_pooled_dbg[slot:slot + 1])
    ax.dsl.move(gdn_state_sel, r=gdn_state_sel_dbg)
    ax.dsl.move(gdn_conv_sel, r=gdn_conv_sel_dbg)
    # Returning every debug buffer keeps its copy in the graph.  Writes to a
    # tensor that is neither returned nor an output are eliminated.
    return (res_out, gdn_state_dbg, gdn_conv_dbg, qsa_cache_dbg, qsa_raw_dbg,
            qsa_pooled_dbg, gdn_state_sel_dbg, gdn_conv_sel_dbg)


def r12_qsa_layer_value(
    mixed, branch, positions, prefix, kv_length, query_count, cache_location,
    pages, q_cos, q_sin, index_cos, index_sin, cos_block_base, **weights,
):
    """One complete QSA decode layer for FP8/NVFP4 board isolation."""
    from sgl_kernel_axera.models.qwen38_fn.layered_decode import (
        _qsa_layer_decode,
    )

    ctx = {
        "positions": positions, "prefix": prefix, "kv_length": kv_length,
        "query_count": query_count, "cache_location": cache_location,
        "pages": pages, "q_cos": q_cos, "q_sin": q_sin,
        "index_cos": index_cos, "index_sin": index_sin,
        "cos_block_base": cos_block_base, "valid_tokens": None,
    }
    qsa_w = _qsa_weights_at(weights, {}, 0)
    _qsa_layer_decode(mixed, branch, qsa_w, {}, 1, ctx)
    return branch


def _moe_layer8(mixed, branch, weights, banks, rows):
    """Four-row MoE on an 8-expert probe bank.

    The production 35B-A3B bank has 256 experts; a complete 40-layer probe
    would be >5 GB.  Eight rows keep the same top-8 expert payload and let
    ``verify_moe`` visit the union once.  The router read is 8x smaller than
    production, so MoE cycles are a lower bound; the report applies the R5
    measured verify4/T=1 MoE ratio to the real union.
    """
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
    verify_moe(
        *args,
        top_k=ACTIVE.num_experts_per_tok, num_experts=8,
        norm_topk_prob=True, output_ax=branch, rows=rows,
        add_residual=False, input_norm_w=None, banks=banks,
        expert_count=8,
    )
    _publish(branch)


def _verify4_block(block, current, rows, ctx, weights, banks, tag, ple_embd):
    """One 3-GDN+1-QSA block for four causal rows."""
    core, cores = ax.program_id(0), ax.num_programs(0)
    phases = int(os.environ.get("R12_VERIFY4_PHASES", "4"))
    for phase in range(phases):
        if os.environ.get("R12_TEMPLATE_LAYERS", "0") == "1":
            layer = phase
            gdn_index = phase
            qsa_index = 0
        else:
            layer = _affine(block, 4, phase)
            gdn_index = _affine(block, 3, phase)
            qsa_index = block
        if ple_embd is not None and layer == ACTIVE.ple_layer_id:
            current = _ple(
                current, ple_embd, weights, rows, core, cores,
            )
        suffix = f"{tag}_p{phase}"
        hc_attn, hc_ffn, moe_w = _hc_weights_at(weights, banks, layer)
        mixed = ax.dsl.create_tensor(
            (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f"q4a35_r12_v4_mixed_{suffix}",
        )
        injection = ax.dsl.create_tensor(
            (rows, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f"q4a35_r12_v4_inj_{suffix}",
        )
        branch = ax.dsl.create_tensor(
            (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f"q4a35_r12_v4_branch_{suffix}",
        )
        scratch = ax.dsl.create_tensor(
            (rows, ACTIVE.hc_lowrank), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f"q4a35_r12_v4_scratch_{suffix}",
        )
        _hc_read_colshard(
            current, hc_attn, banks, rows, f"v4_{suffix}_attn",
            mixed, injection, scratch,
        )
        if phase == 3:
            from sgl_kernel_axera.models.qwen38_fn.layered_decode import (
                _qsa_layer_decode,
            )
            qsa_w = _qsa_weights_at(weights, banks, qsa_index)
            for name in ("qsa_cache", "qsa_raw", "qsa_pooled"):
                qsa_w[name.removeprefix("qsa_")] = _view(
                    banks, weights[name], qsa_index,
                )
            _qsa_layer_decode(mixed, branch, qsa_w, banks, rows, ctx)
        else:
            gdn_w = _gdn_weights_at(weights, banks, gdn_index)
            _gdn_layer(
                mixed, branch, gdn_w, banks, rows, None,
                prior_state_scale=ctx["state_active"], fresh_prefill=False,
                chunk_size=1, name_suffix=f"_r12_v4_{suffix}",
            )
        res_mid = _ocm_residual(f"v4_{suffix}_mid", rows)
        _hc_write_tiled(
            current, branch, injection, hc_attn, banks, rows,
            f"v4_{suffix}_attn", out=res_mid,
        )
        _publish(res_mid)
        current = res_mid

        mixed2 = ax.dsl.create_tensor(
            (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f"q4a35_r12_v4_mixed_ffn_{suffix}",
        )
        injection2 = ax.dsl.create_tensor(
            (rows, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f"q4a35_r12_v4_inj_ffn_{suffix}",
        )
        scratch2 = ax.dsl.create_tensor(
            (rows, ACTIVE.hc_lowrank), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f"q4a35_r12_v4_scratch_ffn_{suffix}",
        )
        _hc_read_colshard(
            current, hc_ffn, banks, rows, f"v4_{suffix}_ffn",
            mixed2, injection2, scratch2,
        )
        moe_out = ax.dsl.create_tensor(
            (rows, HIDDEN), ax.bf16,
            ax.MemoryType.DDR if rows > 1 else ax.MemoryType.SHARED_OCM,
            name=f"q4a35_r12_v4_moe_{suffix}",
        )
        _moe_layer8(mixed2, moe_out, moe_w, banks, rows)
        dst = _ocm_residual(f"v4_{suffix}_out", rows)
        _hc_write_tiled(
            current, moe_out, injection2, hc_ffn, banks, rows,
            f"v4_{suffix}_ffn", out=dst,
        )
        _publish(dst)
        current = dst
        axd.sync_all()
    return current


def r12_verify4_layers_value(
    x, ple_embd, positions, prefix, kv_length, query_count, cache_location,
    pages, q_cos, q_sin, index_cos, index_sin, cos_block_base, state_active,
    res_out, **weights,
):
    """Four causal rows through all 40 layers in one runtime loop.

    The multi-row body uses the production ``_run_block`` path: GDN advances
    the recurrent state with ``chunk_size=1`` exactly like four T=1 decode
    calls, and MoE visits the union of selected experts once per row group.
    """
    rows = int(x.shape[0])
    assert rows == 4, x.shape
    token = ax.dsl.create_tensor(
        (rows, BRANCHES, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q4a35_r12_verify4_token",
    )
    source = x.reshape(rows, BRANCHES, HIDDEN)
    if source.memory_type == ax.MemoryType.DDR:
        ax.dsl.load(source, r=token)
    else:
        ax.dsl.move(source, r=token)
    _publish(token)
    state_scale = ax.dsl.create_tensor(
        (1,), ax.fp32, ax.MemoryType.SHARED_OCM,
        name="q4a35_r12_v4_state_scale",
    )
    ax.dsl.load(state_active, r=state_scale)
    ctx = {
        "positions": positions, "prefix": prefix, "kv_length": kv_length,
        "query_count": query_count, "cache_location": cache_location,
        "pages": pages, "q_cos": q_cos, "q_sin": q_sin,
        "index_cos": index_cos, "index_sin": index_sin,
        "cos_block_base": cos_block_base, "valid_tokens": None,
        "state_active": state_scale,
    }
    banks = {}
    token = _verify4_block(
        0, token, rows, ctx, weights, banks, "v4_pre", ple_embd,
    )
    one = ax.dsl.full((1,), ax.int32, 1)
    blocks = int(os.environ.get("R12_VERIFY4_BLOCKS", "10"))
    stop = ax.dsl.full((1,), ax.int32, blocks)

    def body(block, hidden):
        return (
            _verify4_block(
                block, hidden, rows, ctx, weights, banks, "v4_loop", None,
            ),
        )

    (token,) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), one, stop, one, body, token,
        unroll_factor=1,
    )
    ax.dsl.store(token, r=res_out)
    return res_out


TOP_TILE = 512


def r12_verify4_head_topk_value(
    res_in, mixed, cand_ids, cand_logits, **weights,
):
    """Four-row final HC read plus exact logits for a candidate row set."""
    rows = int(res_in.shape[0])
    assert rows == 4, res_in.shape
    assert cand_logits.shape == (rows, cand_ids.shape[0]), cand_logits.shape
    banks = {}
    final = (
        weights["final_hc_norm"], weights["final_hc_down"],
        weights["final_hc_up"], None,
        weights.get("final_hc_down_scale"),
        weights.get("final_hc_down_scale2"),
        weights.get("final_hc_up_scale"),
        weights.get("final_hc_up_scale2"),
    )
    hidden, _ = _hc_read_tiled(
        res_in, final, banks, rows, "v4_head", io_mixed=mixed,
    )
    hidden = (
        ax.dsl.load(hidden) if hidden.memory_type == ax.MemoryType.DDR
        else hidden
    )
    ids = (
        ax.dsl.load(cand_ids)
        if cand_ids.memory_type == ax.MemoryType.DDR else cand_ids
    )
    candidates = ids.shape[0]
    cores, core = ax.num_programs(0), ax.program_id(0)
    tiles = (candidates + TOP_TILE - 1) // TOP_TILE
    for tile in range(core, tiles, cores):
        start = tile * TOP_TILE
        stop = min(start + TOP_TILE, candidates)
        ids_tile = ids[start:stop]
        rows_w = gather_rows(weights["lm_head"], ids_tile, dim=0, banks=banks)
        scales = gather_rows(
            weights["lm_head_scale"], ids_tile, dim=0, banks=banks,
        )
        logits = linear(
            hidden, rows_w, scales, f"q4a35_r12_v4_head_{start}",
            output_dtype=ax.fp32,
        )
        ax.dsl.store(logits, r=cand_logits[:, start:stop])
    return cand_logits


def r12_verify8_real_value(
    x, ple_embd, positions, prefix, kv_length, query_count, cache_location,
    pages, q_cos, q_sin, index_cos, index_sin, cos_block_base, state_active,
    res_out, **weights,
):
    """Four rows through the first eight real layer banks in one launch."""
    rows = int(x.shape[0])
    assert rows == 4, x.shape
    token = ax.dsl.create_tensor(
        (rows, BRANCHES, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q4a35_r12_v8_token",
    )
    source = x.reshape(rows, BRANCHES, HIDDEN)
    if source.memory_type == ax.MemoryType.DDR:
        ax.dsl.load(source, r=token)
    else:
        ax.dsl.move(source, r=token)
    _publish(token)
    state_scale = ax.dsl.create_tensor(
        (1,), ax.fp32, ax.MemoryType.SHARED_OCM,
        name="q4a35_r12_v8_state_scale",
    )
    ax.dsl.load(state_active, r=state_scale)
    ctx = {
        "positions": positions, "prefix": prefix, "kv_length": kv_length,
        "query_count": query_count, "cache_location": cache_location,
        "pages": pages, "q_cos": q_cos, "q_sin": q_sin,
        "index_cos": index_cos, "index_sin": index_sin,
        "cos_block_base": cos_block_base, "valid_tokens": None,
        "state_active": state_scale,
    }
    banks = {}
    token = _verify4_block(
        0, token, rows, ctx, weights, banks, "v8_b0", ple_embd,
    )
    token = _verify4_block(
        1, token, rows, ctx, weights, banks, "v8_b1", None,
    )
    ax.dsl.store(token, r=res_out)
    return res_out


_PACKED = {"gdn_w_packed", "gdn_w_packed_scale"}
_LOOP_WEIGHTS = (
    set(_HC_MOE_NAMES) | set(_GDN_NAMES) | set(_QSA_NAMES) | {
        *set(_PLE),
    }
)
_HEAD_WEIGHTS = {
    "final_hc_norm", "final_hc_down", "final_hc_up",
    "final_hc_down_scale", "final_hc_down_scale2",
    "final_hc_up_scale", "final_hc_up_scale2",
    "lm_head", "lm_head_scale",
}


r12_gdn_proj_packed_kernel = create_kernel(
    r12_gdn_proj_packed_value, _PACKED, run_mode=RUN_MODE,
)
r12_read_packed_kernel = create_kernel(
    r12_read_packed_value, {"gdn_w_packed"}, run_mode=RUN_MODE,
)
r12_read_split_kernel = create_kernel(
    r12_read_split_value,
    {"gdn_w_q", "gdn_w_k", "gdn_w_v", "gdn_w_z", "gdn_w_a", "gdn_w_b"},
    run_mode=RUN_MODE,
)
r12_loop40_kernel = create_kernel(
    r12_loop40_value, _LOOP_WEIGHTS, run_mode=RUN_MODE,
)
r12_loop40_chain_kernel = create_kernel(
    r12_loop40_chain_value, _LOOP_WEIGHTS, run_mode=RUN_MODE,
)
r12_qsa_layer_kernel = create_kernel(
    r12_qsa_layer_value, set(_QSA_NAMES), run_mode=RUN_MODE,
)
r12_verify4_layers_kernel = create_kernel(
    r12_verify4_layers_value, _LOOP_WEIGHTS, run_mode=RUN_MODE,
)
r12_verify4_head_topk_kernel = create_kernel(
    r12_verify4_head_topk_value, _HEAD_WEIGHTS, run_mode=RUN_MODE,
)
r12_verify8_real_kernel = create_kernel(
    r12_verify8_real_value, _LOOP_WEIGHTS, run_mode=RUN_MODE,
)


__all__ = [
    "r12_gdn_proj_packed_kernel",
    "r12_read_packed_kernel",
    "r12_read_split_kernel",
    "r12_loop40_kernel",
    "r12_loop40_chain_kernel",
    "r12_qsa_layer_kernel",
    "r12_verify4_layers_kernel",
    "r12_verify4_head_topk_kernel",
    "r12_verify8_real_kernel",
]
