"""Fused MiniCPM5-15B-A2.5B whole-depth decode and paged prefill helpers.

The decode kernel statically unrolls all 28 transformer layers and the LM head
into one graph.  Every layer keeps its own paged-KV input, writes the current
token through ``store_paged_kv``, and uses the same 256-row page layout as the
layered kernels.  Weight banks stay in DDR and are indexed statically by
layer; the 27-layer NVFP4 expert banks are split into four < 2 GiB groups.

``pre_attn_pages`` statically tiles eight 256-row prefill pages into one
kernel call.  Page p is written before page p+1 reads it and the KV tensor is
published between adjacent tiles.  The host pads a final short group to eight
pages, so one kernel covers every context length.
"""

from __future__ import annotations

import os

import numpy as np

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.minicpm5_layers import dense as dense_layer
from ax_kernels.minicpm5_layers import head as head_layer
from ax_kernels.minicpm5_layers import moe_decode as moe_layer
from ax_kernels.qwen3_paged_kv_attn_decode_shared_kv import (
    decode_paged_kv_shared_kv_kernel,
)
from ax_kernels.qwen3_paged_kv_attn_prefill import prefill_paged_kv_kernel


RUN_MODE = ax.RunMode(os.environ.get("RUN_MODE", "CRUN"))
PAGE = 256
HIDDEN = 2048
EXPERTS = 160
TOP_K = 16
ROUTED_SCALE = 3.66
DEC_EXPERT_GROUP = 7  # 27 MoE layers -> 7 + 7 + 7 + 6; every FP4 bank < 2 GiB


def _attn(
    x,
    norm,
    w_q, w_q_scale, w_q_scale2,
    w_k, w_k_scale, w_k_scale2,
    w_v, w_v_scale, w_v_scale2,
    w_o, w_o_scale, w_o_scale2,
    qk_dummy,
    cos, sin, position_ids,
    kv_cache,
    indptr, indices, last_page_len,
    cache_location,
    out,
):
    decode_paged_kv_shared_kv_kernel.func(
        x, norm,
        w_q, w_q_scale, w_q_scale2,
        w_k, w_k_scale, w_k_scale2,
        w_v, w_v_scale, w_v_scale2,
        qk_dummy, qk_dummy,
        cos, sin, position_ids,
        w_o, w_o_scale, w_o_scale2,
        None, None, out,
        kv_cache, indptr, indices, last_page_len,
        PAGE,
        kv_offset=0,
        attn_output_gate=True,
        apply_qk_norm=False,
        partial_rotary_factor=1.0,
        softmax_scale=float(qk_dummy.shape[-1]) ** -0.5,
        cache_location=cache_location,
    )
    return out


def _dense(x, norm, gate, gate_s, gate_s2, up, up_s, up_s2, down, down_s, down_s2, out):
    return dense_layer.func(
        x, norm,
        gate, gate_s, gate_s2,
        up, up_s, up_s2,
        down, down_s, down_s2,
        out,
    )


def _moe(
    x, norm, valid, scratch,
    route, route_s, route_s2, bias,
    sg, sg_s, sg_s2, su, su_s, su_s2, sd, sd_s, sd_s2,
    eg, eg_s, eg_s2, ed, ed_s, ed_s2,
    out,
):
    return moe_layer.func(
        x.reshape(1, HIDDEN), norm, valid, scratch,
        route, route_s, route_s2, bias,
        sg, sg_s, sg_s2,
        su, su_s, su_s2,
        sd, sd_s, sd_s2,
        eg, eg_s, eg_s2,
        ed, ed_s, ed_s2,
        out.reshape(1, HIDDEN),
    )


def _row(bank, index):
    """Static layer slice of a stacked runtime bank (one leading dimension)."""
    return bank[index : index + 1].reshape(*bank.shape[1:])


def _expert_slice(bank, layer):
    """A MoE layer's slice of one four-group FP4 expert bank input."""
    group = (layer - 1) // DEC_EXPERT_GROUP
    index = (layer - 1) % DEC_EXPERT_GROUP
    return _row(bank[group], index)


@ax.builder(run_mode=RUN_MODE)
def decode_loop28(
    res_in,
    attn_norm,
    w_q, w_q_scale, w_q_scale2,
    w_k, w_k_scale, w_k_scale2,
    w_v, w_v_scale, w_v_scale2,
    w_o, w_o_scale, w_o_scale2,
    qk_dummy,
    cos, sin, position_ids,
    indptr, indices, last_page_len, cache_location,
    valid_tokens, moe_scratch,
    kv0, kv1, kv2, kv3, kv4, kv5, kv6, kv7, kv8, kv9, kv10, kv11, kv12, kv13,
    kv14, kv15, kv16, kv17, kv18, kv19, kv20, kv21, kv22, kv23, kv24, kv25,
    kv26, kv27,
    ffn_norm,
    dense_gate, dense_gate_scale, dense_gate_scale2,
    dense_up, dense_up_scale, dense_up_scale2,
    dense_down, dense_down_scale, dense_down_scale2,
    moe_route, moe_route_scale, moe_route_scale2, moe_correction_bias,
    shared_gate, shared_gate_scale, shared_gate_scale2,
    shared_up, shared_up_scale, shared_up_scale2,
    shared_down, shared_down_scale, shared_down_scale2,
    expert_gate_g0, expert_gate_scale_g0, expert_gate_scale2_g0,
    expert_down_g0, expert_down_scale_g0, expert_down_scale2_g0,
    expert_gate_g1, expert_gate_scale_g1, expert_gate_scale2_g1,
    expert_down_g1, expert_down_scale_g1, expert_down_scale2_g1,
    expert_gate_g2, expert_gate_scale_g2, expert_gate_scale2_g2,
    expert_down_g2, expert_down_scale_g2, expert_down_scale2_g2,
    expert_gate_g3, expert_gate_scale_g3, expert_gate_scale2_g3,
    expert_down_g3, expert_down_scale_g3, expert_down_scale2_g3,
    output_norm, lm_head, lm_head_scale, lm_head_scale2,
    logits, layer_out0, layer_out1, layer_out2, layer_out3, layer_out4,
    layer_out5, layer_out6, layer_out7, layer_out8, layer_out9, layer_out10,
    layer_out11, layer_out12, layer_out13, layer_out14, layer_out15, layer_out16,
    layer_out17, layer_out18, layer_out19, layer_out20, layer_out21, layer_out22,
    layer_out23, layer_out24, layer_out25, layer_out26, layer_out27,
):
    out = [
        layer_out0, layer_out1, layer_out2, layer_out3, layer_out4, layer_out5,
        layer_out6, layer_out7, layer_out8, layer_out9, layer_out10, layer_out11,
        layer_out12, layer_out13, layer_out14, layer_out15, layer_out16,
        layer_out17, layer_out18, layer_out19, layer_out20, layer_out21,
        layer_out22, layer_out23, layer_out24, layer_out25, layer_out26,
        layer_out27,
    ]
    kvs = (
        kv0, kv1, kv2, kv3, kv4, kv5, kv6, kv7, kv8, kv9, kv10, kv11, kv12,
        kv13, kv14, kv15, kv16, kv17, kv18, kv19, kv20, kv21, kv22, kv23,
        kv24, kv25, kv26, kv27,
    )
    gates = (expert_gate_g0, expert_gate_g1, expert_gate_g2, expert_gate_g3)
    gate_scales = (expert_gate_scale_g0, expert_gate_scale_g1,
                   expert_gate_scale_g2, expert_gate_scale_g3)
    gate_scale2s = (expert_gate_scale2_g0, expert_gate_scale2_g1,
                    expert_gate_scale2_g2, expert_gate_scale2_g3)
    downs = (expert_down_g0, expert_down_g1, expert_down_g2, expert_down_g3)
    down_scales = (expert_down_scale_g0, expert_down_scale_g1,
                   expert_down_scale_g2, expert_down_scale_g3)
    down_scale2s = (expert_down_scale2_g0, expert_down_scale2_g1,
                    expert_down_scale2_g2, expert_down_scale2_g3)

    cur = res_in
    for layer in range(28):
        attn = ax.dsl.create_tensor(
            (1, 1, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f"m5_dec_attn_{layer}",
        )
        _attn(
            cur,
            _row(attn_norm, layer),
            _row(w_q, layer), _row(w_q_scale, layer), _row(w_q_scale2, layer),
            _row(w_k, layer), _row(w_k_scale, layer), _row(w_k_scale2, layer),
            _row(w_v, layer), _row(w_v_scale, layer), _row(w_v_scale2, layer),
            _row(w_o, layer), _row(w_o_scale, layer), _row(w_o_scale2, layer),
            qk_dummy,
            cos, sin, position_ids,
            kvs[layer], indptr, indices, last_page_len, cache_location,
            attn,
        )
        axd.pub(attn)
        axd.sub(attn)

        ffn = out[layer]
        if layer == 0:
            _dense(
                attn, _row(ffn_norm, layer),
                _row(dense_gate, 0), _row(dense_gate_scale, 0), _row(dense_gate_scale2, 0),
                _row(dense_up, 0), _row(dense_up_scale, 0), _row(dense_up_scale2, 0),
                _row(dense_down, 0), _row(dense_down_scale, 0), _row(dense_down_scale2, 0),
                ffn,
            )
        else:
            mi = layer - 1
            _moe(
                attn, _row(ffn_norm, layer), valid_tokens, moe_scratch,
                _row(moe_route, mi), _row(moe_route_scale, mi), _row(moe_route_scale2, mi),
                _row(moe_correction_bias, mi),
                _row(shared_gate, mi), _row(shared_gate_scale, mi), _row(shared_gate_scale2, mi),
                _row(shared_up, mi), _row(shared_up_scale, mi), _row(shared_up_scale2, mi),
                _row(shared_down, mi), _row(shared_down_scale, mi), _row(shared_down_scale2, mi),
                _expert_slice(gates, layer),
                _expert_slice(gate_scales, layer),
                _expert_slice(gate_scale2s, layer),
                _expert_slice(downs, layer),
                _expert_slice(down_scales, layer),
                _expert_slice(down_scale2s, layer),
                ffn,
            )
        axd.pub(ffn)
        axd.sub(ffn)
        cur = ffn

    head_layer.func(
        cur, output_norm, lm_head, lm_head_scale, lm_head_scale2, logits,
    )
    return (logits,
            layer_out0, layer_out1, layer_out2, layer_out3, layer_out4,
            layer_out5, layer_out6, layer_out7, layer_out8, layer_out9,
            layer_out10, layer_out11, layer_out12, layer_out13, layer_out14,
            layer_out15, layer_out16, layer_out17, layer_out18, layer_out19,
            layer_out20, layer_out21, layer_out22, layer_out23, layer_out24,
            layer_out25, layer_out26, layer_out27)


@ax.builder(run_mode=RUN_MODE)
def decode_loop28_debug(
    res_in,
    attn_norm,
    w_q, w_q_scale, w_q_scale2,
    w_k, w_k_scale, w_k_scale2,
    w_v, w_v_scale, w_v_scale2,
    w_o, w_o_scale, w_o_scale2,
    qk_dummy,
    cos, sin, position_ids,
    indptr, indices, last_page_len, cache_location,
    valid_tokens, moe_scratch,
    kv0, kv1, kv2, kv3, kv4, kv5, kv6, kv7, kv8, kv9, kv10, kv11, kv12, kv13,
    kv14, kv15, kv16, kv17, kv18, kv19, kv20, kv21, kv22, kv23, kv24, kv25,
    kv26, kv27,
    ffn_norm,
    dense_gate, dense_gate_scale, dense_gate_scale2,
    dense_up, dense_up_scale, dense_up_scale2,
    dense_down, dense_down_scale, dense_down_scale2,
    moe_route, moe_route_scale, moe_route_scale2, moe_correction_bias,
    shared_gate, shared_gate_scale, shared_gate_scale2,
    shared_up, shared_up_scale, shared_up_scale2,
    shared_down, shared_down_scale, shared_down_scale2,
    expert_gate_g0, expert_gate_scale_g0, expert_gate_scale2_g0,
    expert_down_g0, expert_down_scale_g0, expert_down_scale2_g0,
    expert_gate_g1, expert_gate_scale_g1, expert_gate_scale2_g1,
    expert_down_g1, expert_down_scale_g1, expert_down_scale2_g1,
    expert_gate_g2, expert_gate_scale_g2, expert_gate_scale2_g2,
    expert_down_g2, expert_down_scale_g2, expert_down_scale2_g2,
    expert_gate_g3, expert_gate_scale_g3, expert_gate_scale2_g3,
    expert_down_g3, expert_down_scale_g3, expert_down_scale2_g3,
    output_norm, lm_head, lm_head_scale, lm_head_scale2,
    logits, layer_out0, layer_out1, layer_out2, layer_out3, layer_out4,
    layer_out5, layer_out6, layer_out7, layer_out8, layer_out9, layer_out10,
    layer_out11, layer_out12, layer_out13, layer_out14, layer_out15, layer_out16,
    layer_out17, layer_out18, layer_out19, layer_out20, layer_out21, layer_out22,
    layer_out23, layer_out24, layer_out25, layer_out26, layer_out27,
):
    out = [
        layer_out0, layer_out1, layer_out2, layer_out3, layer_out4, layer_out5,
        layer_out6, layer_out7, layer_out8, layer_out9, layer_out10, layer_out11,
        layer_out12, layer_out13, layer_out14, layer_out15, layer_out16,
        layer_out17, layer_out18, layer_out19, layer_out20, layer_out21,
        layer_out22, layer_out23, layer_out24, layer_out25, layer_out26,
        layer_out27,
    ]
    kvs = (
        kv0, kv1, kv2, kv3, kv4, kv5, kv6, kv7, kv8, kv9, kv10, kv11, kv12,
        kv13, kv14, kv15, kv16, kv17, kv18, kv19, kv20, kv21, kv22, kv23,
        kv24, kv25, kv26, kv27,
    )
    gates = (expert_gate_g0, expert_gate_g1, expert_gate_g2, expert_gate_g3)
    gate_scales = (expert_gate_scale_g0, expert_gate_scale_g1,
                   expert_gate_scale_g2, expert_gate_scale_g3)
    gate_scale2s = (expert_gate_scale2_g0, expert_gate_scale2_g1,
                    expert_gate_scale2_g2, expert_gate_scale2_g3)
    downs = (expert_down_g0, expert_down_g1, expert_down_g2, expert_down_g3)
    down_scales = (expert_down_scale_g0, expert_down_scale_g1,
                   expert_down_scale_g2, expert_down_scale_g3)
    down_scale2s = (expert_down_scale2_g0, expert_down_scale2_g1,
                    expert_down_scale2_g2, expert_down_scale2_g3)
    cur = res_in
    for layer in range(28):
        attn = ax.dsl.create_tensor(
            (1, 1, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f"m5_dec_attn_{layer}",
        )
        _attn(
            cur, _row(attn_norm, layer),
            _row(w_q, layer), _row(w_q_scale, layer), _row(w_q_scale2, layer),
            _row(w_k, layer), _row(w_k_scale, layer), _row(w_k_scale2, layer),
            _row(w_v, layer), _row(w_v_scale, layer), _row(w_v_scale2, layer),
            _row(w_o, layer), _row(w_o_scale, layer), _row(w_o_scale2, layer),
            qk_dummy, cos, sin, position_ids,
            kvs[layer], indptr, indices, last_page_len, cache_location,
            attn,
        )
        axd.pub(attn)
        axd.sub(attn)
        ffn = out[layer]
        if layer == 0:
            _dense(
                attn, _row(ffn_norm, layer),
                _row(dense_gate, 0), _row(dense_gate_scale, 0), _row(dense_gate_scale2, 0),
                _row(dense_up, 0), _row(dense_up_scale, 0), _row(dense_up_scale2, 0),
                _row(dense_down, 0), _row(dense_down_scale, 0), _row(dense_down_scale2, 0),
                ffn,
            )
        else:
            mi = layer - 1
            _moe(
                attn, _row(ffn_norm, layer), valid_tokens, moe_scratch,
                _row(moe_route, mi), _row(moe_route_scale, mi), _row(moe_route_scale2, mi),
                _row(moe_correction_bias, mi),
                _row(shared_gate, mi), _row(shared_gate_scale, mi), _row(shared_gate_scale2, mi),
                _row(shared_up, mi), _row(shared_up_scale, mi), _row(shared_up_scale2, mi),
                _row(shared_down, mi), _row(shared_down_scale, mi), _row(shared_down_scale2, mi),
                _expert_slice(gates, layer),
                _expert_slice(gate_scales, layer),
                _expert_slice(gate_scale2s, layer),
                _expert_slice(downs, layer),
                _expert_slice(down_scales, layer),
                _expert_slice(down_scale2s, layer),
                ffn,
            )
        axd.pub(ffn)
        axd.sub(ffn)
        cur = ffn

    head_layer.func(
        cur, output_norm, lm_head, lm_head_scale, lm_head_scale2, logits,
    )
    return (logits,
            layer_out0, layer_out1, layer_out2, layer_out3, layer_out4,
            layer_out5, layer_out6, layer_out7, layer_out8, layer_out9,
            layer_out10, layer_out11, layer_out12, layer_out13, layer_out14,
            layer_out15, layer_out16, layer_out17, layer_out18, layer_out19,
            layer_out20, layer_out21, layer_out22, layer_out23, layer_out24,
            layer_out25, layer_out26, layer_out27)


def cur_or(x):
    """Identity used where a static output copy wants an explicit tensor."""
    return x


@ax.builder(run_mode=RUN_MODE)
def pre_attn_pages(
    res_in,
    attn_norm,
    w_q, w_q_scale, w_q_scale2,
    w_k, w_k_scale, w_k_scale2,
    w_v, w_v_scale, w_v_scale2,
    w_o, w_o_scale, w_o_scale2,
    q_norm_w, k_norm_w,
    cos, sin, position_ids,
    attn_cache,
    cache_locations,
    paging_indptr,
    paging_last,
    indices,
    kv_write_page_offset,
    page_count,
    base_pages,
    res_out,
):
    """One 1..8-page prefill tile for a single layer.

    ``page_count`` also selects the runtime branch.  Case ``n`` contains
    exactly ``n`` statically expanded page bodies, so a short final tile does
    not pay for padded pages.  ``res_in``/``res_out`` hold eight pages.
    ``base_pages`` is the global page of tile page 0.  ``indices`` is the
    identity page table and ``cache_locations[row]`` is ``[row, 0]``.
    """
    core_id = ax.program_id(0)
    core_count = ax.num_programs(0)
    assert core_count == 4
    page_rows = 256
    assert res_in.shape[1] % page_rows == 0
    assert page_count.shape == (1,)
    assert base_pages.shape == (1,)
    assert cache_locations.shape[1] == 2
    assert paging_indptr.shape[1] == 2
    assert paging_last.shape == (cache_locations.shape[0],)

    base = ax.dsl.load(base_pages) if base_pages.memory_type == ax.MemoryType.DDR else base_pages
    selector = ax.dsl.load(page_count) if page_count.memory_type == ax.MemoryType.DDR else page_count

    # The paged-attention body contains its own runtime history Range, so an
    # outer Range is not a leaf and the compiler cannot unroll it.  Keep one
    # kernel but statically expand the page bodies under a dense Switch on the
    # tile's valid page count.  Case n runs only n bodies; pub/sub between
    # adjacent bodies makes page p+1 observe page p's K/V writes.  The host
    # walks the context in <=8-page tiles, so one compiled kernel covers every
    # length and its work is proportional to the pages actually present.
    lanes = 8
    assert res_in.shape[1] >= lanes * page_rows

    def emit_page(step):
        global_page = base + ax.dsl.from_numpy(np.array([step], dtype=np.int32))
        location = ax.dsl.index_select(cache_locations, global_page, dim=0).reshape(2)
        indptr = ax.dsl.index_select(paging_indptr, global_page, dim=0).reshape(2)
        last = ax.dsl.index_select(paging_last, global_page, dim=0)
        x_tile = res_in[:, step * page_rows : (step + 1) * page_rows, :]
        out_tile = res_out[:, step * page_rows : (step + 1) * page_rows, :]
        prefill_paged_kv_kernel.func(
            x_tile, attn_norm,
            w_q, w_q_scale, w_q_scale2,
            w_k, w_k_scale, w_k_scale2,
            w_v, w_v_scale, w_v_scale2,
            q_norm_w, k_norm_w,
            cos, sin, position_ids,
            w_o, w_o_scale, w_o_scale2,
            None, out_tile,
            attn_cache, indptr, indices, last, kv_write_page_offset,
            attn_output_gate=True,
            apply_qk_norm=False,
            partial_rotary_factor=1.0,
            softmax_scale=float(q_norm_w.shape[-1]) ** -0.5,
            cache_location=location,
        )
        axd.pub(attn_cache)

    def tile_case(count):
        def body(out_value):
            for step in range(count):
                if step:
                    axd.sub(attn_cache)
                emit_page(step)
            return (out_value,)

        body.__name__ = f"prefill_tile_{count}"
        return body

    ax.dsl.switch(selector, {n: tile_case(n) for n in range(lanes + 1)}, res_out)
    return res_out
