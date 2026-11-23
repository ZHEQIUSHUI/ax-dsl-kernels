"""Fused MLP compute kernel and allocation-free runtime-tensor entry point."""

import math
import os
import torch
import axnn.dsl as ax
from axnn.dsl import parallel as axd
from axnn.opset import datatype
from h3_text_kernels.config import CORE_NUM, RUN_MODE

_PACKED_FP4_WEIGHT_TYPENAMES = frozenset(("MXFP4_X2", "NVFP4_X2"))


@ax.builder(
    run_mode=RUN_MODE,
    dump_dsl_perf=os.environ.get("DUMP_DSL_PERF", "0") == "1",
)
def mlp_kernel(
    x,
    w_norm,
    w1,
    w_scale1,
    w_scale2_1,
    w2,
    w_scale2,
    w_scale2_2,
    w3,
    w_scale3,
    w_scale2_3,
    w_zp_scale1,
    w_zp_scale2,
    w_zp_scale3,
    input_permutation,
    residual,
    output,
    tile_size,
    w_pqs_down=None,
):
    """Four-core row-parallel MLP.

    Each core owns a contiguous slice of complete token rows and performs the
    full MLP for those rows.  There is intentionally no cross-core reduction,
    shared-OCM publication, or shared scratch tensor, so launch results are a
    pure function of the inputs and do not depend on core scheduling.
    """
    assert ax.num_programs(0) == 4, "this kernel requires four cores"
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)

    w_dtype_name = datatype.DType(w3.dtype).typename
    prefill_fp4 = x.shape[1] > 1 and w_dtype_name in (
        "NVFP4",
        "MXFP4",
        "NVFP4_X2",
        "MXFP4_X2",
    )
    # OC256 x IC768 fills the 96KiB native FP4 weight buffer.
    bc = 256 if prefill_fp4 else 512
    packed_fp4 = w_dtype_name in _PACKED_FP4_WEIGHT_TYPENAMES
    ic_slice_factor = 2 if packed_fp4 else 1
    B, N, De = x.shape
    token_count = B * N
    if token_count % core_num:
        raise ValueError(f"row-parallel MLP requires token count divisible by {core_num}, got {token_count}")
    rows_per_core = token_count // core_num
    row_start = core_id * rows_per_core
    row_stop = row_start + rows_per_core
    x_flat = x.reshape(token_count, De)
    output_flat = output.reshape(token_count, De)
    residual_flat = None if residual is None else residual.reshape(token_count, De)
    Dh, _ = w1.shape
    w3_logical_ic = w3.shape[-1] * ic_slice_factor
    if w3_logical_ic != Dh:
        raise ValueError(f"w3 logical input dim {w3_logical_ic} does not match w1 dim {Dh}")

    x_local = ax.dsl.load(x_flat[slice(row_start, row_stop), :])
    if residual_flat is not None:
        residual_local = ax.dsl.load(residual_flat[slice(row_start, row_stop), :])
        ax.dsl.add(x_local, residual_local, r=x_local)

    # Full-row RMSNorm.  The reduction is entirely local to this core.
    square_sum_local = ax.dsl.sum(
        ax.dsl.mul(x_local, x_local, output_dtype=ax.fp32),
        dim=-1,
        keepdim=True,
        output_dtype=ax.fp32,
    )
    rms = ax.dsl.sqrt(
        ax.dsl.add(
            ax.dsl.div(
                square_sum_local,
                ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=De),
                output_dtype=ax.fp32,
            ),
            ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=1e-6),
            output_dtype=ax.fp32,
        ),
        output_dtype=ax.fp32,
    )
    x_norm_local = ax.dsl.create_tensor(
        (rows_per_core, De),
        ax.bf16,
        ax.MemoryType.OCM,
        name=f"mlp_norm_core{core_id}",
    )
    normalized_local = ax.dsl.div(x_local, rms, output_dtype=ax.fp32)
    ax.dsl.mul(
        normalized_local,
        ax.dsl.load(w_norm),
        r=x_norm_local,
        output_dtype=ax.bf16,
    )
    norm_tile_quant = x_norm_local
    if input_permutation.shape_size > 1:
        norm_tile_quant = ax.dsl.index_select(
            x_norm_local, ax.dsl.load(input_permutation), dim=-1
        )

    w_scale2_1_ocm = ax.dsl.load(w_scale2_1)
    w_scale2_2_ocm = ax.dsl.load(w_scale2_2)
    w_scale2_3_ocm = ax.dsl.load(w_scale2_3)
    local_chunk_count = math.ceil(Dh / bc)
    fc_ic_split = min(De, 768) if prefill_fp4 else ((De // 2) + 511) // 512 * 512

    def load_fc_tile(weight, scale, zp_scale, chunk_id, ic_start, ic_stop):
        local_start = chunk_id * bc
        local_stop = min(local_start + bc, Dh)
        global_slice = slice(local_start, local_stop)
        weight_slice = slice(ic_start // ic_slice_factor, ic_stop // ic_slice_factor)
        weight_tile = ax.dsl.load(weight[global_slice, weight_slice])
        if scale.shape_size > 1:
            scale_block = De // scale.shape[1]
            scale_slice = slice(ic_start // scale_block, (ic_stop + scale_block - 1) // scale_block)
            scale_tile = ax.dsl.load(scale[global_slice, scale_slice])
        else:
            scale_tile = ax.dsl.load(scale)
        if zp_scale.shape_size > 1:
            zp_block = De // zp_scale.shape[1]
            zp_slice = slice(ic_start // zp_block, (ic_stop + zp_block - 1) // zp_block)
            zp_tile = ax.dsl.load(zp_scale[global_slice, zp_slice])
        else:
            zp_tile = None
        return weight_tile, scale_tile, zp_tile

    direct_fc = prefill_fp4 and w_zp_scale1.shape_size == 1 and w_zp_scale2.shape_size == 1
    down_ic_tile = 768 if prefill_fp4 else 512
    output_tile = 512
    if De % output_tile:
        raise ValueError(f"row-parallel MLP output dim {De} must be divisible by {output_tile}")

    # One accumulator per output tile.  Reusing a single OCM accumulator makes
    # the next tile's first matmul race the previous tile's asynchronous store.
    out_accs = []
    for output_start in range(0, De, output_tile):
        out_accs.append((
            output_start,
            ax.dsl.create_tensor(
                (rows_per_core, output_tile),
                ax.bf16,
                ax.MemoryType.OCM,
                name=f"mlp_down_acc_core{core_id}_{output_start}",
            ),
        ))

    # Stream gate/up -> SwiGLU -> down.  Keeping the full [rows, 25600]
    # intermediate live pushes the graph into allocator reuse that is not
    # reliably ordered against asynchronous down-projection weight/store DMA.
    # A 768-wide hidden window is large enough for the native FP4 matmul and
    # keeps every down accumulator resident.
    for down_chunk in range(math.ceil(Dh / down_ic_tile)):
        down_start = down_chunk * down_ic_tile
        down_stop = min(down_start + down_ic_tile, Dh)
        hidden_width = down_stop - down_start
        glu_tile = ax.dsl.create_tensor(
            (rows_per_core, hidden_width),
            ax.bf16,
            ax.MemoryType.OCM,
            name=f"mlp_glu_core{core_id}_{down_start}",
        )
        first_gate_chunk = down_start // bc
        last_gate_chunk = math.ceil(down_stop / bc)
        for chunk_id in range(first_gate_chunk, last_gate_chunk):
            local_start = chunk_id * bc
            local_stop = min(local_start + bc, Dh)
            glu_slice = slice(local_start - down_start, local_stop - down_start)
            hidden_tile = local_stop - local_start
            r1_tile = ax.dsl.create_tensor(
                (rows_per_core, hidden_tile), ax.bf16, ax.MemoryType.OCM,
                name=f"mlp_gate_core{core_id}_{chunk_id}",
            )
            r2_tile = ax.dsl.create_tensor(
                (rows_per_core, hidden_tile), ax.bf16, ax.MemoryType.OCM,
                name=f"mlp_up_core{core_id}_{chunk_id}",
            )
            for ic_start in range(0, De, fc_ic_split):
                ic_stop = min(ic_start + fc_ic_split, De)
                w1_tile, w_scale1_tile, w_zp_scale1_tile = load_fc_tile(
                    w1, w_scale1, w_zp_scale1, chunk_id, ic_start, ic_stop
                )
                w2_tile, w_scale2_tile, w_zp_scale2_tile = load_fc_tile(
                    w2, w_scale2, w_zp_scale2, chunk_id, ic_start, ic_stop
                )
                x_ic = norm_tile_quant[:, slice(ic_start, ic_stop)]
                gate_part = ax.dsl.matmul(
                    x_ic,
                    w1_tile,
                    w_scale=w_scale1_tile,
                    w_scale2=w_scale2_1_ocm,
                    transposed=True,
                    output_dtype=ax.bf16,
                    output_add_assign=direct_fc and ic_start != 0,
                    r=r1_tile if direct_fc or (ic_start == 0 and w_zp_scale1_tile is None) else None,
                )
                up_part = ax.dsl.matmul(
                    x_ic,
                    w2_tile,
                    w_scale=w_scale2_tile,
                    w_scale2=w_scale2_2_ocm,
                    transposed=True,
                    output_dtype=ax.bf16,
                    output_add_assign=direct_fc and ic_start != 0,
                    r=r2_tile if direct_fc or (ic_start == 0 and w_zp_scale2_tile is None) else None,
                )
                if w_zp_scale1_tile is not None:
                    gate_part = ax.dsl.sub(
                        gate_part,
                        _apply_zero_point_compensation(x_ic, w_zp_scale1_tile),
                        output_dtype=ax.bf16,
                        r=r1_tile if ic_start == 0 else None,
                    )
                if w_zp_scale2_tile is not None:
                    up_part = ax.dsl.sub(
                        up_part,
                        _apply_zero_point_compensation(x_ic, w_zp_scale2_tile),
                        output_dtype=ax.bf16,
                        r=r2_tile if ic_start == 0 else None,
                    )
                if not direct_fc and ic_start != 0:
                    ax.dsl.move(gate_part, r=r1_tile, op="add")
                    ax.dsl.move(up_part, r=r2_tile, op="add")
            ax.dsl.mul(
                ax.dsl.silu(r1_tile),
                r2_tile,
                r=glu_tile[:, glu_slice],
                output_dtype=ax.bf16,
            )

        glu_for_down = glu_tile
        if w_pqs_down is not None:
            pqs_tile = ax.dsl.load(w_pqs_down[slice(down_start, down_stop)])
            glu_for_down = ax.dsl.mul(
                glu_tile,
                ax.dsl.cast(pqs_tile, dtype=ax.bf16),
                output_dtype=ax.bf16,
            )
        for output_start, out_acc in out_accs:
            output_slice = slice(output_start, output_start + output_tile)
            w3_ic_slice = slice(down_start // ic_slice_factor, down_stop // ic_slice_factor)
            w3_tile = ax.dsl.load(w3[output_slice, w3_ic_slice])
            if w_scale3.shape_size > 1:
                scale_block_k = Dh // w_scale3.shape[1]
                scale_start = down_start // scale_block_k
                scale_end = (down_stop + scale_block_k - 1) // scale_block_k
                w_scale3_tile = ax.dsl.load(w_scale3[output_slice, slice(scale_start, scale_end)])
            else:
                w_scale3_tile = ax.dsl.load(w_scale3)
            if w_zp_scale3.shape_size > 1:
                zp_block_k = Dh // w_zp_scale3.shape[1]
                zp_start = down_start // zp_block_k
                zp_end = (down_stop + zp_block_k - 1) // zp_block_k
                w_zp_scale3_tile = ax.dsl.load(w_zp_scale3[output_slice, slice(zp_start, zp_end)])
            else:
                w_zp_scale3_tile = None
            first_chunk = down_chunk == 0
            add_assign = not first_chunk and w_zp_scale3_tile is None
            down_tile = ax.dsl.matmul(
                glu_for_down,
                w3_tile,
                w_scale=w_scale3_tile,
                w_scale2=w_scale2_3_ocm,
                transposed=True,
                output_dtype=ax.bf16,
                output_add_assign=add_assign,
                r=out_acc if (add_assign or (first_chunk and w_zp_scale3_tile is None)) else None,
            )
            if w_zp_scale3_tile is not None:
                down_tile = ax.dsl.sub(
                    down_tile,
                    _apply_zero_point_compensation(glu_for_down, w_zp_scale3_tile),
                    output_dtype=ax.bf16,
                    r=out_acc if first_chunk else None,
                )
            if not first_chunk and w_zp_scale3_tile is not None:
                ax.dsl.move(down_tile, r=out_acc, op="add")

    for output_start, out_acc in out_accs:
        output_slice = slice(output_start, output_start + output_tile)
        out_total = ax.dsl.add(out_acc, x_local[:, output_slice], output_dtype=ax.bf16)
        ax.dsl.store(
            r=output_flat[slice(row_start, row_stop), output_slice],
            x=out_total,
        )

    return output


def _apply_zero_point_compensation(x_tile, w_zp_scale_tile):
    num_groups = w_zp_scale_tile.shape[1]
    if x_tile.shape[1] % num_groups != 0:
        raise ValueError(f"input dim {x_tile.shape[1]} is not divisible by zeropoint groups {num_groups}")

    group_size = x_tile.shape[1] // num_groups
    # sum: reshape result [x_tile.shape[0], num_groups, group_size]/x_tile.dtype -> [x_tile.shape[0],
    # num_groups]/x_tile.dtype.
    x_group_sum = ax.dsl.sum(
        x_tile.reshape(x_tile.shape[0], num_groups, group_size),
        dim=-1,
        output_dtype=x_tile.dtype,
    )
    # matmul: x_group_sum [x_tile.shape[0], num_groups]/x_tile.dtype, w_zp_scale_tile
    # w_zp_scale_tile.shape/w_zp_scale_tile.dtype -> matmul([x_tile.shape[0], num_groups],
    # w_zp_scale_tile.shape)/FP32.
    return ax.dsl.matmul(
        x_group_sum,
        w_zp_scale_tile,
        transposed=True,
        output_dtype=ax.fp32,
    )


MLP_WEIGHT_NAMES = (
    "w_norm",
    "w1",
    "w_scale1",
    "w_scale2_1",
    "w2",
    "w_scale2",
    "w_scale2_2",
    "w3",
    "w_scale3",
    "w_scale2_3",
    "w_zp_scale1",
    "w_zp_scale2",
    "w_zp_scale3",
    "input_permutation",
)


def mlp(inputs, output, core_num=CORE_NUM):
    """Launch complete token blocks using caller-owned runtime tensors.

    Inputs carry x, residual (or None), and the named MLP_WEIGHT_NAMES tensors.
    The kernel computes z = x + residual (or x), then MLP(RMSNorm(z)) + z.
    An already merged stream is passed as x with residual=None.
    Projection scales have shape [output_channels, groups], including unit scales.
    An optional ``inputs.w_pqs_down`` (``[intermediate]`` fp32, or None)
    multiplies the SwiGLU output before the down projection — the AWQ
    pre-quant scale carried by comfy nvfp4-awq checkpoints.
    Weight normalization, device transfer and block preparation belong to SGLang.
    """
    if not isinstance(core_num, int) or core_num < 1:
        raise ValueError(f"core_num must be positive, got {core_num}")
    x = inputs.x
    if x.shape[1] != 1 and x.shape[1] % 128:
        raise ValueError("MLP requires decode rows or complete 128-token tiles")
    if output is None or output.shape != x.shape:
        raise ValueError("MLP output must match the complete input block")
    weights = [getattr(inputs, name) for name in MLP_WEIGHT_NAMES]
    for name, value in zip(MLP_WEIGHT_NAMES, weights):
        if not isinstance(value, torch.Tensor) or value.device != x.device:
            raise TypeError(f"{name} must be a runtime tensor on {x.device}")
    w_pqs_down = inputs.w_pqs_down
    if w_pqs_down is not None and (
        not isinstance(w_pqs_down, torch.Tensor)
        or w_pqs_down.device != x.device
        or w_pqs_down.shape != (inputs.w1.shape[0],)
    ):
        raise TypeError("w_pqs_down must be a runtime tensor shaped [intermediate]")
    token_tile = 256 if x.shape[1] > 1 and inputs.w1.dtype == torch.float4_e2m1fn_x2 else 128
    args = (
        x,
        *weights,
        inputs.residual,
        output,
        [min(x.shape[0] * x.shape[1], token_tile)],
    )
    mlp_kernel[core_num, core_num](*args, w_pqs_down=w_pqs_down)
    return output
