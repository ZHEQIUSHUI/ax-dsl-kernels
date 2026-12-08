import json
import os
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import numpy as np
import torch

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from axnn.dsl.ctx import ctx
from ax_kernels.utils import silu_mul
from ax_kernels.utils import linear
from axnn.opset import datatype


BATCH_SIZE = 1
CORE_NUM = 4
MX_GROUP_SIZE = 32
RMS_NORM_EPS = 1e-6
FP32_ACTIVATION_SEQUENCE_TILE = 8

MODEL_SHAPES = {
    "9b": (4096, 12288),
    "27b": (5120, 17408),
    "minicpm15b": (2048, 8192),
}
HIDDEN_SIZE, INTERMEDIATE_SIZE = MODEL_SHAPES["27b"]
SUPPORTED_SEQUENCE_LENGTHS = (1, 128, 256)
SUPPORTED_WEIGHT_DTYPES = (
    datatype.mxfp8_e4m3,
    datatype.mxfp8_e5m2,
    datatype.mxfp4,
)

_WEIGHT_BITS = {
    "MXFP8_E4M3": 8,
    "MXFP8_E5M2": 8,
    "MXFP4": 4,
}
_PEAK_FLOPS_PER_CYCLE = {
    "MXFP8_E4M3": 65536,
    "MXFP8_E5M2": 65536,
    "MXFP4": 131072,
}
_DDR_BYTES_PER_CYCLE = CORE_NUM * 2 * 32


def mx_scale_slice(
    scale: np.ndarray,
    output_slice: slice,
    input_slice: slice,
    weight_shape: Tuple[int, int],
) -> np.ndarray:
    """Slice an MX shared-scale matrix alongside an ``[OC, IC]`` weight."""
    output_channels, input_channels = weight_shape
    if input_channels % MX_GROUP_SIZE != 0:
        raise ValueError(f"MX input channels must be divisible by {MX_GROUP_SIZE}")
    expected_shape = (output_channels, input_channels // MX_GROUP_SIZE)
    if scale.shape != expected_shape:
        raise ValueError(f"MX scale shape must be {expected_shape}, got {scale.shape}")
    if scale.dtype != np.uint8:
        raise ValueError(f"MX E8M0 scale dtype must be uint8, got {scale.dtype}")

    output_start, output_stop, output_step = output_slice.indices(output_channels)
    input_start, input_stop, input_step = input_slice.indices(input_channels)
    if output_step != 1 or input_step != 1:
        raise ValueError("MX weight slices must be contiguous")
    if input_start % MX_GROUP_SIZE != 0 or input_stop % MX_GROUP_SIZE != 0:
        raise ValueError(f"MX input-channel slices must align to {MX_GROUP_SIZE}")

    return scale[
        output_start:output_stop,
        input_start // MX_GROUP_SIZE : input_stop // MX_GROUP_SIZE,
    ]


def _dtype_name(weight_dtype: Union[str, np.dtype, datatype.DType]) -> str:
    if isinstance(weight_dtype, str):
        return weight_dtype.upper()
    return datatype.DType(weight_dtype).typename


def algorithm_macs(
    sequence_length: int,
    hidden_size: int = HIDDEN_SIZE,
    intermediate_size: int = INTERMEDIATE_SIZE,
) -> int:
    """Return gate, up, and down projection MACs for one batch."""
    _validate_sequence_length(sequence_length)
    _validate_model_shape(hidden_size, intermediate_size)
    return 3 * sequence_length * hidden_size * intermediate_size


def algorithm_flops(
    sequence_length: int,
    hidden_size: int = HIDDEN_SIZE,
    intermediate_size: int = INTERMEDIATE_SIZE,
) -> int:
    """Return projection FLOPs, counting one MAC as two FLOPs."""
    return 2 * algorithm_macs(sequence_length, hidden_size, intermediate_size)


def algorithm_bytes(
    sequence_length: int,
    weight_dtype: Union[str, np.dtype, datatype.DType],
    hidden_size: int = HIDDEN_SIZE,
    intermediate_size: int = INTERMEDIATE_SIZE,
) -> int:
    """Return unique model bytes for weights, MX scales, norm, input, and output."""
    _validate_sequence_length(sequence_length)
    _validate_model_shape(hidden_size, intermediate_size)
    dtype_name = _dtype_name(weight_dtype)
    if dtype_name not in _WEIGHT_BITS:
        raise ValueError(f"unsupported weight dtype: {dtype_name}")

    projection_elements = 3 * hidden_size * intermediate_size
    weight_bytes = projection_elements * _WEIGHT_BITS[dtype_name] // 8
    scale_bytes = projection_elements // MX_GROUP_SIZE
    norm_bytes = hidden_size * 2
    io_bytes = 2 * sequence_length * hidden_size * 2
    return weight_bytes + scale_bytes + norm_bytes + io_bytes


def read_simulator_cycles(trace_path: Union[str, Path]) -> int:
    """Read simulator cycles from a Chrome trace whose timestamps are in microseconds."""
    trace = json.loads(Path(trace_path).read_text())
    events = trace.get("traceEvents", trace) if isinstance(trace, dict) else trace
    ends_us = [
        float(event["ts"]) + float(event.get("dur", 0))
        for event in events
        if event.get("ph") in {"B", "E", "X", "i", "I"} and "ts" in event
    ]
    if not ends_us:
        raise ValueError(f"simulator trace contains no timestamped events: {trace_path}")
    return int(round(max(ends_us) * 1000))


def collect_performance_metrics(
    build_context_path: Union[str, Path],
    simulator_trace_path: Union[str, Path],
    sequence_length: int,
    weight_dtype: Union[str, np.dtype, datatype.DType],
    hidden_size: int = HIDDEN_SIZE,
    intermediate_size: int = INTERMEDIATE_SIZE,
) -> Dict[str, Any]:
    """Collect scheduler/simulator cycles and simulator-cycle-based MBU/MFU."""
    model_name = _validate_model_shape(hidden_size, intermediate_size)
    dtype_name = _dtype_name(weight_dtype)
    if dtype_name not in _PEAK_FLOPS_PER_CYCLE:
        raise ValueError(f"unsupported weight dtype: {dtype_name}")

    build_context = json.loads(Path(build_context_path).read_text())
    graph_info = build_context["npu_graph_info"]
    simulator_cycles = read_simulator_cycles(simulator_trace_path)
    macs = algorithm_macs(sequence_length, hidden_size, intermediate_size)
    flops = algorithm_flops(sequence_length, hidden_size, intermediate_size)
    unique_bytes = algorithm_bytes(
        sequence_length,
        dtype_name,
        hidden_size,
        intermediate_size,
    )

    return {
        "model": model_name,
        "sequence_length": sequence_length,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "weight_dtype": dtype_name,
        "algorithm_macs": macs,
        "algorithm_flops": flops,
        "algorithm_bytes": unique_bytes,
        "scheduler_cycles": int(graph_info["estimated_cycles"]),
        "simulator_cycles": simulator_cycles,
        "observed_ddr_read_bytes": int(graph_info["ddr_read_bytes"]),
        "observed_ddr_write_bytes": int(graph_info["ddr_write_bytes"]),
        "peak_flops_per_cycle": _PEAK_FLOPS_PER_CYCLE[dtype_name],
        "peak_ddr_bytes_per_cycle": _DDR_BYTES_PER_CYCLE,
        "mfu": flops / (simulator_cycles * _PEAK_FLOPS_PER_CYCLE[dtype_name]),
        "mbu": unique_bytes / (simulator_cycles * _DDR_BYTES_PER_CYCLE),
    }


def write_performance_metrics(
    metrics_path: Union[str, Path],
    build_context_path: Union[str, Path],
    simulator_trace_path: Union[str, Path],
    sequence_length: int,
    weight_dtype: Union[str, np.dtype, datatype.DType],
    hidden_size: int = HIDDEN_SIZE,
    intermediate_size: int = INTERMEDIATE_SIZE,
) -> Dict[str, Any]:
    """Collect metrics and write them as stable, machine-readable JSON."""
    metrics = collect_performance_metrics(
        build_context_path,
        simulator_trace_path,
        sequence_length,
        weight_dtype,
        hidden_size,
        intermediate_size,
    )
    Path(metrics_path).write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    return metrics


def _validate_sequence_length(sequence_length: int) -> None:
    if sequence_length not in SUPPORTED_SEQUENCE_LENGTHS:
        raise ValueError(f"sequence length must be one of {SUPPORTED_SEQUENCE_LENGTHS}, got {sequence_length}")


def _validate_model_shape(hidden_size: int, intermediate_size: int) -> str:
    for model_name, shape in MODEL_SHAPES.items():
        if shape == (hidden_size, intermediate_size):
            return model_name
    raise ValueError(
        f"unsupported hidden/intermediate shape: {(hidden_size, intermediate_size)}; "
        f"expected one of {tuple(MODEL_SHAPES.values())}"
    )


def _validate_kernel_inputs(
    x,
    norm_weight,
    w_gate: np.ndarray,
    w_scale_gate: np.ndarray,
    w_up: np.ndarray,
    w_scale_up: np.ndarray,
    w_down: np.ndarray,
    w_scale_down: np.ndarray,
    output,
) -> None:
    hidden_size = x.shape[-1]
    intermediate_size = w_gate.shape[0]
    _validate_model_shape(hidden_size, intermediate_size)
    expected_x_shape = (BATCH_SIZE, x.shape[1], hidden_size)
    _validate_sequence_length(x.shape[1])
    if x.shape != expected_x_shape:
        raise ValueError(f"x shape must be {expected_x_shape}, got {x.shape}")
    if output.shape != x.shape:
        raise ValueError(f"output shape must match x, got {output.shape} and {x.shape}")
    if norm_weight.shape != (hidden_size,):
        raise ValueError(f"norm_weight shape must be ({hidden_size},), got {norm_weight.shape}")
    if x.dtype != datatype.bf16 or norm_weight.dtype != datatype.bf16 or output.dtype != datatype.bf16:
        raise ValueError("x, norm_weight, and output must use BF16")

    expected_weight_shapes = {
        "w_gate": (intermediate_size, hidden_size),
        "w_up": (intermediate_size, hidden_size),
        "w_down": (hidden_size, intermediate_size),
    }
    weights = {
        "w_gate": w_gate,
        "w_up": w_up,
        "w_down": w_down,
    }
    dtype_names = {_dtype_name(weight.dtype) for weight in weights.values()}
    if len(dtype_names) != 1:
        raise ValueError(f"projection weights must use one dtype, got {sorted(dtype_names)}")
    dtype_name = dtype_names.pop()
    if dtype_name not in _WEIGHT_BITS:
        raise ValueError(f"unsupported weight dtype: {dtype_name}")

    for name, weight in weights.items():
        if weight.shape != expected_weight_shapes[name]:
            raise ValueError(f"{name} shape must be {expected_weight_shapes[name]}, got {weight.shape}")

    mx_scale_slice(
        w_scale_gate,
        slice(0, intermediate_size),
        slice(0, hidden_size),
        w_gate.shape,
    )
    mx_scale_slice(
        w_scale_up,
        slice(0, intermediate_size),
        slice(0, hidden_size),
        w_up.shape,
    )
    mx_scale_slice(
        w_scale_down,
        slice(0, hidden_size),
        slice(0, intermediate_size),
        w_down.shape,
    )


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    enable_cache=False,
    dump_dsl_perf=os.environ.get("DUMP_DSL_PERF", "0") == "1",
)
def qwen3_5_dense_mlp_kernel(
    x,
    norm_weight,
    w_gate,
    w_scale_gate,
    w_up,
    w_scale_up,
    w_down,
    w_scale_down,
    output,
    raw_norm_weight=False,
):
    """Run the official supported Qwen3.5 dense MLP equation on four NPU cores."""
    _validate_kernel_inputs(
        x,
        norm_weight,
        w_gate,
        w_scale_gate,
        w_up,
        w_scale_up,
        w_down,
        w_scale_down,
        output,
    )

    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    if core_num != CORE_NUM:
        raise ValueError(f"kernel requires {CORE_NUM} cores, got {core_num}")

    hidden_size = x.shape[-1]
    intermediate_size = w_gate.shape[0]
    hidden_per_core = hidden_size // CORE_NUM
    intermediate_per_core = intermediate_size // CORE_NUM
    hidden_slice = slice(core_id * hidden_per_core, (core_id + 1) * hidden_per_core)
    intermediate_slice = slice(
        core_id * intermediate_per_core,
        (core_id + 1) * intermediate_per_core,
    )
    all_hidden = slice(0, hidden_size)

    # Input and output IO are both partitioned over hidden_size.
    if x.memory_type == ax.MemoryType.DDR:
        x_local = ax.dsl.load(x[:, :, hidden_slice])
    else:
        x_local = ax.dsl.create_tensor((x.shape[0], x.shape[1], hidden_per_core), x.dtype)
        ax.dsl.move(x[:, :, hidden_slice], r=x_local)
    norm_weight_local = ax.dsl.load(norm_weight[hidden_slice])

    # The consuming operation controls result precision; casting x first does
    # not improve this square and only records an extra conversion.
    square = ax.dsl.mul(x_local, x_local, output_dtype=ax.fp32)
    square_sum_local = ax.dsl.sum(
        square,
        dim=-1,
        keepdim=True,
        output_dtype=ax.fp32,
    )
    square_sum_shared = ax.dsl.create_tensor(
        square_sum_local.shape,
        ax.fp32,
        ax.MemoryType.SHARED_OCM,
        name="rms_square_sum_shared",
    )

    # Serialize NMC writers because all four cores reduce into the same SHOCM tensor.
    for owner in range(CORE_NUM):
        if core_id == owner:
            if owner == 0:
                ax.dsl.move(square_sum_local, r=square_sum_shared)
            else:
                ax.dsl.move(square_sum_local, r=square_sum_shared, op="add")
        axd.pub(square_sum_shared)
        axd.sub(square_sum_shared)

    hidden_size_fp32 = ax.dsl.full(
        shape=(1,),
        dtype=ax.fp32,
        fill_value=hidden_size,
    )
    eps_fp32 = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=RMS_NORM_EPS)
    variance = ax.dsl.div(
        square_sum_shared,
        hidden_size_fp32,
        output_dtype=ax.fp32,
    )
    variance = ax.dsl.add(variance, eps_fp32, output_dtype=ax.fp32)
    rms = ax.dsl.sqrt(variance, output_dtype=ax.fp32)

    # Preserve the official RMSNorm -> FC order without folding RMS into the
    # projection. Input casts are unnecessary because each consumer declares
    # the required result dtype.
    one_fp32 = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=1)
    if raw_norm_weight:
        norm_scale = norm_weight_local
    else:
        norm_scale = ax.dsl.add(norm_weight_local, one_fp32, output_dtype=ax.fp32)
    normalized_x = ax.dsl.div(x_local, rms, output_dtype=ax.fp32)
    x_norm_shared = ax.dsl.create_tensor(
        x.shape,
        ax.bf16,
        ax.MemoryType.SHARED_OCM,
        name="x_norm_shared",
    )
    ax.dsl.mul(
        normalized_x,
        norm_scale,
        output_dtype=ax.bf16,
        r=x_norm_shared[:, :, hidden_slice],
    )
    axd.pub(x_norm_shared)
    axd.sub(x_norm_shared)

    gate_scale = mx_scale_slice(
        w_scale_gate,
        intermediate_slice,
        all_hidden,
        w_gate.shape,
    )
    # Stream bounded weight tiles instead of loading a whole model projection.
    gate = linear(
        x_norm_shared,
        w_gate[intermediate_slice, :],
        gate_scale,
        "mlp_gate",
        output_dtype=ax.bf16,
        oc_tile_size=128,
    )
    up_scale = mx_scale_slice(
        w_scale_up,
        intermediate_slice,
        all_hidden,
        w_up.shape,
    )
    up = linear(
        x_norm_shared,
        w_up[intermediate_slice, :],
        up_scale,
        "mlp_up",
        output_dtype=ax.bf16,
        oc_tile_size=128,
    )

    # Keep SiLU in FP32, tiled so Gate, Up, and the FP32 temporary fit
    # together for 27B prefill-256.
    for sequence_start in range(0, x.shape[1], FP32_ACTIVATION_SEQUENCE_TILE):
        sequence_stop = min(
            sequence_start + FP32_ACTIVATION_SEQUENCE_TILE,
            x.shape[1],
        )
        sequence_slice = slice(sequence_start, sequence_stop)
        gate_slice = gate[:, sequence_slice, :]
        up_slice = up[:, sequence_slice, :]

        silu_mul(
            gate_slice,
            up_slice,
            activation_output_dtype=ax.fp32,
            r=gate_slice,
        )

    down_shared = ax.dsl.create_tensor(
        x.shape,
        ax.bf16,
        ax.MemoryType.SHARED_OCM,
        name="down_shared",
    )

    # Rotate output banks so each step has one writer per hidden shard.
    for step in range(CORE_NUM):
        hidden_owner = (core_id + step) % CORE_NUM
        down_hidden_slice = slice(
            hidden_owner * hidden_per_core,
            (hidden_owner + 1) * hidden_per_core,
        )
        down_scale = mx_scale_slice(
            w_scale_down,
            down_hidden_slice,
            intermediate_slice,
            w_down.shape,
        )
        partial_down = linear(
            gate,
            w_down[down_hidden_slice, intermediate_slice],
            down_scale,
            f"mlp_down_{step}",
            output_dtype=ax.bf16,
            oc_tile_size=128,
        )
        if step == 0:
            ax.dsl.move(partial_down, r=down_shared[:, :, down_hidden_slice])
        else:
            ax.dsl.move(
                partial_down,
                r=down_shared[:, :, down_hidden_slice],
                op="add",
            )
        axd.pub(down_shared)
        axd.sub(down_shared)

    output_local = ax.dsl.add(
        x_local,
        down_shared[:, :, hidden_slice],
        output_dtype=ax.bf16,
    )
    ax.dsl.store(output_local, r=output[:, :, hidden_slice])
    return output


def qwen3_5_dense_mlp(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    w_gate: np.ndarray,
    w_scale_gate: np.ndarray,
    w_up: np.ndarray,
    w_scale_up: np.ndarray,
    w_down: np.ndarray,
    w_scale_down: np.ndarray,
    output: torch.Tensor,
    raw_norm_weight: bool = False,
) -> torch.Tensor:
    """Launch a supported-shape four-core Qwen3.5 dense MLP kernel."""
    # ``ax.init`` no longer pins a process-wide core count; the launch grid
    # below alone selects the four-core program shape.
    ax.init(chip_num=1, core_num=CORE_NUM)

    qwen3_5_dense_mlp_kernel[CORE_NUM](
        x,
        norm_weight,
        w_gate,
        w_scale_gate,
        w_up,
        w_scale_up,
        w_down,
        w_scale_down,
        output,
        raw_norm_weight=raw_norm_weight,
    )
    return output
