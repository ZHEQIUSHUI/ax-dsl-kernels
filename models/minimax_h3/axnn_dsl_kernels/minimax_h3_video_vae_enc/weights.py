# SPDX-License-Identifier: Apache-2.0
"""Checkpoint -> baked kernel weights for the MiniMax H3 MF video encoder.

The released fp16 checkpoint uses sglang 3D naming; the kernel ABI is the
vendored 2D tree (the same remap the torch recipe uses):

* every ``k_t=3`` causal temporal conv becomes ONE 2D conv over the
  channel-stacked taps — ``[O, I, 3, kh, kw]`` -> ``cat(W[:, :, 0..2],
  dim=1)`` -> ``[O, 3I, kh, kw]`` (matches the kernel's window stack
  ``cat(x[t-2], x[t-1], x[t])`` along input channels);
* ``k_t=1`` convs (``nin_shortcut``, ``quant_conv``) project their single tap
  -> ``[O, I, kh, kw]``;
* GroupNorm affine params pass through (FP32).

Conv weights AND biases are baked BF16 (the conv-engine contract); norms stay
FP32.  ``bake`` runs host-side from the safetensors checkpoint; ``save``/``load``
move the baked arrays as one npz so boards never touch the checkpoint.
"""
from __future__ import annotations

import numpy as np

from .workload import CONV_DTYPE
from .workload import VIDEO_NUM_RES_BLOCKS
from .workload import level_has_downsample
from .workload import level_has_shortcut
from .workload import mids
from .workload import weight_plan


def _conv_weight(name: str, value) -> np.ndarray:
    """[O, I, kt, kh, kw] checkpoint kernel -> stacked-tap 2D kernel."""
    value = np.asarray(value)
    if value.ndim != 5:
        raise ValueError(f"{name}: expected 5D checkpoint conv, got {value.shape}")
    oc, ic, kt, kh, kw = value.shape
    if kt == 3:
        return np.ascontiguousarray(np.concatenate([value[:, :, 0], value[:, :, 1], value[:, :, 2]], axis=1))
    if kt == 1:
        return np.ascontiguousarray(value[:, :, 0])
    raise ValueError(f"{name}: unexpected temporal kernel {value.shape}")


def expected_shapes():
    """{plan key: (weight_shape, bias_shape)} for validation."""
    channel = mids()
    block_in = [channel[0]] + channel[:-1]
    shapes: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {"conv_in": ((channel[0], 9, 3, 3), (channel[0],))}
    for level in range(len(channel)):
        for block in range(VIDEO_NUM_RES_BLOCKS):
            cin = block_in[level] if block == 0 else channel[level]
            cout = channel[level]
            prefix = f"l{level}b{block}"
            shapes[f"{prefix}.n1"] = ((cin,), (cin,))  # norm1 normalizes the block input
            shapes[f"{prefix}.c1"] = ((cout, 3 * cin, 3, 3), (cout,))
            shapes[f"{prefix}.n2"] = ((cout,), (cout,))
            shapes[f"{prefix}.c2"] = ((cout, 3 * cout, 3, 3), (cout,))
            if level_has_shortcut(level, block):
                shapes[f"{prefix}.sc"] = ((cout, cin, 1, 1), (cout,))
        if level_has_downsample(level):
            shapes[f"l{level}.down"] = ((channel[level], 3 * channel[level], 3, 3), (channel[level],))
    shapes["norm_out"] = ((channel[-1],), (channel[-1],))
    shapes["conv_out"] = ((48, 3 * channel[-1], 3, 3), (48,))
    shapes["quant"] = ((48, 48, 1, 1), (48,))
    return shapes


def bake_from_state_dict(raw: dict) -> dict[str, np.ndarray]:
    """Remap a sglang-3D state dict (torch tensors or numpy arrays) to the
    kernel ABI.  Keys not under ``encoder.``/``quant_conv.`` are ignored
    (decoder-side weights live in the same file)."""
    channel = mids()
    block_in = [channel[0]] + channel[:-1]
    want = expected_shapes()
    out: dict[str, np.ndarray] = {}
    for key, value in raw.items():
        if key.startswith("encoder."):
            name = key[len("encoder.") :]
        elif key.startswith("quant_conv."):
            name = "quant." + key[len("quant_conv.") :]
        else:
            continue
        if not name.endswith(".weight"):
            continue  # biases are pulled by their weight key
        target, kind = _resolve(name, block_in, channel)
        if kind == "conv":
            weight = _conv_weight(key, value)
            if tuple(weight.shape) != want[target][0]:
                raise ValueError(f"{key}: baked shape {weight.shape} != plan {want[target][0]}")
            out[f"{target}.w"] = np.ascontiguousarray(weight.astype(CONV_DTYPE))
            bias = np.asarray(raw[key[: -len(".weight")] + ".bias"]).reshape(-1)
            out[f"{target}.b"] = np.ascontiguousarray(bias.astype(CONV_DTYPE))
        else:
            arr = np.asarray(value).reshape(-1)
            if arr.shape != want[target][0]:
                raise ValueError(f"{key}: norm shape {arr.shape} != plan {want[target][0]}")
            out[f"{target}.w"] = np.ascontiguousarray(arr.astype(np.float32))
            bias = np.asarray(raw[key[: -len(".weight")] + ".bias"]).reshape(-1)
            out[f"{target}.b"] = np.ascontiguousarray(bias.astype(np.float32))

    missing = [k2 for k in want for k2 in (f"{k}.w", f"{k}.b") if k2 not in out]
    if missing:
        raise RuntimeError(f"baked weights missing: {missing[:8]}")
    return out


def _resolve(name: str, block_in, channel) -> tuple[str | None, str]:
    """sglang encoder-submodule name -> (plan key, kind)."""
    if name == "conv_in.weight":
        return "conv_in", "conv"
    if name == "norm_out.weight":
        return "norm_out", "norm"
    if name == "conv_out.weight":
        return "conv_out", "conv"
    if name == "quant.weight":
        return "quant", "conv"
    parts = name.split(".")
    if parts[0] == "down":
        # down.{level}.block.{i}... or down.{level}.downsample...
        level = int(parts[1])
        if parts[2] == "block":
            return _resolve_block(level, int(parts[3]), ".".join(parts[4:]), block_in, channel)
        if parts[2] == "downsample" and ".".join(parts[3:]) == "conv.weight":
            return f"l{level}.down", "conv"
        raise ValueError(f"unexpected encoder.down key .{name}")
    raise ValueError(f"unexpected encoder key .{name}")


def _resolve_block(level: int, block: int, rest: str, block_in, channel) -> tuple[str, str]:
    prefix = f"l{level}b{block}"
    if rest.startswith("norm1.weight"):
        return f"{prefix}.n1", "norm"
    if rest.startswith("norm2.weight"):
        return f"{prefix}.n2", "norm"
    if rest.startswith("conv1.conv.weight") or rest.startswith("conv1.weight"):
        return f"{prefix}.c1", "conv"
    if rest.startswith("conv2.conv.weight") or rest.startswith("conv2.weight"):
        return f"{prefix}.c2", "conv"
    if rest.startswith("nin_shortcut.weight"):
        return f"{prefix}.sc", "conv"
    raise ValueError(f"unexpected res-block key .{rest}")


def bake(checkpoint: str) -> dict[str, np.ndarray]:
    """Load the released safetensors checkpoint and bake the kernel weights."""
    from safetensors import safe_open

    raw: dict[str, np.ndarray] = {}
    with safe_open(checkpoint, framework="numpy") as f:
        for key in f.keys():
            raw[key] = f.get_tensor(key)
    return bake_from_state_dict(raw)


def save(weights: dict[str, np.ndarray], path) -> None:
    np.savez(path, **weights)


def load(path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def ordered_arrays(weights: dict[str, np.ndarray]) -> list[np.ndarray]:
    """The weight dict flattened in builder-parameter order."""
    arrays: list[np.ndarray] = []
    for key, _kind in weight_plan():
        arrays += [weights[f"{key}.w"], weights[f"{key}.b"]]
    return arrays


# The kernel builder's parameter names, generated from the same plan so the
# signature and the runner stay in lockstep.
PARAM_NAMES = [f"{key}.{part}" for key, _kind in weight_plan() for part in ("w", "b")]
