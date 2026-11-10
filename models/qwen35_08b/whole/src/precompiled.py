"""Run an already-compiled axmodel in the AX8860 CRUN simulator.

The DSL builder only executes the model it just compiled.  For a release-vs-merge comparison we need to execute the
old kernel files as they ship.  A compiled axmodel carries the assembled binary in its ``npu_0_dot_neu`` initializer,
which is exactly what ``Builder.get_cache`` deserializes; this module does the same and feeds named numpy inputs to
``simulate_dynamic_assembled``.
"""
from __future__ import annotations

import numpy as np
import onnx
import torch
from onnx import TensorProto, numpy_helper

from axnn.backend import BACKEND, get_backend
from axnn.backend.base import SimulateOption, simulate_dynamic_assembled
from axnn.dsl import util as axutil
from axnn.yamain.command.build import TargetPlatform
from axnn.yamain.common.util import get_full_env

_TORCH = {
    TensorProto.FLOAT: torch.float32,
    TensorProto.BFLOAT16: torch.bfloat16,
    TensorProto.FLOAT16: torch.float16,
    TensorProto.INT32: torch.int32,
    TensorProto.INT64: torch.int64,
    TensorProto.UINT8: torch.uint8,
    TensorProto.FLOAT8E4M3FN: torch.float8_e4m3fn,
    TensorProto.FLOAT8E5M2: torch.float8_e5m2,
    TensorProto.FLOAT8E8M0: torch.float8_e8m0fnu,
    TensorProto.FLOAT4E2M1: torch.float4_e2m1fn_x2,
}


def _specs(graph):
    ins = [(v.name, [int(d.dim_value) for d in v.type.tensor_type.shape.dim], v.type.tensor_type.elem_type)
           for v in graph.input]
    outs = [(v.name, [int(d.dim_value) for d in v.type.tensor_type.shape.dim], v.type.tensor_type.elem_type)
            for v in graph.output]
    return ins, outs


def load(path):
    m = onnx.load(path, load_external_data=False)
    if all(i.name != "npu_0_dot_neu" for i in m.graph.initializer):
        raise ValueError(f"{path}: not a compiled axmodel (no npu_0_dot_neu)")
    neu = next(i for i in m.graph.initializer if i.name == "npu_0_dot_neu")
    be = get_backend(BACKEND.AX8860)
    asm = be.deserialize(numpy_helper.to_array(neu).tobytes())
    return m, be, asm


def run(path, feed, verbose=True):
    """feed: name -> torch tensor or numpy array.  Returns name -> torch tensor (inputs with the output dtypes)."""
    m, be, asm = load(path)
    ins, outs = _specs(m.graph)
    in_data = {}
    for name, shape, et in ins:
        if name not in feed:
            raise KeyError(f"{path}: missing input {name} {shape}")
        t = feed[name]
        if isinstance(t, np.ndarray):
            t = torch.from_numpy(t)
        if t.dtype in (torch.float4_e2m1fn_x2, torch.float8_e8m0fnu):
            # torch's numpy() rejects non-contiguous 4-bit / E8M0 tensors; a copy keeps the packed bits.
            t = t.contiguous()
        in_data[name] = axutil.torch2np(t)
    out_data = {}
    out_torch = {}
    for name, shape, et in outs:
        t = torch.zeros(shape, dtype=_TORCH[et])
        out_torch[name] = t
        out_data[name] = axutil.torch2np(t)
    opt = SimulateOption(env=get_full_env(TargetPlatform.AX8860))
    simulate_dynamic_assembled(be, asm, in_data, out_data, opt)
    # copy simulator results back into torch tensors with the declared dtypes
    out = {}
    for name, shape, et in outs:
        t = out_torch[name]
        src = out_data[name]
        axutil.np2torch(src, t)
        out[name] = t
        if verbose:
            v = t.float().flatten()
            print(f"  {name}: shape {tuple(t.shape)} dtype {t.dtype} finite={bool(torch.isfinite(v).all())}")
    return out
