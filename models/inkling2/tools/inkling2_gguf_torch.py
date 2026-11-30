"""Load Inkling-2-Mini GGUF tensors as CRUN-ready torch runtime inputs."""
from __future__ import annotations

import os, sys
import numpy as np
import torch

ROOT = "/data/junda/work/qsmall/inkling"
sys.path.insert(0, os.path.join(ROOT, "llama", "gguf-py"))
sys.path.insert(0, os.path.join(ROOT, "llama", "tools", "axera"))
import gguf  # noqa: E402
from inkling2_nvfp4_pack import unpack_rows  # noqa: E402


class GGUFWeights:
    def __init__(self, path=os.path.join(ROOT, "gguf", "inkling2-mini-nvfp4.gguf")):
        self.r = gguf.GGUFReader(path)
        self.by_name = {t.name: t for t in self.r.tensors}
        self._cache = {}

    def names(self):
        return sorted(self.by_name)

    def meta(self, name):
        t = self.by_name[name]
        return [int(x) for x in t.shape], t.tensor_type.name

    def get(self, name, as_f32=False):
        key = (name, as_f32)
        if key in self._cache:
            return self._cache[key]
        t = self.by_name[name]
        typ = t.tensor_type.name
        shape = [int(x) for x in t.shape]
        raw = np.asarray(t.data).view(np.uint8).reshape(-1)
        if typ == "NVFP4":
            from axnn.dsl.util import np2torch
            from axnn.opset import datatype
            K, N = shape[0], shape[1]
            E = shape[2] if len(shape) == 3 else 1
            rowbytes = K // 64 * 36
            codes, scales = unpack_rows(raw.reshape(E * N, rowbytes), E * N, K)
            codes = codes.reshape(E, N, K)
            scales = scales.reshape(E, N, K // 16)
            # NP2Torch keeps one fp4 code per byte; the DSL widens the last dim.
            qt = np2torch(codes.view(datatype.nvfp4))
            st = np2torch(scales.view(datatype.fp8_e4m3))
            if E == 1:
                qt, st = qt[0], st[0]
            out = (qt, st)
        elif typ == "BF16":
            u = raw.view("<u2").astype(np.uint32)
            # GGUFReader exposes the raw payload in the original torch row-major
            # orientation. `shape` is the reversed ggml (ne0-fastest) shape.
            f = (u << 16).view(np.float32).reshape(t.data.shape)
            out = torch.from_numpy(f.copy()).to(torch.bfloat16)
        elif typ == "F32":
            out = torch.from_numpy(raw.view("<f4").copy()).reshape(t.data.shape)
        else:
            raise ValueError((name, typ, shape))
        if as_f32 and isinstance(out, torch.Tensor):
            out = out.float()
        self._cache[key] = out
        return out

    def dense(self, name):
        return self.get(name)

    def quantized(self, name):
        w, s = self.get(name)
        s2 = self.get(name.replace(".weight", ".scale")).reshape(-1).float()
        return w, s, s2

    def quantized_experts(self, name):
        w, s = self.get(name)
        side = name.replace(".weight", ".scale").replace("ffn_gate_up_exps.scale", "ffn_up_exps.scale")
        s2 = self.get(side).reshape(-1).float()
        return w, s, s2
