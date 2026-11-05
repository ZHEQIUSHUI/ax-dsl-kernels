"""Pack Qwen3.5-35B-A3B GGUF blk.40 into the sgl MTP kernel's layouts.

The MTP block is the same GQA attention + 256-expert MoE as the target's
phase-3 layers, with nextn.eh_proj / enorm / hnorm / shared_head_norm around
it.  Projections are read from the GGUF tensor (Q8_0 attention / shared expert,
MXFP4 routed experts), dequantized to FP32 and requantized to the kernels'
NVFP4 layout (E2M1 pairs, one E4M3 scale per 16 inputs, one FP32 scale2 per
quantized part) exactly as the adapter's load path does.

GGUF stores tensors in ggml order [in, out, ...]; dequantize() returns
[out, in] (and [experts, out, in]) which is the kernel's weight-row layout.
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from sgl_kernel_axera.quantization import quantize_nvfp4  # noqa: E402

H = 2048
D = 256
ROT = 64
EXPERTS = 256
TOPK = 8
FF = 512
CTX = 16384
GGUF = os.environ.get("GGUF", "/data/junda/work/qsmall/sgl35/mxfp4_moe.gguf")
PREFIX = "blk.40."


def _reader(path=GGUF):
    import gguf
    from gguf import GGUFReader

    return gguf, GGUFReader(path)


class _Tensors:
    def __init__(self, path=GGUF):
        self.gguf, self.reader = _reader(path)
        self.by = {t.name: t for t in self.reader.tensors}

    def raw(self, name):
        return self.by[PREFIX + name]

    def f32(self, name):
        t = self.raw(name)
        if t.tensor_type.name == "F32":
            return np.asarray(t.data, dtype=np.float64).astype(np.float32).reshape(tuple(int(x) for x in reversed(t.shape)))
        d = self.gguf.quants.dequantize(t.data, t.tensor_type)
        return np.asarray(d, dtype=np.float32).reshape(tuple(int(x) for x in reversed(t.shape)))

    def experts(self, name):
        """[E, out, in] FP32 (dequantized per expert to bound host memory)."""
        t = self.raw(name)
        out = np.empty((t.shape[2], t.shape[1], t.shape[0]), dtype=np.float32)
        per = int(np.prod(t.data.shape[1:]))
        flat = t.data.reshape(int(t.shape[2]), per)
        for e in range(int(t.shape[2])):
            out[e] = self.gguf.quants.dequantize(flat[e], t.tensor_type).reshape(out.shape[1:])
        return out


def one_plus(w):
    return (1.0 + np.asarray(w, dtype=np.float32)).astype(np.float32)


def rope_cache(ctx=CTX, theta=10_000_000.0, rot=ROT):
    inv = theta ** (-np.arange(0, rot, 2, dtype=np.float64) / rot)
    ang = np.arange(ctx, dtype=np.float64)[:, None] * inv[None, :]
    return np.concatenate([np.cos(ang), np.sin(ang)], axis=-1).astype(np.float32)


def _nv(w):
    q, s, s2 = quantize_nvfp4(torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)))
    return q, s, s2


def _nv_parts(w, parts):
    """Quantize an [out, in] matrix in `parts` row blocks, each with its own scale2."""
    qs, ss, s2s = [], [], []
    step = w.shape[0] // parts
    for i in range(parts):
        q, s, s2 = _nv(w[i * step:(i + 1) * step])
        qs.append(q); ss.append(s); s2s.append(s2)
    return torch.cat(qs, 0), torch.cat(ss, 0), torch.cat(s2s, 0)


def _mxfp4_blocks(src):
    """GGUF block_mxfp4 rows [rows, blocks * 17] -> kernel codes [rows, K/2] and E8M0 [rows, K/32]."""
    rows, width = src.shape
    nb = width // 17
    assert nb * 17 == width
    blocks = src.reshape(rows, nb, 17)
    codes = np.empty((rows, nb, 16), dtype=np.uint8)
    low, high = blocks[:, :, 1::2], blocks[:, :, 2::2]
    codes[:, :, 0:8] = (low & 15) | ((high & 15) << 4)
    codes[:, :, 8:16] = (low >> 4) | (high & 0xF0)
    return codes.reshape(rows, nb * 16), blocks[:, :, 0].copy()


def pack_tensors(path=GGUF):
    """The kernel's runtime tensors.  Values are real; build-only callers may
    replace them with zero tensors of the same shapes/dtypes."""
    t = _Tensors(path)
    w = {}
    # The GGUF converter already folded the Gemma norm's +1 into every
    # "norm.weight" (Qwen3.5 stores the delta in the HF checkpoint), exactly as
    # the target layers' banks use the GGUF values as they are.
    w["w_enorm"] = torch.from_numpy(t.f32("nextn.enorm.weight")).bfloat16()
    w["w_hnorm"] = torch.from_numpy(t.f32("nextn.hnorm.weight")).bfloat16()
    w["w_attn_norm"] = torch.from_numpy(t.f32("attn_norm.weight")).bfloat16()
    w["w_moe_input_norm_w"] = torch.from_numpy(t.f32("post_attention_norm.weight")).bfloat16()
    w["w_shared_head_norm"] = torch.from_numpy(t.f32("nextn.shared_head_norm.weight")).bfloat16()
    # The target's phase-3 bank folds the attention scale into the q norm.
    w["w_attn_q_norm"] = torch.from_numpy(t.f32("attn_q_norm.weight") * D ** -0.5)
    w["w_attn_k_norm"] = torch.from_numpy(t.f32("attn_k_norm.weight")).bfloat16()
    w["w_attn_cos_sin_cache"] = torch.from_numpy(rope_cache())

    def nv(name):
        q, s, s2 = _nv(t.f32(name))
        return q, s, s2

    for short, gg in (("eh", "nextn.eh_proj.weight"), ("q", "attn_q.weight"), ("k", "attn_k.weight"),
                      ("v", "attn_v.weight"), ("o", "attn_output.weight")):
        q, s, s2 = nv(gg)
        w[f"w_{short}"] = q
        w[f"w_scale_{short}"] = s
        w[f"w_scale2_{short}"] = s2

    w["w_route"] = torch.from_numpy(t.f32("ffn_gate_inp.weight").reshape(EXPERTS, H)).bfloat16()
    w["w_scale_route"] = torch.ones(EXPERTS, 1)
    w["w_scale2_route"] = torch.ones(1)
    w["w_shared_expert_gate"] = torch.from_numpy(t.f32("ffn_gate_inp_shexp.weight").reshape(H, 1)).bfloat16()
    for short, gg in (("gate", "ffn_gate_shexp.weight"), ("up", "ffn_up_shexp.weight"),
                      ("down", "ffn_down_shexp.weight")):
        q, s, s2 = nv(gg)
        w[f"w_shared_expert_mlp_{short}"] = q
        w[f"w_scale_shared_expert_mlp_{short}"] = s
        w[f"w_scale2_shared_expert_mlp_{short}"] = s2

    gate_t, up_t, down_t = (t.raw("ffn_gate_exps.weight"), t.raw("ffn_up_exps.weight"),
                            t.raw("ffn_down_exps.weight"))
    qg = np.empty((EXPERTS, 2 * FF, H // 2), dtype=np.uint8)
    sg = np.empty((EXPERTS, 2 * FF, H // 32), dtype=np.uint8)
    s2g = np.empty((EXPERTS, 2), dtype=np.float32)
    qd = np.empty((EXPERTS, H, FF // 2), dtype=np.uint8)
    sd = np.empty((EXPERTS, H, FF // 32), dtype=np.uint8)
    s2d = np.empty((EXPERTS,), dtype=np.float32)
    for e in range(EXPERTS):
        # Fused gate-up: rows 0:512 gate, 512:1024 up; MXFP4 keeps its source scales.
        for j, src in enumerate((gate_t.data[e], up_t.data[e])):
            q, s = _mxfp4_blocks(np.asarray(src, dtype=np.uint8))
            qg[e, j * FF:(j + 1) * FF] = q
            sg[e, j * FF:(j + 1) * FF] = s
            s2g[e, j] = 1.0
        q, s = _mxfp4_blocks(np.asarray(down_t.data[e], dtype=np.uint8))
        qd[e] = q
        sd[e] = s
        s2d[e] = 1.0
        if (e + 1) % 64 == 0:
            print(f"mtp experts {e + 1}/{EXPERTS}", flush=True)
    w.update(w_gate=torch.from_numpy(qg).view(torch.float4_e2m1fn_x2),
             w_scale_gate=torch.from_numpy(sg).view(torch.float8_e8m0fnu),
             w_scale2_gate=torch.from_numpy(s2g),
             w_down=torch.from_numpy(qd).view(torch.float4_e2m1fn_x2),
             w_scale_down=torch.from_numpy(sd).view(torch.float8_e8m0fnu),
             w_scale2_down=torch.from_numpy(s2d))
    w.update(top_k=TOPK, num_experts=EXPERTS, norm_topk_prob=True)
    for short in ("q", "k", "v", "o"):
        w[f"w_zeropoint_{short}"] = torch.zeros(1, dtype=torch.float32)
    return w


def zero_tensors(path=GGUF):
    """Same-shape zero tensors: a compile build needs only the IO metadata."""
    real = pack_tensors(path)
    out = {}
    for k, v in real.items():
        if torch.is_tensor(v):
            if v.dtype in (torch.float4_e2m1fn_x2,):
                out[k] = torch.zeros(v.shape, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
            else:
                out[k] = torch.zeros_like(v)
        else:
            out[k] = v
    return out


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "out_mtp35_pack"
    os.makedirs(out, exist_ok=True)
    w = pack_tensors()
    man = {}
    for k, v in w.items():
        if not torch.is_tensor(v):
            continue
        raw = v.contiguous().view(torch.uint8).reshape(-1) if v.dtype != torch.uint8 else v.contiguous().reshape(-1)
        man[k] = {"shape": list(v.shape), "dtype": str(v.dtype), "bytes": int(raw.numel())}
        raw.numpy().tofile(os.path.join(out, k + ".bin"))
    import json
    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    print("wrote", out, sum(m["bytes"] for m in man.values()) / 2**20, "MiB")
