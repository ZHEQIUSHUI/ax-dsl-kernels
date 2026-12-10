# SPDX-License-Identifier: Apache-2.0
"""PyTorch FP32 reference for the Sol-H3-VAE decoder kernels.

Independent re-implementation of ``NonCausalViT3DDecoder`` (block-major rows,
local 16x16-token x 5-latent windows with Swin-style odd-layer shift, 5 global
rows per block attending their whole block, window-local rope ids, per-block
finalization with a 3-frame trim), written from the module's documented
semantics rather than its code. Used by the kernel tests as the numeric
oracle; per-block weights share the stock runner ABI.
"""
import math

import torch

WINDOW = 16
BLOCK = 5
TIME_SHIFT = 2
FRAMES_TO_TRIM = 3
NUM_GLOBAL = 5


def _spans(n, shift, size):
    return [
        (max(i * size - shift, 0), min((i + 1) * size - shift, n))
        for i in range(-(-(n + shift) // size))
        if min((i + 1) * size - shift, n) > max(i * size - shift, 0)
    ]


def _rmsnorm_affine(x, weight, eps=1e-5):
    x32 = x.float()
    denom = torch.sqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return (x32 / denom * weight.float()).to(x.dtype)


def _rmsnorm_nonaffine(x, eps=1e-5):
    x32 = x.float()
    denom = torch.sqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return (x32 / denom).to(x.dtype)


def _apply_rope(x, cos, sin, rotary_dim=48):
    """NeoX split-half rope on a [S, D] head slice; cos/sin compact [S, D/2]."""
    half = rotary_dim // 2
    cos_full = torch.cat([cos, cos], dim=-1).float()
    sin_full = torch.cat([sin, sin], dim=-1).float()
    xf = x.float()
    rot = torch.cat([-xf[:, half:rotary_dim], xf[:, :half]], dim=-1)
    out = xf.clone()
    out[:, :rotary_dim] = xf[:, :rotary_dim] * cos_full + rot * sin_full
    return out.to(x.dtype)


def _shift_ids(T, H, W, s, st):
    """Window-local axis ids in [-1, 1] for one shift, in (t, y, x) voxel order."""
    axes = [
        ((torch.arange(n, dtype=torch.float32) + o) % m + 0.5) / m * 2 - 1
        for n, o, m in ((T, st, BLOCK), (H, s, WINDOW), (W, s, WINDOW))
    ]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def _rope_pair(ids, dtype=torch.float16):
    inv_freq = 1.0 / (100.0 ** torch.arange(0, 1, 1.0 / 8, dtype=torch.float32))
    angles = (2.0 * math.pi * ids[:, :, None] * inv_freq).reshape(-1, 24)
    return torch.cos(angles).to(dtype), torch.sin(angles).to(dtype)


def _attend(q, k, v, scale=0.125):
    """Full softmax attention; q [W, H, D], k/v [K, H, D] fp32 -> [W, H*D]."""
    heads, head_dim = q.shape[1], q.shape[2]
    out = torch.zeros(q.shape[0], heads * head_dim)
    for h in range(heads):
        scores = (q[:, h, :] @ k[:, h, :].T) * scale
        probs = torch.softmax(scores, dim=-1)
        out[:, h * head_dim : (h + 1) * head_dim] = probs @ v[:, h, :]
    return out


# ---------------------------------------------------------------------------
# ConvRot INT8 helpers (mirror the ComfyUI int8_tensorwise/convrot contract
# and the NPU kernels in int8_ops.py: fp16 rotation -> fp32 absmax over the
# rotated row -> round-half-to-even int8 codes -> exact product -> fp32
# epilogue -> one fp16 round).
# ---------------------------------------------------------------------------
_ROT_GROUP = 256
_HADAMARD = None


def hadamard(group=_ROT_GROUP):
    global _HADAMARD
    if _HADAMARD is None:
        h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)
        h = h4
        size = 4
        while size < group:
            h = torch.kron(h, h4)
            size *= 4
        _HADAMARD = h / (group**0.5)
    return _HADAMARD


def quantize_convrot_weight(weight, group=_ROT_GROUP):
    """Offline ConvRot quantization of one [N, K] FP weight -> (int8, [N,1] scale)."""
    out_f, in_f = weight.shape
    rotated = (weight.float().reshape(out_f, in_f // group, group) @ hadamard(group)).reshape(out_f, in_f)
    scale = rotated.abs().amax(dim=1, keepdim=True) / 127.0
    codes = torch.round(rotated / scale).clamp(-128, 127).to(torch.int8)
    return codes, scale


def quantize_mxfp8_weight(weight, group=32, limit=448.0):
    """MXFP8 weight-only quantization of one [N, K] FP weight.

    OCP MX scheme matching the matmul engine's E8M0 contract: one
    power-of-two scale per ``group`` input channels whose exponent pegs the
    group maximum inside the E4M3 range, codes clamped to +-448. Returns
    ``(codes FP8_E4M3, E8M0 scale bytes [N, K/group] as float8_e8m0fnu,
    FP32 dequantized reconstruction)`` — the reference oracle computes with
    the dequant view, isolating kernel numerics from the deterministic
    host-side quantization error.
    """
    out_f, in_f = weight.shape
    values = weight.float().reshape(out_f, in_f // group, group)
    amax = values.abs().amax(dim=-1, keepdim=True)
    exponent = torch.clamp(torch.floor(torch.log2(amax + 1e-30)) - 8, -127, 127)
    scale = torch.exp2(exponent)
    codes = (values / scale).clamp(-limit, limit).to(torch.float8_e4m3fn).reshape(out_f, in_f)
    dequant = (codes.float().reshape(out_f, in_f // group, group) * scale).reshape(out_f, in_f)
    scale_bytes = torch.clamp(exponent + 127, 0, 255).to(torch.uint8).reshape(out_f, in_f // group)
    return codes, scale_bytes.view(torch.float8_e8m0fnu), dequant


def _quant_tokens(xr, width):
    """Per-token dynamic quantization of one [M, width] rotated FP matrix."""
    am = xr.abs().amax(dim=1, keepdim=True)
    scale = (am / 127.0).clamp_min(1e-30)
    codes = torch.round(xr / scale).clamp(-128, 127)
    return codes, scale


def int8_linear_ref(x, codes, scale, bias, group=_ROT_GROUP):
    """NPU int8-linear contract for one [M, K] fp16 input tile."""
    m, k = x.shape
    xr = (x.float().reshape(m, k // group, group) @ hadamard(group)).to(torch.float16).float().reshape(m, k)
    q, s = _quant_tokens(xr, k)
    acc = q @ codes.float().T
    y = acc * s * scale.float().reshape(1, -1)
    if bias is not None:
        y = y + bias.float().reshape(1, -1)
    return y.to(torch.float16)


def int8_ffn_ref(x, w1_codes, w1_scale, w1_bias, w2_codes, w2_scale, w2_bias, chunk=512, group=_ROT_GROUP):
    """NPU int8-FFN contract: per-chunk w2 activation quantization, fp32 partials."""
    inner = w1_codes.shape[0] // 2
    gate = int8_linear_ref(x, w1_codes[:inner], w1_scale[:inner], w1_bias[:inner], group)
    up = int8_linear_ref(x, w1_codes[inner:], w1_scale[inner:], w1_bias[inner:], group)
    activated = (torch.nn.functional.silu(gate.float()) * up.float()).to(torch.float16)
    acc = 0.0
    for c0 in range(0, inner, chunk):
        c1 = min(c0 + chunk, inner)
        part = activated[:, c0:c1].float().reshape(x.shape[0], (c1 - c0) // group, group)
        xr = (part @ hadamard(group)).to(torch.float16).float().reshape(x.shape[0], c1 - c0)
        q, s = _quant_tokens(xr, c1 - c0)
        acc = acc + q @ w2_codes[:, c0:c1].float().T * s
    y = acc * w2_scale.float().reshape(1, -1) + w2_bias.float().reshape(1, -1)
    return y.to(torch.float16)


def reference_sol_decode(z, head_weights, blocks, quantized_blocks=None):
    """[1, 24, T, H, W] latents -> [1, 3, F, 16H, 16W] FP16 pixels, FP32 math.

    ``head_weights`` / ``blocks`` use the stock runner ABI (post_quant_weight,
    embed_weight, register_tokens, norm/proj_out, per-block qkv/out/w1/w2 +
    norms/scales). Frames: each block keeps ``4*n_lat - 3`` frames.
    ``quantized_blocks`` (optional, one entry per block) swaps the four GEMMs
    to the ConvRot int8 contract (``quantize_block`` ABI from the tests):
    fp16 rotation, per-token dynamic quantization, exact codes product, FP32
    epilogue, one FP16 round.
    """
    _, C, T, H, W = z.shape
    HW = H * W
    tb, S = BLOCK, NUM_GLOBAL
    nb = -(-T // tb)
    starts = [min(b * tb, T) * HW + b * S for b in range(nb + 1)]

    # residual stream in block-major rows (tokens then 5 global rows)
    voxels = z[0].permute(1, 2, 3, 0).reshape(-1, C).float()
    token_rows = torch.tensor(
        [
            starts[b] + (tt - b * tb) * HW + yx
            for b in range(nb)
            for tt in range(b * tb, min((b + 1) * tb, T))
            for yx in range(HW)
        ]
    )
    token_src = torch.tensor(
        [tt * HW + yx for b in range(nb) for tt in range(b * tb, min((b + 1) * tb, T)) for yx in range(HW)]
    )
    x = torch.zeros(starts[-1], 2048)
    projected = (
        voxels[token_src] @ head_weights["post_quant_weight"].float().T + head_weights["post_quant_bias"].float()
    )
    embedded = projected @ head_weights["embed_weight"].float().T + head_weights["embed_bias"].float()
    x[token_rows] = embedded.to(torch.float16).float()
    register = head_weights["register_tokens"].float()
    for b in range(nb):
        g0 = starts[b + 1] - S
        x[g0 : g0 + 4] = register  # the 5th global row stays zero
    x = x.to(torch.float16)

    # per-shift window lists + schedule
    shifts = []
    for s, st in ((0, 0), (WINDOW // 2, TIME_SHIFT)):
        ids_grid = _shift_ids(T, H, W, s, st)
        ids = torch.zeros(starts[-1], 3)
        ids[token_rows] = ids_grid[token_src]
        cos, sin = _rope_pair(ids, dtype=torch.float32)
        windows_at, done_at = [[] for _ in range(nb)], [0] * nb
        for t_lo, t_hi in _spans(T, st, tb):
            step = (t_hi - 1) // tb
            gk = torch.tensor(
                [starts[c + 1] - S + j for c in sorted({t_lo // tb, step}) for j in range(S)], dtype=torch.long
            )
            for y_lo, y_hi in _spans(H, s, WINDOW):
                for x_lo, x_hi in _spans(W, s, WINDOW):
                    rows = torch.tensor(
                        [
                            starts[tt // tb] + (tt - (tt // tb) * tb) * HW + y * W + xx
                            for tt in range(t_lo, t_hi)
                            for y in range(y_lo, y_hi)
                            for xx in range(x_lo, x_hi)
                        ],
                        dtype=torch.long,
                    )
                    windows_at[step].append((rows, torch.cat([rows, gk])))
            for c in sorted({t_lo // tb, step}):
                done_at[c] = max(done_at[c], step)
        blocks_at = [[c for c in range(nb) if done_at[c] == b] for b in range(nb)]
        shifts.append((cos, sin, windows_at, blocks_at))

    eps = 1e-5
    scale = 0.125
    heads, head_dim = 32, 64
    for layer_index, weights in enumerate(blocks):
        cos, sin, windows_at, blocks_at = shifts[layer_index % 2]
        qkv_w = weights["qkv_weight"].float()
        qkv_b = weights["qkv_bias"].float()
        quant = None if quantized_blocks is None else quantized_blocks[layer_index]
        q = torch.zeros(starts[-1], heads, head_dim)
        k = torch.zeros_like(q)
        v = torch.zeros_like(q)
        for b in range(nb):
            r0, r1 = starts[b], starts[b + 1]
            normed = _rmsnorm_affine(x[r0:r1], weights["norm1_weight"], eps)
            if quant is None:
                qkv = normed.float() @ qkv_w.T + qkv_b
                qkv = qkv.to(torch.float16)
            else:
                qkv = int8_linear_ref(normed, quant["qkv"]["q"], quant["qkv"]["scale1d"], quant["qkv"]["bias"])
            for h in range(heads):
                base = h * 3 * head_dim
                q_h = _apply_rope(_rmsnorm_nonaffine(qkv[:, base : base + head_dim], eps), cos[r0:r1], sin[r0:r1])
                k_h = _apply_rope(
                    _rmsnorm_nonaffine(qkv[:, base + head_dim : base + 2 * head_dim], eps), cos[r0:r1], sin[r0:r1]
                )
                q[r0:r1, h, :] = q_h.float()
                k[r0:r1, h, :] = k_h.float()
                v[r0:r1, h, :] = qkv[:, base + 2 * head_dim : base + 3 * head_dim].float()
        attn_out = torch.zeros_like(x).float()
        for b in range(nb):
            r0, r1 = starts[b], starts[b + 1]
            for rows, kv in windows_at[b]:
                attn_out[rows] = _attend(q[rows], k[kv], v[kv], scale)
            gk = torch.arange(r0, r1)
            attn_out[r1 - S : r1] = _attend(q[r1 - S : r1], k[gk], v[gk], scale)
            for c in blocks_at[b]:
                c0, c1 = starts[c], starts[c + 1]
                if quant is None:
                    projected = attn_out[c0:c1].to(torch.float16).float() @ weights["out_weight"].float().T
                    projected = (projected + weights["out_bias"].float()).to(torch.float16)
                else:
                    projected = int8_linear_ref(
                        attn_out[c0:c1].to(torch.float16),
                        quant["out"]["q"],
                        quant["out"]["scale1d"],
                        quant["out"]["bias"],
                    ).float()
                h2 = (x[c0:c1].float() + projected.float() * weights["scale1"].float()).to(torch.float16)
                normed2 = _rmsnorm_affine(h2, weights["norm2_weight"], eps)
                if quant is None:
                    w1 = weights["w1_weight"].float()
                    b1 = weights["w1_bias"].float()
                    inner = w1.shape[0] // 2
                    gate = normed2.float() @ w1[:inner].T + b1[:inner]
                    up = normed2.float() @ w1[inner:].T + b1[inner:]
                    activated = torch.nn.functional.silu(gate) * up
                    ff_out = activated @ weights["w2_weight"].float().T + weights["w2_bias"].float()
                    ff_out = ff_out.to(torch.float16)
                else:
                    ff_out = int8_ffn_ref(
                        normed2,
                        quant["w1"]["q"],
                        quant["w1"]["scale1d"],
                        quant["w1"]["bias"],
                        quant["w2"]["q"],
                        quant["w2"]["scale1d"],
                        quant["w2"]["bias"],
                    ).float()
                x[c0:c1] = (h2.float() + ff_out.float() * weights["scale2"].float()).to(torch.float16)

    out = torch.zeros(1, 3, 4 * T - 3 * nb, H * 16, W * 16, dtype=torch.float16)
    f0 = 0
    for b in range(nb):
        r0, r1 = starts[b], starts[b + 1]
        n_lat = (r1 - r0 - S) // HW
        normed = torch.nn.functional.layer_norm(
            x[r0 : r1 - S].float(), (2048,), head_weights["norm_weight"].float(), head_weights["norm_bias"].float(), eps
        )
        patch = (normed @ head_weights["proj_weight"].float().T + head_weights["proj_bias"].float()).to(torch.float16)
        pixels = (
            patch.reshape(n_lat, H, W, 3, 4, 16, 16).permute(3, 0, 4, 1, 5, 2, 6).reshape(3, n_lat * 4, H * 16, W * 16)
        )
        frames = n_lat * 4 - FRAMES_TO_TRIM
        out[0, :, f0 : f0 + frames] = pixels[:, FRAMES_TO_TRIM:]
        f0 += frames
    return out
