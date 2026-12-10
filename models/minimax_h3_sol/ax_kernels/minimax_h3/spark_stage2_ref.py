"""Deterministic FP32 mathematical references for Sol-H3-Spark Stage 2 models.

These standalone PyTorch CPU/FP32 references reproduce the exact numerical
contracts of the Sol-H3-Spark Stage 2 models without requiring external
dependencies or GPU runtimes:

* M0 shared primitives: PixelNorm, GroupNorm (with optional AdaLN modulation),
  affine-free LayerNorm, Conv3D with replicate/reflect padding, separable
  trilinear x2 spatial upsampling, 2x2 pixel-unshuffle, 3D DepthToSpace;
* M1 Model 2: H3-to-LTX temporal/spatial alignment and ``H3ToLTXConvAdapter``;
* M1 Model 1: H3 x2 ``LatentResizer3D`` (including author ``D(model(N(x)))``
  and temporal chunking with linear overlap blending).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

H3_CLIP_LENGTH = 17
H3_TEMPORAL_COMPRESSION = 4
H3_TOKEN_DROP = 3
LTX_TEMPORAL_COMPRESSION = 8

H3_LATENTS_MEAN = (
    0.858090341091156,
    -0.9606591463088989,
    1.0661640167236328,
    -0.5090325474739075,
    -0.2727581858634949,
    -1.3675414323806763,
    -0.2553254961967468,
    -0.26907554268836975,
    -0.5376840829849243,
    -0.0464097298681736,
    0.6657370328903198,
    0.19690127670764923,
    -0.5460608005523682,
    -0.4035342037677765,
    -0.23683024942874908,
    0.25928452610969543,
    -0.30133944749832153,
    0.211341992020607,
    -1.1206848621368408,
    0.3581933379173279,
    -0.04225143790245056,
    0.2604829967021942,
    0.22864092886447906,
    0.7056031823158264,
)

H3_LATENTS_STD = (
    1.2223774194717407,
    1.2767263650894165,
    1.6831774711608887,
    1.7549455165863037,
    1.5636216402053833,
    2.194143533706665,
    0.9653137922286987,
    1.0569885969161987,
    0.841948926448822,
    0.7729952931404114,
    1.8955937623977661,
    0.946841835975647,
    0.7996809482574463,
    0.4498890042304993,
    0.7197399735450745,
    0.6936293244361877,
    2.961095094680786,
    2.7694199085235596,
    3.0496184825897217,
    2.1088054180145264,
    3.276226282119751,
    3.1627357006073,
    2.2816812992095947,
    2.6127843856811523,
)


def ndhwc_to_ncdhw(x: torch.Tensor) -> torch.Tensor:
    return x.permute(0, 4, 1, 2, 3).contiguous()


def ncdhw_to_ndhwc(x: torch.Tensor) -> torch.Tensor:
    return x.permute(0, 2, 3, 4, 1).contiguous()


def pixelnorm_ndhwc_ref(x: torch.Tensor, *, eps: float = 1e-6, apply_silu: bool = False) -> torch.Tensor:
    xf = x.float()
    out = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    if apply_silu:
        out = F.silu(out)
    return out.to(x.dtype)


def layernorm_no_affine_ref(x: torch.Tensor, *, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    out = F.layer_norm(xf, (xf.shape[-1],), weight=None, bias=None, eps=eps)
    return out.to(x.dtype)


def groupnorm_ndhwc_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    num_groups: int,
    eps: float = 1e-5,
    apply_silu: bool = False,
    mod_scale: torch.Tensor | None = None,
    mod_shift: torch.Tensor | None = None,
) -> torch.Tensor:
    is_5d = x.ndim == 5
    if is_5d:
        x_ncdhw = ndhwc_to_ncdhw(x).float()
    else:
        x_ncdhw = x.float().transpose(0, 1).unsqueeze(0)
    out = F.group_norm(x_ncdhw, num_groups, weight.float(), bias.float(), eps=eps)
    if mod_scale is not None and mod_shift is not None:
        view_shape = [1, -1] + [1] * (out.ndim - 2)
        out = out * (1.0 + mod_scale.float().view(*view_shape)) + mod_shift.float().view(*view_shape)
    if apply_silu:
        out = F.silu(out)
    if is_5d:
        return ncdhw_to_ndhwc(out).to(x.dtype)
    return out.squeeze(0).transpose(0, 1).contiguous().to(x.dtype)


def conv3d_ndhwc_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    stride: tuple[int, int, int] = (1, 1, 1),
    padding: tuple[int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0),
    temporal_pad_mode: str = "zeros",
    spatial_pad_mode: str = "zeros",
    groups: int = 1,
) -> torch.Tensor:
    pf, pb, pt, pbot, pl, pr = padding
    x_nc = ndhwc_to_ncdhw(x).float()
    if pf > 0 or pb > 0:
        if temporal_pad_mode in ("replicate_symmetric", "replicate_causal"):
            x_nc = F.pad(x_nc, (0, 0, 0, 0, pf, pb), mode="replicate")
        elif temporal_pad_mode == "zeros":
            x_nc = F.pad(x_nc, (0, 0, 0, 0, pf, pb), mode="constant", value=0.0)
        else:
            raise ValueError(f"unsupported temporal_pad_mode: {temporal_pad_mode}")
    if pt > 0 or pbot > 0 or pl > 0 or pr > 0:
        if spatial_pad_mode == "reflect":
            # F.pad reflect supports 4D/5D tensors directly.
            x_nc = F.pad(x_nc, (pl, pr, pt, pbot, 0, 0), mode="reflect")
        elif spatial_pad_mode == "zeros":
            x_nc = F.pad(x_nc, (pl, pr, pt, pbot, 0, 0), mode="constant", value=0.0)
        else:
            raise ValueError(f"unsupported spatial_pad_mode: {spatial_pad_mode}")
    y_nc = F.conv3d(
        x_nc,
        weight.float(),
        bias=None if bias is None else bias.float(),
        stride=stride,
        padding=0,
        groups=groups,
    )
    return ncdhw_to_ndhwc(y_nc).to(x.dtype)


def bilinear_upsample2x_ndhwc_ref(x: torch.Tensor) -> torch.Tensor:
    x_nc = ndhwc_to_ncdhw(x).float()
    _, _, d, h, w = x_nc.shape
    y_nc = F.interpolate(x_nc, size=(d, 2 * h, 2 * w), mode="trilinear", align_corners=False)
    return ncdhw_to_ndhwc(y_nc).to(x.dtype)


def pixel_unshuffle_2x_ndhwc_ref(x: torch.Tensor) -> torch.Tensor:
    x_nc = ndhwc_to_ncdhw(x)
    b, c, d, h, w = x_nc.shape
    x_2d = x_nc.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w)
    y_2d = F.pixel_unshuffle(x_2d, downscale_factor=2)
    y_nc = y_2d.reshape(b, d, c * 4, h // 2, w // 2).permute(0, 2, 1, 3, 4).contiguous()
    return ncdhw_to_ndhwc(y_nc)


def depth_to_space_3d_ndhwc_ref(
    x: torch.Tensor,
    *,
    stride: tuple[int, int, int],
    drop_first_frame: bool = False,
) -> torch.Tensor:
    p1, p2, p3 = stride
    x_nc = ndhwc_to_ncdhw(x)
    b, ic, d, h, w = x_nc.shape
    oc = ic // (p1 * p2 * p3)
    y_nc = (
        x_nc.reshape(b, oc, p1, p2, p3, d, h, w).permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(b, oc, d * p1, h * p2, w * p3)
    )
    if drop_first_frame:
        y_nc = y_nc[:, :, 1:, :, :]
    return ncdhw_to_ndhwc(y_nc.contiguous())


# ---------------------------------------------------------------------------
# Model 2: H3-to-LTX Conv3D Adapter Reference
# ---------------------------------------------------------------------------


def h3_temporal_positions(num_pixel_frames: int) -> list[float]:
    tokens_per_chunk = (H3_CLIP_LENGTH + H3_TEMPORAL_COMPRESSION - 1) // H3_TEMPORAL_COMPRESSION
    num_chunks = (num_pixel_frames + H3_CLIP_LENGTH - 1) // H3_CLIP_LENGTH
    positions = [
        min(chunk * H3_CLIP_LENGTH + token * H3_TEMPORAL_COMPRESSION, num_pixel_frames - 1)
        for chunk in range(num_chunks)
        for token in range(tokens_per_chunk)
    ]
    if H3_TOKEN_DROP:
        positions = positions[:-H3_TOKEN_DROP]
    return [float(p) for p in positions]


def padded_ltx_pixel_frames(num_pixel_frames: int) -> int:
    return (
        (num_pixel_frames - 1 + LTX_TEMPORAL_COMPRESSION - 1) // LTX_TEMPORAL_COMPRESSION
    ) * LTX_TEMPORAL_COMPRESSION + 1


def ltx_temporal_positions(num_pixel_frames: int) -> list[float]:
    latent_frames = (num_pixel_frames - 1) // LTX_TEMPORAL_COMPRESSION + 1
    return [float(min(idx * LTX_TEMPORAL_COMPRESSION, num_pixel_frames - 1)) for idx in range(latent_frames)]


def build_h3_to_ltx_temporal_plan(
    pixel_frames: int,
    *,
    slots: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute exact temporal alignment indices and weights for ``align_h3_to_ltx``."""
    source_positions = h3_temporal_positions(pixel_frames)
    padded_frames = padded_ltx_pixel_frames(pixel_frames)
    target_positions = ltx_temporal_positions(padded_frames)

    source = torch.as_tensor(source_positions, dtype=torch.float32)
    target = torch.as_tensor(target_positions, dtype=torch.float32)
    right = torch.searchsorted(source, target, right=False).clamp(max=source.numel() - 1)
    left = (right - 1).clamp(min=0)
    denom = source[right] - source[left]
    lerp_weight = torch.where(denom > 0, (target - source[left]) / denom, torch.zeros_like(target)).clamp(0.0, 1.0)

    assignment = torch.argmin(torch.abs(source[:, None] - target[None, :]), dim=1)
    counts = torch.bincount(assignment, minlength=target.numel())
    if int(counts.max().item()) > slots:
        raise ValueError(f"temporal packing needs {int(counts.max().item())} slots, got {slots}")
    slot_indices = torch.zeros((target.numel(), slots), dtype=torch.int64)
    slot_mask = torch.zeros((target.numel(), slots), dtype=torch.float32)
    for target_idx in range(target.numel()):
        src_idxs = torch.nonzero(assignment == target_idx, as_tuple=False).flatten()
        count = int(src_idxs.numel())
        if count:
            slot_indices[target_idx, :count] = src_idxs
            slot_mask[target_idx, :count] = 1.0
    return left, right, lerp_weight, slot_indices, slot_mask


def align_h3_to_ltx_ref(
    latent_ncdhw: torch.Tensor,
    *,
    pixel_frames: int,
    slots: int = 3,
) -> torch.Tensor:
    """Reference for ``align_h3_to_ltx`` (NCDHW input -> NCDHW aligned output)."""
    left, right, lerp_weight, slot_indices, slot_mask = build_h3_to_ltx_temporal_plan(pixel_frames, slots=slots)
    x = latent_ncdhw.float()
    b, c, _, h, w = x.shape
    t_out = left.numel()
    linear = x.index_select(2, left).lerp(x.index_select(2, right), lerp_weight.view(1, 1, t_out, 1, 1))
    selected = x.index_select(2, slot_indices.flatten()).reshape(b, c, t_out, slots, h, w)
    selected = selected * slot_mask.view(1, 1, t_out, slots, 1, 1)
    packed = selected.permute(0, 3, 1, 2, 4, 5).reshape(b, slots * c, t_out, h, w)
    aligned = torch.cat((linear, packed), dim=1)
    aligned_2d = aligned.permute(0, 2, 1, 3, 4).reshape(b * t_out, c * (1 + slots), h, w)
    aligned_2d = F.pixel_unshuffle(aligned_2d, downscale_factor=2)
    out = aligned_2d.reshape(b, t_out, c * (1 + slots) * 4, h // 2, w // 2).permute(0, 2, 1, 3, 4).contiguous()
    return out.to(latent_ncdhw.dtype)


def h3_ltx_adapter_block_ref(
    x_ndhwc: torch.Tensor,
    *,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    spatial_weight: torch.Tensor,
    spatial_bias: torch.Tensor,
    temporal_weight: torch.Tensor,
    temporal_bias: torch.Tensor,
    in_proj_weight: torch.Tensor,
    in_proj_bias: torch.Tensor,
    out_proj_weight: torch.Tensor,
    out_proj_bias: torch.Tensor,
    num_groups: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reference for one ``FactorizedResidualBlock`` in ``NDHWC``."""
    h = groupnorm_ndhwc_ref(x_ndhwc, norm_weight, norm_bias, num_groups=num_groups, eps=eps, apply_silu=True)
    h = conv3d_ndhwc_ref(h, spatial_weight, spatial_bias, padding=(0, 0, 1, 1, 1, 1))
    h = conv3d_ndhwc_ref(
        h,
        temporal_weight,
        temporal_bias,
        padding=(1, 1, 0, 0, 0, 0),
        groups=x_ndhwc.shape[-1],
    )
    h = F.silu(h.float())
    in_w = in_proj_weight.reshape(in_proj_weight.shape[0], in_proj_weight.shape[1]).float()
    proj = h @ in_w.T + in_proj_bias.float()
    value, gate = proj.chunk(2, dim=-1)
    gated = value * F.silu(gate)
    out_w = out_proj_weight.reshape(out_proj_weight.shape[0], out_proj_weight.shape[1]).float()
    out = gated @ out_w.T + out_proj_bias.float()
    return (x_ndhwc.float() + out).to(x_ndhwc.dtype)


# ---------------------------------------------------------------------------
# Model 1: H3 x2 LatentResizer3D Reference
# ---------------------------------------------------------------------------


def h3_upscaler_resblock3d_ref(
    x_ndhwc: torch.Tensor,
    *,
    in_norm_weight: torch.Tensor,
    in_norm_bias: torch.Tensor,
    in_conv_weight: torch.Tensor,
    in_conv_bias: torch.Tensor,
    out_norm_weight: torch.Tensor,
    out_norm_bias: torch.Tensor,
    mod_scale: torch.Tensor,
    mod_shift: torch.Tensor,
    out_conv_weight: torch.Tensor,
    out_conv_bias: torch.Tensor,
    num_groups: int = 32,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Reference for ``ResBlockEmb3D`` (same-channel) in ``NDHWC``."""
    h = groupnorm_ndhwc_ref(x_ndhwc, in_norm_weight, in_norm_bias, num_groups=num_groups, eps=eps, apply_silu=True)
    h = conv3d_ndhwc_ref(h, in_conv_weight, in_conv_bias, padding=(1, 1, 1, 1, 1, 1))
    h = groupnorm_ndhwc_ref(
        h,
        out_norm_weight,
        out_norm_bias,
        num_groups=num_groups,
        eps=eps,
        apply_silu=True,
        mod_scale=mod_scale,
        mod_shift=mod_shift,
    )
    h = conv3d_ndhwc_ref(h, out_conv_weight, out_conv_bias, padding=(1, 1, 1, 1, 1, 1))
    return (x_ndhwc.float() + h.float()).to(x_ndhwc.dtype)


def h3_upscaler_temporal_conv_ref(
    x_ndhwc: torch.Tensor,
    *,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    dw_weight: torch.Tensor,
    dw_bias: torch.Tensor,
    pw_weight: torch.Tensor,
    pw_bias: torch.Tensor,
    num_groups: int = 32,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Reference for ``TemporalConv`` in ``NDHWC``."""
    kd = dw_weight.shape[2]
    pad_t = kd // 2
    h = groupnorm_ndhwc_ref(x_ndhwc, norm_weight, norm_bias, num_groups=num_groups, eps=eps, apply_silu=True)
    h = conv3d_ndhwc_ref(
        h,
        dw_weight,
        dw_bias,
        padding=(pad_t, pad_t, 0, 0, 0, 0),
        groups=x_ndhwc.shape[-1],
    )
    pw_w = pw_weight.reshape(pw_weight.shape[0], pw_weight.shape[1]).float()
    h = h.float() @ pw_w.T + pw_bias.float()
    return (x_ndhwc.float() + h).to(x_ndhwc.dtype)


def h3_upscaler_temporal_chunk_plan(total_frames: int, *, chunk_size: int = 32, overlap: int = 5) -> list[dict]:
    """Reproduce exact ``LatentResizer3D.forward`` temporal chunking intervals."""
    if total_frames <= chunk_size:
        return [
            {
                "lo": 0,
                "hi": total_frames,
                "s0": 0,
                "s1": total_frames,
                "out_start": 0,
                "out_end": total_frames,
                "weights": torch.ones(total_frames, dtype=torch.float32),
            }
        ]
    segments = []
    start = 0
    while start < total_frames:
        seg_start = start
        seg_end = min(total_frames, start + chunk_size)
        out_start = max(0, seg_start - overlap)
        out_end = min(total_frames, seg_end + overlap)
        lo = max(0, out_start - overlap)
        hi = min(total_frames + 2 * overlap, out_end + overlap)
        s0 = (out_start + overlap) - lo
        n_valid = out_end - out_start
        s1 = s0 + n_valid
        weights = torch.ones(n_valid, dtype=torch.float32)
        if seg_start > out_start:
            blend_len = seg_start - out_start
            weights[:blend_len] = torch.arange(1, blend_len + 1, dtype=torch.float32) / (blend_len + 1)
        if out_end > seg_end:
            blend_len = out_end - seg_end
            weights[-blend_len:] = torch.arange(blend_len, 0, -1, dtype=torch.float32) / (blend_len + 1)
        segments.append(
            {
                "lo": lo,
                "hi": hi,
                "s0": s0,
                "s1": s1,
                "out_start": out_start,
                "out_end": out_end,
                "weights": weights,
            }
        )
        start += chunk_size
    return segments
