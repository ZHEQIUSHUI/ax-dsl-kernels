"""Fixed-tile multi-aspect-ratio/multi-resolution tiling, blending, and latent stats."""
from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn.functional as F


def tile_starts(length: int, tile_size: int, min_overlap: int) -> list[int]:
    """Compute fixed-size sliding-window start offsets covering [0, length)."""
    if length <= tile_size:
        return [0]
    max_stride = tile_size - min_overlap
    if max_stride <= 0:
        raise ValueError(f"min_overlap ({min_overlap}) must be < tile_size ({tile_size})")
    num_tiles = math.ceil((length - tile_size) / max_stride) + 1
    if num_tiles == 1:
        return [0]
    starts = [round(idx * (length - tile_size) / (num_tiles - 1)) for idx in range(num_tiles)]
    starts[0] = 0
    starts[-1] = length - tile_size
    return starts


def _axis_weights(starts: list[int], idx: int, tile_size: int, device: torch.device) -> torch.Tensor:
    """1D linear trapezoid ramp matching diffusers blend weights on pairwise overlaps."""
    weight = torch.ones(tile_size, dtype=torch.float32, device=device)
    if idx > 0:
        ov_left = starts[idx - 1] + tile_size - starts[idx]
        if ov_left > 0:
            ov = min(ov_left, tile_size)
            weight[:ov] = torch.minimum(
                weight[:ov],
                (torch.arange(ov, dtype=torch.float32, device=device) + 0.5) / float(ov),
            )
    if idx + 1 < len(starts):
        ov_right = starts[idx] + tile_size - starts[idx + 1]
        if ov_right > 0:
            ov = min(ov_right, tile_size)
            weight[tile_size - ov :] = torch.minimum(
                weight[tile_size - ov :],
                (torch.arange(ov - 1, -1, -1, dtype=torch.float32, device=device) + 0.5) / float(ov),
            )
    return weight


def _assemble_tiles_2d(
    rows: list[list[torch.Tensor]],
    ys: list[int],
    xs: list[int],
    out_h: int,
    out_w: int,
    tile_h: int,
    tile_w: int,
) -> torch.Tensor:
    """Blend fixed-size 2D tiles via normalized 2D separable linear-ramp weights."""
    sample = rows[0][0]
    batch, channels = sample.shape[0], sample.shape[1]
    work_h = ys[-1] + tile_h
    work_w = xs[-1] + tile_w
    device = sample.device
    accum = torch.zeros((batch, channels, work_h, work_w), dtype=torch.float32, device=device)
    wsum = torch.zeros((1, 1, work_h, work_w), dtype=torch.float32, device=device)
    wy_list = [_axis_weights(ys, idx, tile_h, device).view(1, 1, tile_h, 1) for idx in range(len(ys))]
    wx_list = [_axis_weights(xs, idx, tile_w, device).view(1, 1, 1, tile_w) for idx in range(len(xs))]

    for row_idx, y0 in enumerate(ys):
        wy = wy_list[row_idx]
        for col_idx, x0 in enumerate(xs):
            w2d = wy * wx_list[col_idx]
            accum[:, :, y0 : y0 + tile_h, x0 : x0 + tile_w] += rows[row_idx][col_idx].float() * w2d
            wsum[:, :, y0 : y0 + tile_h, x0 : x0 + tile_w] += w2d

    return (accum / wsum)[:, :, :out_h, :out_w]


def tiled_decode_2d(
    latents_2d: torch.Tensor,
    decode_tile_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    tile_latent_size: int = 16,
    min_latent_overlap: int = 4,
    scale_factor: int = 16,
    clamp_output: bool = True,
) -> torch.Tensor:
    """Decode [B, 64, H_lat, W_lat] via fixed-size tiles and linear ramp blending."""
    _, _, lat_h, lat_w = latents_2d.shape
    pad_h = max(0, tile_latent_size - lat_h)
    pad_w = max(0, tile_latent_size - lat_w)
    work = F.pad(latents_2d, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else latents_2d
    work_h, work_w = work.shape[2], work.shape[3]

    ys_lat = tile_starts(work_h, tile_latent_size, min_latent_overlap)
    xs_lat = tile_starts(work_w, tile_latent_size, min_latent_overlap)
    rows: list[list[torch.Tensor]] = []
    for y0 in ys_lat:
        row: list[torch.Tensor] = []
        for x0 in xs_lat:
            tile = work[:, :, y0 : y0 + tile_latent_size, x0 : x0 + tile_latent_size].contiguous()
            row.append(decode_tile_fn(tile))
        rows.append(row)

    ys_px = [y * scale_factor for y in ys_lat]
    xs_px = [x * scale_factor for x in xs_lat]
    tile_px = tile_latent_size * scale_factor
    out = _assemble_tiles_2d(
        rows,
        ys=ys_px,
        xs=xs_px,
        out_h=lat_h * scale_factor,
        out_w=lat_w * scale_factor,
        tile_h=tile_px,
        tile_w=tile_px,
    )
    if clamp_output:
        out = out.clamp(-1.0, 1.0)
    return out


def tiled_encode_2d(
    image_2d: torch.Tensor,
    encode_tile_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    tile_pixel_size: int = 256,
    min_pixel_overlap: int = 64,
    scale_factor: int = 16,
) -> torch.Tensor:
    """Encode [B, 4, H, W] via fixed-size tiles and linear ramp blending in latent space."""
    _, _, img_h, img_w = image_2d.shape
    if img_h % scale_factor != 0 or img_w % scale_factor != 0:
        raise ValueError(f"Image dims {(img_h, img_w)} must be divisible by {scale_factor}")
    pad_h = max(0, tile_pixel_size - img_h)
    pad_w = max(0, tile_pixel_size - img_w)
    work = F.pad(image_2d, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else image_2d
    work_h, work_w = work.shape[2], work.shape[3]

    tile_lat = tile_pixel_size // scale_factor
    min_ov_lat = min_pixel_overlap // scale_factor
    ys_lat = tile_starts(work_h // scale_factor, tile_lat, min_ov_lat)
    xs_lat = tile_starts(work_w // scale_factor, tile_lat, min_ov_lat)

    rows: list[list[torch.Tensor]] = []
    for y_lat in ys_lat:
        row: list[torch.Tensor] = []
        y_px = y_lat * scale_factor
        for x_lat in xs_lat:
            x_px = x_lat * scale_factor
            tile = work[:, :, y_px : y_px + tile_pixel_size, x_px : x_px + tile_pixel_size].contiguous()
            row.append(encode_tile_fn(tile))
        rows.append(row)

    return _assemble_tiles_2d(
        rows,
        ys=ys_lat,
        xs=xs_lat,
        out_h=img_h // scale_factor,
        out_w=img_w // scale_factor,
        tile_h=tile_lat,
        tile_w=tile_lat,
    )


def denormalize_latents(
    latents: torch.Tensor, latents_mean: list[float], latents_std: list[float]
) -> torch.Tensor:
    mean = torch.tensor(latents_mean, dtype=torch.float32, device=latents.device).view(1, -1, 1, 1)
    std = torch.tensor(latents_std, dtype=torch.float32, device=latents.device).view(1, -1, 1, 1)
    return latents.float() * std + mean


def normalize_latents(
    latents: torch.Tensor, latents_mean: list[float], latents_std: list[float]
) -> torch.Tensor:
    mean = torch.tensor(latents_mean, dtype=torch.float32, device=latents.device).view(1, -1, 1, 1)
    std = torch.tensor(latents_std, dtype=torch.float32, device=latents.device).view(1, -1, 1, 1)
    return (latents.float() - mean) / std


def assemble_center_crop_2d(
    tiles: list[list[torch.Tensor]],
    *,
    ys: list[int],
    xs: list[int],
    out_h: int,
    out_w: int,
    tile_h: int,
    tile_w: int,
) -> torch.Tensor:
    """Center-crop (maximum-halo) stitching for intermediate feature maps and decoded images."""
    batch, channels = tiles[0][0].shape[:2]
    out = torch.empty((batch, channels, out_h, out_w), dtype=torch.float32)
    y_lo = [0] + [(ys[i - 1] + tile_h + ys[i]) // 2 for i in range(1, len(ys))]
    y_hi = [(ys[i] + tile_h + ys[i + 1]) // 2 for i in range(len(ys) - 1)] + [out_h]
    x_lo = [0] + [(xs[j - 1] + tile_w + xs[j]) // 2 for j in range(1, len(xs))]
    x_hi = [(xs[j] + tile_w + xs[j + 1]) // 2 for j in range(len(xs) - 1)] + [out_w]
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            ly0, ly1 = y_lo[i] - y, y_hi[i] - y
            lx0, lx1 = x_lo[j] - x, x_hi[j] - x
            out[:, :, y_lo[i]:y_hi[i], x_lo[j]:x_hi[j]] = tiles[i][j][:, :, ly0:ly1, lx0:lx1].float()
    return out


DIT_MID_ATTN_BUCKETS: tuple[int, ...] = (1024, 2560, 4096, 4352, 9472, 16384, 16896)


def select_mid_attn_bucket(num_tokens: int, buckets: tuple[int, ...] = DIT_MID_ATTN_BUCKETS) -> int:
    """Return the smallest compiled mid_attn sequence-length bucket >= num_tokens."""
    for bucket in buckets:
        if bucket >= num_tokens:
            return bucket
    raise ValueError(f"num_tokens={num_tokens} exceeds max bucket {buckets[-1]}")


def center_crop_boxes(
    starts: list[int], tile_size: int, out_len: int, scale: int = 1
) -> list[tuple[int, int, int, int]]:
    """Return per-tile (dst_lo, dst_hi, src_lo, src_hi) crop intervals at output scale."""
    starts_s = [s * scale for s in starts]
    tile_s = tile_size * scale
    boxes: list[tuple[int, int, int, int]] = []
    for idx, s0 in enumerate(starts_s):
        dst_lo = 0 if idx == 0 else (starts_s[idx - 1] + tile_s + s0) // 2
        dst_hi = out_len if idx == len(starts_s) - 1 else (s0 + tile_s + starts_s[idx + 1]) // 2
        dst_hi = min(dst_hi, out_len)
        boxes.append((dst_lo, dst_hi, dst_lo - s0, dst_hi - s0))
    return boxes
