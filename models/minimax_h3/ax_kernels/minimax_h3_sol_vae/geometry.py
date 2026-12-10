# SPDX-License-Identifier: Apache-2.0
"""Host-side geometry tables for the Sol-H3-VAE decoder kernels.

Port of ``NonCausalViT3DDecoder._build_geometry`` (comfy/ldm/minimax/vae.py)
plus the launch-level tables the NPU schedule needs:

* clip rows are block-major (a 5-latent block's tokens in (t, y, x) order,
  then its 5 global rows); ``token_src``/``token_rows`` map voxels to rows.
* every block's extent is padded up to a ``BAND_ROWS`` multiple so all
  row-parallel launches share one graph shape; padded rows carry garbage that
  is never gathered or stored back.
* q/k/v live in ring slots (``SOL_RING`` slots, slot ``b % ring`` holding
  block ``b``); window query/key indices are absolute ring rows.
* attention output goes to a per-block scratch area (ring of 2, slot
  ``b % ring``) in window-major order: kernels cannot scatter rows by runtime
  index into a DDR tensor, so each window batch stores its rows contiguously
  at a host-computed offset and ``perm`` maps block rows to their scratch
  positions for ``post_attn``'s gather. Seam windows (odd layers, spanning
  two blocks) are split per block so every batch writes exactly one block's
  area — the key sets are unchanged, so the math is the reference's exactly.
"""
import math

import torch

from .workload import BAND_ROWS
from .workload import ROTARY_DIM
from .workload import ROPE_THETA
from .workload import SOL_BLOCK
from .workload import SOL_GLOBAL
from .workload import SOL_RING
from .workload import SOL_TIME_SHIFT
from .workload import SOL_WINDOW

MAX_WINDOWS = 64  # windows per attention launch (matches the reference)


def _spans(n, shift, size):
    """[lo, hi) spans of `size`-wide windows over [0, n), shifted by `shift`."""
    edges = ((max(i * size - shift, 0), min((i + 1) * size - shift, n)) for i in range(-(-(n + shift) // size)))
    return [(lo, hi) for lo, hi in edges if hi > lo]


class WindowBatch:
    """One window-attention launch: n_w windows of `width` queries x `kv_width` keys.

    ``q_idx``/``kv_idx`` are absolute ring rows (int32 host tensors); the
    batch's output occupies ``n_w * width`` contiguous scratch rows at
    ``out_off`` inside the owning block's scratch slot.
    """

    __slots__ = ("q_idx", "kv_idx", "n_w", "width", "kv_width", "out_off", "block")

    def __init__(self, q_idx, kv_idx, n_w, width, kv_width, out_off, block):
        self.q_idx = q_idx
        self.kv_idx = kv_idx
        self.n_w = n_w
        self.width = width
        self.kv_width = kv_width
        self.out_off = out_off
        self.block = block

    def __repr__(self):  # pragma: no cover - debugging aid
        return (
            f"WindowBatch(block={self.block}, n_w={self.n_w}, W={self.width}, K={self.kv_width}, "
            f"out_off={self.out_off}, q={tuple(self.q_idx.shape)}, kv={tuple(self.kv_idx.shape)})"
        )


class ShiftGeometry:
    """Per-shift tables: rope tables, window batches, schedule, scratch perm."""

    __slots__ = ("cos", "sin", "windows_at", "blocks_at", "perm", "global_off")

    def __init__(self, cos, sin, windows_at, blocks_at, perm, global_off):
        self.cos = cos
        self.sin = sin
        self.windows_at = windows_at
        self.blocks_at = blocks_at
        self.perm = perm
        self.global_off = global_off


class SolGeometry:
    """Everything the runner needs to drive one latent shape."""

    __slots__ = (
        "T",
        "H",
        "W",
        "HW",
        "nb",
        "starts",
        "real_rows",
        "extent",
        "band_rows",
        "slot_pad",
        "pad_rows",
        "ring_rows",
        "token_src",
        "token_rows",
        "global_rows",
        "gslot",
        "shifts",
        "frames_per_block",
        "frames",
    )

    @classmethod
    def build(cls, T, H, W, band_rows=BAND_ROWS):
        """Build tables; ``band_rows`` overrides BAND_ROWS (must stay a power
        of two multiple of QUERY_TILE/FFN_M_TILE for the band kernels)."""
        geo = cls()
        geo.band_rows = band_rows
        geo.T, geo.H, geo.W = T, H, W
        HW = H * W
        geo.HW = HW
        tb, S, R = SOL_BLOCK, SOL_GLOBAL, SOL_RING
        nb = -(-T // tb)
        geo.nb = nb
        starts = [min(b * tb, T) * HW + b * S for b in range(nb + 1)]
        geo.starts = starts
        geo.real_rows = [starts[b + 1] - starts[b] for b in range(nb)]
        geo.extent = [-(-r // band_rows) * band_rows for r in geo.real_rows]
        geo.slot_pad = max(geo.extent)
        geo.pad_rows = sum(geo.extent)
        geo.ring_rows = R * geo.slot_pad

        # Token order: block-major token rows -> (voxel source, clip row).
        token_src, token_rows = [], []
        for b in range(nb):
            t0 = b * tb
            t1 = min(t0 + tb, T)
            for tt in range(t0, t1):
                base = starts[b] + (tt - t0) * HW
                for yx in range(HW):
                    token_rows.append(base + yx)
                    token_src.append(tt * HW + yx)
        geo.token_src = torch.tensor(token_src, dtype=torch.long)
        geo.token_rows = torch.tensor(token_rows, dtype=torch.long)

        geo.global_rows = [list(range(starts[b + 1] - S, starts[b + 1])) for b in range(nb)]
        geo.frames_per_block = [max(0, (min((b + 1) * tb, T) - b * tb) * 4 - 3) for b in range(nb)]
        geo.frames = sum(geo.frames_per_block)

        def ring_abs(b, row):
            return (b % R) * geo.slot_pad + (row - starts[b])

        geo.gslot = [torch.tensor([ring_abs(b, g) for g in geo.global_rows[b]], dtype=torch.int32) for b in range(nb)]

        geo.shifts = [_build_shift(geo, 0, 0, ring_abs), _build_shift(geo, SOL_WINDOW // 2, SOL_TIME_SHIFT, ring_abs)]
        return geo


def _rotary_tables(ids, dtype=torch.float16):
    """Compact [rows, 24] cos/sin tables from per-row axis ids in [-1, 1].

    Same embedding as the stock decoder's tables (8 inverse frequencies per
    axis, angles 2*pi*id*inv_freq flattened axis-major); global and padded
    rows carry all-zero ids, i.e. cos=1 / sin=0 (RoPE no-op).
    """
    inv_freq = 1.0 / (ROPE_THETA ** torch.arange(0, 1, 1.0 / 8, dtype=torch.float32))
    angles = 2.0 * math.pi * ids[:, :, None] * inv_freq[None, None, :]
    angles = angles.reshape(-1, ROTARY_DIM // 2)
    return torch.cos(angles).to(dtype).contiguous(), torch.sin(angles).to(dtype).contiguous()


def _build_shift(geo, s, st, ring_abs):
    """Window tables, rope tables, schedule and scratch layout for one shift."""
    T, H, W, HW = geo.T, geo.H, geo.W, geo.HW
    ws, tb, S = SOL_WINDOW, SOL_BLOCK, SOL_GLOBAL
    nb, starts, R = geo.nb, geo.starts, SOL_RING

    # Window-local rope ids in [-1, 1]; global rows keep 0 (no rotation).
    axes = [
        ((torch.arange(n, dtype=torch.float32) + o) % m + 0.5) / m * 2 - 1
        for n, o, m in ((T, st, tb), (H, s, ws), (W, s, ws))
    ]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    ids = torch.zeros(geo.pad_rows, 3)
    ids[geo.token_rows] = grid[geo.token_src]
    cos, sin = _rotary_tables(ids)

    # Collect windows per block, grouped by (width, kv_width); each entry is
    # (query rows as absolute ring positions in (t, y, x) order, window kv =
    # own tokens + the window blocks' global rows, schedule step = the last
    # block the window reads) — mirroring the reference's `ki = cat(qi, gk)`.
    windows_at = [[] for _ in range(nb)]
    groups = {}  # (block, width, kv_width, step) -> [(q_rows, kv_rows, step)]
    done_at = [0] * nb
    for t_lo, t_hi in _spans(T, st, tb):
        blocks = sorted({t_lo // tb, (t_hi - 1) // tb})
        step = blocks[-1]
        kv_glob = torch.tensor([ring_abs(c, g) for c in blocks for g in geo.global_rows[c]], dtype=torch.int32)
        for y_lo, y_hi in _spans(H, s, ws):
            for x_lo, x_hi in _spans(W, s, ws):
                # the whole window's token rows across its blocks: every
                # split part must attend over ALL of them (reference ki =
                # cat(qi, gk) of the unsplit window)
                full = []
                parts = []
                for c in blocks:
                    tt0 = max(t_lo, c * tb)
                    tt1 = min(t_hi, (c + 1) * tb, T)
                    rows = torch.tensor(
                        [
                            ring_abs(c, starts[c] + (tt - c * tb) * HW + y * W + x)
                            for tt in range(tt0, tt1)
                            for y in range(y_lo, y_hi)
                            for x in range(x_lo, x_hi)
                        ],
                        dtype=torch.int32,
                    )
                    full.append(rows)
                    parts.append((c, rows))
                kv = torch.cat(full + [kv_glob])
                for c, rows in parts:
                    # the step is part of the key: a batch may only contain
                    # windows whose last source block is already projected
                    groups.setdefault((c, len(rows), len(kv), step), []).append((rows, kv, step))
        for c in blocks:
            done_at[c] = max(done_at[c], blocks[-1])
    blocks_at = [[c for c in range(nb) if done_at[c] == b] for b in range(nb)]

    # Lay every block's batches out in its scratch slot; perm maps each block
    # row (slot-relative) to its scratch position (0 for padded rows —
    # gathered, never read).
    off = [0] * nb
    perm = [torch.zeros(ext, dtype=torch.int32) for ext in geo.extent]
    global_off = [0] * nb
    for (c, width, kv_width, step), entries in sorted(groups.items(), key=lambda kv: kv[0][0]):
        for start in range(0, len(entries), MAX_WINDOWS):
            chunk = entries[start : start + MAX_WINDOWS]
            q_idx = torch.cat([rows for rows, _, _ in chunk])
            kv_idx = torch.cat([kv for _, kv, _ in chunk])
            batch = WindowBatch(q_idx, kv_idx, len(chunk), width, kv_width, off[c], c)
            off[c] += len(chunk) * width
            # perm: window w's rows land at out_off + w*width + i
            for w, (rows, _, _) in enumerate(chunk):
                slot_rows = rows.long() - (c % R) * geo.slot_pad  # ring -> slot-relative
                pos = torch.arange(batch.out_off + w * width, batch.out_off + (w + 1) * width)
                perm[c][slot_rows] = pos.to(torch.int32)
            windows_at[step].append(batch)
    for b in range(nb):
        global_off[b] = off[b]
        off[b] += SOL_GLOBAL
        slot_rows = torch.tensor(geo.global_rows[b], dtype=torch.long) - starts[b]
        perm[b][slot_rows] = torch.arange(global_off[b], global_off[b] + SOL_GLOBAL, dtype=torch.int32)

    # Every real row must be written exactly once.
    for b in range(nb):
        seen = torch.sort(perm[b][: geo.real_rows[b]].long()).values
        assert (
            len(seen) == geo.real_rows[b] and (seen == torch.arange(geo.real_rows[b])).all()
        ), f"block {b}: perm does not cover its rows exactly once"

    return ShiftGeometry(cos, sin, windows_at, blocks_at, perm, global_off)
