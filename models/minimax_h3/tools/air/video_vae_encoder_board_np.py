"""Numpy-in/out AX8860 board runner for the video VAE keyframe encoder.

Runs the per-tile axmodel over every tile of the payload canvas, assembles
moment tiles with the serving blend, applies the host keyframe tail
(seed-42 sample -> fp16 latent -> normalize -> [1,2,2] patchify — exact
fp32, fp16 rounding via ``ml_dtypes``), and scores the moments against the
payload's dev-eager fp32 reference (``eager_moments``).

    python3 video_vae_encoder_board_np.py --axmodel video_enc.axmodel \
        --payload payload.npz --save rows_out
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnx


def _load_npu_executor():
    """NPUExecutor via axera_air (deployed venv; torch required for import)."""
    from axera_air.runtime.npu_executor import NPUExecutor

    return NPUExecutor


def _tensor_specs(value_infos):
    specs = []
    for vi in value_infos:
        tt = vi.type.tensor_type
        shape = tuple(d.dim_value for d in tt.shape.dim)
        specs.append((vi.name, shape, onnx.helper.tensor_dtype_to_np_dtype(tt.elem_type)))
    return specs


class Engine:
    """One axmodel through NPUExecutor (numpy in/out)."""

    def __init__(self, model_path: Path):
        proto = onnx.ModelProto()
        proto.ParseFromString(model_path.read_bytes())
        self.in_specs = _tensor_specs(proto.graph.input)
        self.out_specs = _tensor_specs(proto.graph.output)
        self.name = model_path.name
        executor_cls = _load_npu_executor()
        self.executor = executor_cls(
            model_path.read_bytes(),
            device_id=None,
            use_async=None,
            output_meta={n: (s, d) for n, s, d in self.out_specs},
        )
        self.executor.load()
        self.in_name = self.in_specs[0][0]
        self.in_dtype = self.in_specs[0][2]

    def run(self, x: np.ndarray) -> np.ndarray:
        result = self.executor.run({self.in_name: x.astype(self.in_dtype)})
        return list(result.values())[0].astype(np.float32)

    def unload(self):
        self.executor.unload()


class TileRunner:
    """Per-tile forward through one engine."""

    def __init__(self, axmodel: Path):
        self.engine = Engine(axmodel)
        print(f"[board] engine {self.engine.name}", flush=True)

    def __call__(self, tile: np.ndarray) -> np.ndarray:
        return self.engine.run(tile)

    def unload(self):
        self.engine.unload()


# ---------------------------------------------------------------------------
# numpy ports of the serving geometry (klvae split_tiles/blend/_assemble_tiles)
# ---------------------------------------------------------------------------


def blend_np(a: np.ndarray, b: np.ndarray, blend_extent: int, dim: int) -> np.ndarray:
    extent = min(a.shape[dim], b.shape[dim], blend_extent)
    dim = dim % b.ndim
    pos = np.arange(extent, dtype=b.dtype) / extent
    shape = [1] * b.ndim
    shape[dim] = extent
    wa = (1.0 - pos).reshape(shape)
    wb = pos.reshape(shape)

    def _sl(t, lo, hi):
        sl = [slice(None)] * t.ndim
        sl[dim] = slice(lo, hi)
        return t[tuple(sl)]

    blended = _sl(a, a.shape[dim] - extent, None) * wa + _sl(b, 0, extent) * wb
    if extent < b.shape[dim]:
        return np.concatenate((blended, _sl(b, extent, None)), axis=dim)
    return blended


def assemble_tiles_np(rows, y_overlap, x_overlap) -> np.ndarray:
    i_max, j_max = len(rows), len(rows[0])
    height = sum(rows[i][0].shape[-2] - (y_overlap[i] if i < i_max - 1 else 0) for i in range(i_max))
    width = sum(rows[0][j].shape[-1] - (x_overlap[j] if j < j_max - 1 else 0) for j in range(j_max))
    out = np.zeros((*rows[0][0].shape[:-2], height, width), dtype=rows[0][0].dtype)
    y_offset = 0
    for i, row in enumerate(rows):
        row_height = row[0].shape[-2] - (y_overlap[i] if i < i_max - 1 else 0)
        x_offset = 0
        for j, tile in enumerate(row):
            if i > 0:
                tile = blend_np(rows[i - 1][j], tile, y_overlap[i - 1], -2)
            if j > 0:
                tile = blend_np(row[j - 1], tile, x_overlap[j - 1], -1)
            if i < i_max - 1:
                tile = tile[..., : -y_overlap[i], :]
            if j < j_max - 1:
                tile = tile[..., :, : -x_overlap[j]]
            th, tw = tile.shape[-2:]
            out[..., y_offset : y_offset + th, x_offset : x_offset + tw] = tile
            x_offset += tw
        y_offset += row_height
    return out


# ---------------------------------------------------------------------------
# host keyframe tail (sample -> fp16 latent -> normalize -> patchify)
# ---------------------------------------------------------------------------


def _fp16_round(x: np.ndarray) -> np.ndarray:
    """Round to IEEE fp16 and back to fp32 (the use_fp16_latent cast)."""
    try:
        from ml_dtypes import float as f16  # type: ignore[attr-defined]

        return x.astype(f16).astype(np.float32)
    except ImportError:
        # numpy-only fallback without ml_dtypes: fp16 rounding via the math
        # of np.float16 — numpy's own half dtype is IEEE 754 binary16.
        return x.astype(np.float16).astype(np.float32)


def host_tail(moments: np.ndarray, eps: np.ndarray, mean_s: np.ndarray, std_s: np.ndarray) -> np.ndarray:
    """moments [1,48,H,W] (+ eps, 5D or 4D) -> rows [N, 96] (serving order)."""
    mean, logvar = moments[:, :24], moments[:, 24:]
    logvar = np.clip(logvar, -30.0, 20.0)
    std = np.exp(0.5 * logvar)
    eps = eps.reshape(mean.shape)  # payload eps is [1,24,1,H,W] (T kept)
    z = eps * std + mean  # DiagonalGaussian sample
    z = _fp16_round(z)  # use_fp16_latent
    z = (z - mean_s.reshape(1, 24, 1, 1)) / std_s.reshape(1, 24, 1, 1)
    b, c, h, w = z.shape
    packed = z.reshape(b, c, h // 2, 2, w // 2, 2).transpose(0, 2, 4, 1, 3, 5)
    return packed.reshape(-1, c * 4)


def score(out: np.ndarray, ref: np.ndarray) -> dict:
    err = out.astype(np.float64) - ref.astype(np.float64)
    snr = 10.0 * np.log10((ref.astype(np.float64) ** 2).sum() / (err**2).sum())
    corr = np.corrcoef(out.ravel().astype(np.float64), ref.ravel().astype(np.float64))[0, 1]
    return {"snr_db": float(snr), "corr": float(corr), "max_abs": float(np.abs(err).max())}


def main() -> None:
    p = argparse.ArgumentParser(description="video VAE keyframe encoder board runner (numpy)")
    p.add_argument("--axmodel", type=Path, required=True, help="whole-graph per-tile axmodel")
    p.add_argument("--payload", type=Path, required=True)
    p.add_argument("--save", type=Path, required=True)
    p.add_argument("--runs", type=int, default=1)
    a = p.parse_args()

    with np.load(a.payload) as data:
        payload = {k: data[k] for k in data.files}
    canvas = payload["canvas"]
    boxes = payload["tile_boxes"]
    y_overlap = payload["latent_y_overlap"].tolist()
    x_overlap = payload["latent_x_overlap"].tolist()
    eps = payload["eps"]
    mean_s = payload["latents_mean"]
    std_s = payload["latents_std"]
    meta_path = a.payload.parent / "meta.json"
    j_max = None
    if meta_path.is_file():
        j_max = json.loads(meta_path.read_text()).get("j_max")
    if j_max is None:
        # derive: unique y-starts count -> tiles per row
        y_starts = sorted({b[0] for b in boxes})
        j_max = len(boxes) // len(y_starts)
    print(f"[board] canvas {canvas.shape}, {len(boxes)} tiles ({len(boxes)//j_max}x{j_max})", flush=True)

    runner = TileRunner(a.axmodel)

    # warm + timed per-tile loop
    moments_tiles = []
    times = []
    for run in range(max(a.runs, 1)):
        moments_tiles = []
        times = []
        for idx, (b0, b1, a0, a1) in enumerate(boxes):
            tile = canvas[..., b0:b1, a0:a1]
            t0 = time.time()
            m = runner(tile)
            times.append(time.time() - t0)
            moments_tiles.append(m)
            if idx % 8 == 0:
                print(f"[board] tile {idx}/{len(boxes)} {times[-1]*1e3:.0f} ms", flush=True)
        warm = f"run {run}: " if a.runs > 1 else ""
        print(
            f"[board] {warm}{len(boxes)} tiles, per-tile {np.mean(times)*1e3:.0f} ms "
            f"(min {np.min(times)*1e3:.0f}), total {np.sum(times):.2f}s",
            flush=True,
        )

    rows_ = [[None] * j_max for _ in range(len(moments_tiles) // j_max)]
    for idx, m in enumerate(moments_tiles):
        rows_[idx // j_max][idx % j_max] = m
    moments_full = assemble_tiles_np(rows_, y_overlap, x_overlap)
    print(f"[board] assembled moments {moments_full.shape}", flush=True)

    rows = host_tail(moments_full, eps, mean_s, std_s)
    a.save.mkdir(parents=True, exist_ok=True)
    np.savez(a.save / "board_out.npz", moments=moments_full, rows=rows, per_tile_ms=np.asarray(times))
    metrics = {}
    eager = payload.get("eager_moments", np.empty(0))
    if eager.size:
        metrics["moments_vs_dev_eager"] = score(moments_full, eager)
        print(f"[board] moments vs dev eager fp32: {metrics['moments_vs_dev_eager']}", flush=True)
    (a.save / "board_metrics.json").write_text(json.dumps(metrics, indent=1))
    runner.unload()
    print("[board] done", flush=True)


if __name__ == "__main__":
    main()
