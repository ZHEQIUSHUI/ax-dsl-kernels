"""MiniMax H3 video VAE **keyframe encoder** build — REFERENCE / SIMULATOR / NPU.

The keyframe encode contract (GPU serving, ``keyframe_encoding.py``):

    PIL image -> uint8 -> /255 -> ImageNet normalize -> [1,3,768,1344] fp32
    -> 256px tiles / 64px min overlap -> per-tile ``quant_conv(encoder(tile))``
    -> [1,48,16,16] moment tiles -> blend-assemble [1,48,48,84]
    -> DiagonalGaussian sample (seed-42 CPU noise, fp32)
    -> fp16 latent -> (z - mean)/std -> [1,2,2] patchify -> rows [1008, 96]

The NPU graph covers ONE tile forward ``[1,3,256,256] fp32 -> [1,48,16,16]
fp32`` (bf16 conv boundaries on the engine, fp32 accumulate/out); tile
slicing/assembly, sampling, normalization and patchify stay on the host
(exact fp32, see ``video_encoder_common``).

Input: the canvas is the CALLING PROGRAM's input — :func:`build` takes the
normalized ``[1, 3, H, W]`` fp32 canvas as its first argument
(``video_encoder_common.prepare_keyframe_input`` produces it from uint8
``[H, W, 3]`` pixels).  The CLI entry is a mechanism smoke on a synthetic
random canvas only.

Typical flows::

    # dev: mechanism smoke (REFERENCE pyrun + SIMULATOR cmodel, no NPU)
    python video_vae_encoder_build.py

    # dev: compile the deliverable whole-graph axmodel (256 tile, bf16
    # conv boundary, AX8860 NPU4), no NPU needed
    python video_vae_encoder_build.py --simulator --compile-only \
        --dump-axmodel output/video_enc_tile256_npu4.axmodel \
        --dump-payload output/board_payload --npu-mode NPU4

    # caller: build on a real canvas
    from video_encoder_common import prepare_keyframe_input
    from video_vae_encoder_build import build
    canvas = prepare_keyframe_input(pixels_uint8_hwc)   # [1,3,H,W] fp32
    results = build(canvas, dump_axmodel=Path("venc.axmodel"),
                    dump_payload=Path("board_payload"))
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch._dynamo

import axera_air.backend  # noqa: F401 — register "axera" backend
import axera_air.ops  # noqa: F401
from axera_air.tests.model_inference._common import disable_tf32

sys_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(sys_dir))

import video_encoder_common as C  # noqa: E402

# Deliverable tile geometry — the deployment contract this build entry owns
# (one compiled axmodel per tile shape; the graph is shape-specialized to it).
# Defaults replicate the serving config (arch.vae_tile_size /
# vae_tile_overlap_min = 256 / 64); build(tile_size=...) overrides for
# tile-shape experiments (other shapes need a recompile).
TILE_SIZE = 256
TILE_OVERLAP_MIN = 64


def build(
    canvas: torch.Tensor,
    *,
    checkpoint: Path | None = None,
    chip_type: str = "AX8860",
    npu_mode: str = "NPU4",
    tile_size: int = TILE_SIZE,
    tile_overlap: int = TILE_OVERLAP_MIN,
    reference: bool = False,
    simulator: bool = False,
    npu: bool = False,
    compile_only: bool = False,
    load_axmodel: Path | None = None,
    dump_axmodel: Path | None = None,
    dump_payload: Path | None = None,
) -> dict:
    """One keyframe-encoder build over the caller's ``canvas``.

    ``canvas`` is [1, 3, H, W] fp32 (the ``prepare_keyframe_input`` output;
    H/W must be multiples of the 16x VAE ratio).  Computes the eager fp32
    gate reference on tile (0, 0), then runs the requested
    REFERENCE/SIMULATOR/NPU stages of the WHOLE tile graph — every executed
    stage is gated against eager fp32 at rel_rms 5e-2 (``compile_only``
    skips execution and scoring), and an axmodel and/or the board payload
    (numpy + meta.json, carrying the dev-eager moments for board
    self-scoring) can be dumped.  Returns per-stage metrics and the gate
    verdict (``ok``).
    """
    assert canvas.ndim == 4 and canvas.shape[1] == 3, tuple(canvas.shape)
    height, width = canvas.shape[-2], canvas.shape[-1]
    assert height % C.VAE_RATIO == 0 and width % C.VAE_RATIO == 0, f"unaligned canvas {height}x{width}"
    if checkpoint is None:
        checkpoint = C.DEFAULT_CHECKPOINT
    if not (reference or simulator or npu):
        reference = simulator = True

    tiles, latent_y, latent_x = C.tile_geometry(height, width, tile_size, tile_overlap)
    tile0 = canvas[..., tiles[0][0] : tiles[0][1], tiles[0][2] : tiles[0][3]]
    print(f"[venc] canvas {tuple(canvas.shape)} -> {len(tiles)} tiles; tile0 {tuple(tile0.shape)}", flush=True)

    # ---- eager fp32 gate reference -----------------------------------------
    model32 = C.load_video_encoder(checkpoint, torch.float32)
    with torch.no_grad():
        expected = model32(tile0)
    print(f"[venc] eager fp32 tile0 -> {tuple(expected.shape)}", flush=True)

    # ---- compile: the whole tile graph --------------------------------------
    extra_options: dict = {"npu_mode": npu_mode}
    if dump_axmodel:
        extra_options["dump_forward_axmodel"] = str(dump_axmodel)
    if compile_only:
        # compile-only returns dummy zeros — mirrors the audio build entry
        extra_options["compile_only"] = True
    model = C.load_video_encoder(checkpoint, torch.bfloat16)
    stages_list = [stage for stage, on in (("REFERENCE", reference), ("SIMULATOR", simulator), ("NPU", npu)) if on]
    results: dict = {"canvas": list(canvas.shape), "n_tiles": len(tiles), "stages": [], "ok": True}
    for stage in stages_list:
        label = stage if stage == "REFERENCE" else f"{stage} ({chip_type}/{npu_mode})"
        try:
            if load_axmodel is not None and stage != "REFERENCE":
                from axera_air.runtime.loaded_model import load_axmodel as _load_axmodel

                print(f"[venc] {label}: load axmodel {load_axmodel}", flush=True)
                compiled = _load_axmodel(load_axmodel, run_mode=stage)
            else:
                torch._dynamo.reset()
                options = {"weight_mode": "constant", "run_mode": stage}
                if stage != "REFERENCE":
                    options["chip_type"] = chip_type
                    options.update(extra_options)
                compiled = torch.compile(model, backend="axera", fullgraph=True, options=options)
            t0 = time.time()
            with torch.no_grad():
                got = compiled(tile0)
            got = tuple(got) if isinstance(got, (tuple, list)) else (got,)
            record = {"stage": stage, "seconds": round(time.time() - t0, 1), "shape": list(got[0].shape)}
            if compile_only:
                # compile-only does not execute the graph — nothing to score
                line = f"[venc] {label} — {record['seconds']}s (compile-only, not executed)"
            else:
                diff = got[0].float() - expected
                rel = (diff.pow(2).mean().sqrt() / expected.pow(2).mean().sqrt()).item()
                record["max_abs"] = diff.abs().max().item()
                record["rel_rms"] = rel
                line = (
                    f"[venc] {label} — {record['seconds']}s moments {tuple(got[0].shape)}"
                    f" max_abs_diff={record['max_abs']:.3e} rel_rms={rel:.3e}"
                )
                # bf16 emulation rounds every intermediate; only a structural
                # break reaches 5% relative rms (fp32 sits near 1e-6).
                if rel > 0.05:
                    results["ok"] = False
                    line += " (GATE FAIL)"
            print(line, flush=True)
            results["stages"].append(record)
        except Exception as exc:
            import traceback

            print(f"[venc] {label} FAILED: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            results["stages"].append({"stage": stage, "error": f"{type(exc).__name__}: {exc}"})
            results["ok"] = False

    if dump_axmodel and dump_axmodel.is_file():
        print(
            f"[venc] axmodel saved: {dump_axmodel} ({dump_axmodel.stat().st_size / 1e6:.1f} MB)",
            flush=True,
        )
    results["axmodel"] = str(dump_axmodel) if dump_axmodel else None

    # ---- board payload (numpy arrays for the board runner) ------------------
    if dump_payload:
        import numpy as np

        dump_payload.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            t0 = time.time()
            moments32 = C.tiled_encode_tiles(canvas, lambda t: model32(t), tile_size, tile_overlap)
        print(
            f"[venc] eager fp32 tiled encode ({len(tiles)} tiles) -> "
            f"{tuple(moments32.shape)} ({time.time() - t0:.1f}s)",
            flush=True,
        )
        stats = C.latent_stats(checkpoint)
        eps = C.make_eps(height, width)
        np.savez(
            dump_payload / "payload.npz",
            canvas=canvas.numpy().astype(np.float32),
            tile_boxes=np.asarray(tiles, dtype=np.int64),
            latent_y_overlap=np.asarray(latent_y, dtype=np.int64),
            latent_x_overlap=np.asarray(latent_x, dtype=np.int64),
            eps=eps.numpy().astype(np.float32),
            latents_mean=stats[0].numpy().astype(np.float32),
            latents_std=stats[1].numpy().astype(np.float32),
            eager_moments=moments32.numpy().astype(np.float32),
        )
        meta = {
            "chip_type": chip_type,
            "npu_mode": npu_mode,
            "tile_shape": [1, 3, tile_size, tile_size],
            "tile_overlap_min": tile_overlap,
            "n_tiles": len(tiles),
            "j_max": len(tiles) // len({b[0] for b in tiles}),
            "canvas": list(canvas.shape),
        }
        (dump_payload / "meta.json").write_text(json.dumps(meta, indent=1))
        results["payload"] = str(dump_payload)
        print(f"[venc] payload written to {dump_payload}", flush=True)

    return results


def main() -> None:
    disable_tf32()

    p = argparse.ArgumentParser(description="MiniMax H3 video VAE keyframe encoder build")
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="released fp16 video VAE checkpoint (default: video_encoder_common.DEFAULT_CHECKPOINT)",
    )
    p.add_argument("--chip-type", choices=("AX650", "AX8860"), default="AX8860")
    p.add_argument("--npu-mode", choices=("NPU1", "NPU2", "NPU4"), default="NPU4")
    p.add_argument(
        "--tile-size",
        type=int,
        default=TILE_SIZE,
        help="pixel tile edge the graph is compiled for (deliverable: 256, the serving config); other shapes need a recompile",
    )
    p.add_argument(
        "--tile-overlap",
        type=int,
        default=TILE_OVERLAP_MIN,
        help="min tile overlap in pixels (deliverable: 64, the serving config); grows per split_tiles to cover the canvas",
    )
    p.add_argument("--seed", type=int, default=0, help="synthetic canvas seed (mechanism smoke)")
    p.add_argument("--reference", action="store_true")
    p.add_argument("--simulator", action="store_true")
    p.add_argument("--npu", action="store_true")
    p.add_argument("--dump-axmodel", type=Path, default=None, help="whole-graph axmodel path")
    p.add_argument("--compile-only", action="store_true")
    p.add_argument("--load-axmodel", type=Path, default=None)
    p.add_argument(
        "--dump-payload",
        type=Path,
        default=None,
        help="write the board payload (payload.npz + meta.json)",
    )
    a = p.parse_args()

    # The CLI input is a synthetic canvas (mechanism smoke): real canvases are
    # the calling program's input — prepare one via
    # video_encoder_common.prepare_keyframe_input and call build() directly.
    canvas = torch.randn(1, 3, 768, 1344, generator=torch.Generator().manual_seed(a.seed))
    results = build(
        canvas,
        checkpoint=a.checkpoint,
        chip_type=a.chip_type,
        npu_mode=a.npu_mode,
        tile_size=a.tile_size,
        tile_overlap=a.tile_overlap,
        reference=a.reference,
        simulator=a.simulator,
        npu=a.npu,
        compile_only=a.compile_only,
        load_axmodel=a.load_axmodel,
        dump_axmodel=a.dump_axmodel,
        dump_payload=a.dump_payload,
    )
    if not results["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
