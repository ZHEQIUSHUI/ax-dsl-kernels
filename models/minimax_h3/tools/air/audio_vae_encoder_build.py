"""MiniMax H3 audio VAE **encoder** build — REFERENCE / SIMULATOR / NPU.

The deployment graph is the FULL encoder on the NPU: waveform
``[B, 1, FIXED_SAMPLES]`` fp32 in (conv_in is the exact-fp32 elementwise conv,
in-graph), ``(z - mean) / std``-normalized latent ``[B, 32, FIXED_STEPS]``
out (the serving tail is baked in-graph).  The host keeps only waveform
fetch/resample and the fixed-length cut — every input is prepared to the
FIXED window (``FIXED_DURATION_SECONDS`` = 5 s / 160000 samples / 200 latent
steps: longer audio truncated, shorter right zero-padded), so one compiled
axmodel serves all requests.

Input modes:

* default — a random waveform at the fixed geometry (mechanism self-test +
  noise-floor gate vs eager, mirroring the decoder script);
* ``--audio PATH`` — a real media file: ffmpeg float-PCM extraction, vendored
  torchaudio sinc resample to 32 kHz, fixed-window cut, eager-fp32 encode as
  the reference for the gates and the board payload.

Typical flows::

    # dev: mechanism smoke (REFERENCE = pyrun, no hardware)
    python audio_vae_encoder_build.py --audio-steps 8 --reference

    # dev: compile the deliverable axmodel (fixed 5 s, bf16, AX8860 NPU2),
    # no NPU needed; payload for the board runner
    python audio_vae_encoder_build.py --audio <media> \
        --simulator --compile-only --dump-axmodel audio_vae_encoder.axmodel \
        --dump-payload board_payload

    # board: run + score the axmodel against the eager fp32 rows
    #   (audio_vae_encoder_board_np.py, see README)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import axera_air.backend  # noqa: F401 — register "axera" backend
import axera_air.ops  # noqa: F401
from axera_air.tests.model_inference._common import disable_tf32
from axera_air.tests.model_inference._common import parse_dtype
from audio_encoder_common import AUDIO_HOP
from audio_encoder_common import AUDIO_SAMPLE_RATE
from audio_encoder_common import DEFAULT_MODEL_DIR
from audio_encoder_common import latent_stats
from audio_encoder_common import load_audio_encoder
from audio_encoder_common import load_waveform
from audio_encoder_common import prepare_encoder_input
from audio_encoder_common import torchaudio_resample
import torch
import torch._dynamo

# Deliverable input window — the deployment contract this build entry owns
# (one compiled axmodel per window): 5 s @ 32 kHz = 160000 samples = 200
# latent steps.  ``--audio-steps`` overrides the window for smoke geometries;
# the serving contract is the default.  Longer audio is truncated, shorter
# right zero-padded — the cut is shape bookkeeping before H2D: the encoder
# convs are non-causal, so the boundary effect stays inside the last latent
# step's receptive field, and the per-channel latents_mean/std normalization
# is data-independent.
FIXED_DURATION_SECONDS = 5.0
FIXED_STEPS = int(FIXED_DURATION_SECONDS * AUDIO_SAMPLE_RATE) // AUDIO_HOP  # 200
FIXED_SAMPLES = FIXED_STEPS * AUDIO_HOP  # 160000


def _snr_corr(out: torch.Tensor, ref: torch.Tensor) -> dict:
    err = out - ref
    snr = 10.0 * torch.log10(ref.pow(2).sum() / err.pow(2).sum()).item()
    corr = torch.corrcoef(torch.stack((out.flatten(), ref.flatten())))[0, 1].item()
    return {
        "snr_db": snr,
        "corr": corr,
        "max_abs": err.abs().max().item(),
        "rms_ref": ref.pow(2).mean().sqrt().item(),
        "rms_err": err.pow(2).mean().sqrt().item(),
    }


def _fmt(metrics: dict) -> str:
    return (
        f"SNR {metrics['snr_db']:.2f} dB, corr {metrics['corr']:.6f}, "
        f"max_abs {metrics['max_abs']:.3e} (rms ref {metrics['rms_ref']:.4f}, "
        f"err {metrics['rms_err']:.3e})"
    )


def _probe_sample_rate(path: str) -> int:
    import subprocess

    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate",
            "-of",
            "csv=p=0",
            path,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return int(out)


def load_audio_input(path: str, steps: int) -> torch.Tensor:
    """Real media file -> the fixed window [2, 1, steps * 800] fp32."""
    source_rate = _probe_sample_rate(path)
    waveform, decoded_rate = load_waveform(path, material_chain="audio", source_sample_rate=source_rate)
    assert decoded_rate == source_rate
    if source_rate != 32000:
        waveform = torchaudio_resample(waveform, source_rate, 32000)
    x = prepare_encoder_input(waveform, steps)
    print(
        f"[enc] audio {path}: {source_rate} Hz -> 32 kHz, "
        f"{tuple(x.shape)} (window {steps} steps = {steps * AUDIO_HOP} samples)",
        flush=True,
    )
    return x


def main() -> None:
    disable_tf32()

    p = argparse.ArgumentParser(description="MiniMax H3 audio VAE encoder REFERENCE / SIMULATOR / NPU")
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument(
        "--audio-steps",
        type=int,
        default=FIXED_STEPS,
        help="input window in latent steps (800*steps samples), applied to "
        "BOTH synthetic and --audio inputs; default 200 = the 5 s "
        "deliverable geometry (FIXED_DURATION_SECONDS)",
    )
    p.add_argument(
        "--audio",
        type=str,
        default=None,
        help="real media file: fixed-window cut -> eager reference + payload",
    )
    p.add_argument("--chip-type", choices=("AX650", "AX8860"), default="AX8860")
    p.add_argument(
        "--npu-mode",
        choices=("NPU1", "NPU2", "NPU4"),
        default="NPU2",
        help="NPU core mode for the SIMULATOR/NPU compile (deliverable: "
        "NPU2; also readable from the AXERA_NPU_MODE env var)",
    )
    p.add_argument(
        "--dtype",
        choices=("fp32", "bf16"),
        default="bf16",
        help="GEMM dtype (AX8860 has no fp32 matmul path; fp16 has no " "native path either — it lowers to bf16)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reference", action="store_true")
    p.add_argument("--simulator", action="store_true")
    p.add_argument("--npu", action="store_true")
    p.add_argument("--no-gate", action="store_true")
    p.add_argument("--dump-axmodel", type=Path, default=None)
    p.add_argument("--compile-only", action="store_true")
    p.add_argument("--load-axmodel", type=Path, default=None)
    p.add_argument(
        "--dump-payload",
        type=Path,
        default=None,
        help="write the board payload (payload.npz + meta.json)",
    )
    a = p.parse_args()

    if not (a.reference or a.simulator or a.npu) and a.audio is None:
        a.reference = a.simulator = a.npu = True
    if a.compile_only:
        a.no_gate = True

    # ---- input: real media at the fixed window, or synthetic ---------------
    if a.audio is not None:
        x_fp32 = load_audio_input(a.audio, a.audio_steps)
    else:
        generator = torch.Generator().manual_seed(a.seed)
        x_fp32 = torch.randn((1, 1, 800 * a.audio_steps), generator=generator)
    tokens = a.audio_steps
    if tokens != FIXED_STEPS:
        print(
            f"[enc] NOTE: non-default window {tokens} steps "
            f"(deliverable contract: {FIXED_STEPS} steps = "
            f"{FIXED_DURATION_SECONDS} s) — record the pairing in meta.json",
            flush=True,
        )

    # ---- eager reference (fp32 checkpoint, serving tail attached) ----------
    from audio_encoder_model import LatentNormalize

    model = load_audio_encoder(a.model_dir, torch.float32, tokens)
    model.normalize = LatentNormalize(*latent_stats(a.model_dir)).eval()
    with torch.no_grad():
        t0 = time.time()
        expected = model(x_fp32)
    print(
        f"[enc] eager fp32 latent {tuple(expected.shape)} "
        f"sum={expected.float().sum().item():.4f} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    # rows are a view-only transpose/reshape away (output is normalized)
    ref_rows = expected.float().transpose(1, 2).reshape(-1, expected.shape[1]).contiguous()
    del model

    dtype = parse_dtype(a.dtype)
    compile_model = load_audio_encoder(a.model_dir, dtype, tokens)
    compile_model.normalize = LatentNormalize(*latent_stats(a.model_dir)).eval()

    # ---- compile stages ----------------------------------------------------
    extra_options: dict = {"npu_mode": a.npu_mode}
    if a.dump_axmodel:
        extra_options["dump_forward_axmodel"] = str(a.dump_axmodel)
    if a.compile_only:
        extra_options["compile_only"] = True

    stages = [
        stage
        for stage, on in (
            ("REFERENCE", a.reference),
            ("SIMULATOR", a.simulator),
            ("NPU", a.npu),
        )
        if on
    ]
    ok = True
    for stage in stages:
        label = stage if stage == "REFERENCE" else f"{stage} ({a.chip_type}/{a.npu_mode})"
        try:
            if a.load_axmodel is not None and stage != "REFERENCE":
                from axera_air.runtime.loaded_model import load_axmodel as _load_axmodel

                print(f"[enc] {label}: load axmodel {a.load_axmodel}", flush=True)
                compiled = _load_axmodel(a.load_axmodel, run_mode=stage)
            else:
                torch._dynamo.reset()
                options = {"weight_mode": "constant", "run_mode": stage}
                if stage != "REFERENCE":
                    options["chip_type"] = a.chip_type
                    options.update(extra_options)
                compiled = torch.compile(compile_model, backend="axera", fullgraph=True, options=options)
            t0 = time.time()
            with torch.no_grad():
                got = compiled(x_fp32)
            got = tuple(got) if isinstance(got, (tuple, list)) else (got,)
            line = f"[enc] {label} — {time.time() - t0:.1f}s latent {tuple(got[0].shape)}"
            diff = got[0].float() - expected.float()
            rel = diff.pow(2).mean().sqrt().item() / expected.float().pow(2).mean().sqrt().item()
            line += f" max_abs_diff={diff.abs().max().item():.3e} rel_rms={rel:.3e}"
            # bf16 emulation rounds every intermediate; only a structural
            # break reaches 5% relative rms (fp32 sits near 1e-6).
            if not a.no_gate and rel > 0.05:
                ok = False
                line += " (GATE FAIL)"
            print(line, flush=True)
            # real-input scoring for the executed graph output (compile-only
            # returns dummy zeros — nothing to score)
            if a.audio is not None and not a.compile_only:
                got_rows = got[0].float().transpose(1, 2).reshape(-1, got[0].shape[1])
                m = _snr_corr(got_rows, ref_rows)
                print(f"[enc] {label} rows vs eager fp32: {_fmt(m)}", flush=True)
        except Exception as exc:
            import traceback

            print(f"[enc] {label} FAILED: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            ok = False

    if a.dump_axmodel and a.dump_axmodel.is_file():
        print(
            f"[enc] axmodel saved: {a.dump_axmodel} " f"({a.dump_axmodel.stat().st_size / 1e6:.1f} MB)",
            flush=True,
        )

    # ---- board payload -----------------------------------------------------
    if a.dump_payload:
        import numpy as np

        a.dump_payload.mkdir(parents=True, exist_ok=True)
        np.savez(
            a.dump_payload / "payload.npz",
            input_0=x_fp32.numpy().astype(np.float32),
            ref_rows_0=ref_rows.numpy().astype(np.float32),
        )
        meta = {
            "dtype": str(dtype).replace("torch.", ""),
            "tokens": tokens,
            "graph": "full",  # conv_in + (z-mean)/std tail in-graph
            "chip_type": a.chip_type,
            "npu_mode": a.npu_mode,
            "input_shape": list(x_fp32.shape),
            "fixed_samples": FIXED_SAMPLES,
            "fixed_steps": FIXED_STEPS,
            "sample_rate": 32000,
        }
        (a.dump_payload / "meta.json").write_text(json.dumps(meta, indent=1))
        print(f"[enc] payload written to {a.dump_payload}", flush=True)

    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
