"""Numpy-in/out AX8860 board runner for the encoder axmodel.

Runs the FULL-graph encoder axmodel through
``axera_air.runtime.npu_executor.NPUExecutor`` (numpy in/out) on the deployed
venv (torch + the E2E tree on PYTHONPATH, the same environment as the rest of
the serving stack).  The graph consumes the waveform ``[B, 1, FIXED_SAMPLES]``
fp32 as-is (conv_in in-graph) and emits the ``(z-mean)/std``-normalized
latent — the host does zero encoder math; rows are a view-only
transpose/reshape away.  Payload is the ``payload.npz`` produced by the build
entry (inputs + eager-fp32 reference rows).  Saves ``rows_<i>.npz`` per
condition::

    python3 audio_vae_encoder_board_np.py --axmodel audio_vae_encoder.axmodel \
        --payload payload.npz --save-rows rows_out
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import onnx


def _load_npu_executor():
    """Import NPUExecutor lazily: it CDLLs libaxcl_rt at module import."""
    from axera_air.runtime.npu_executor import NPUExecutor

    return NPUExecutor


def _tensor_specs(value_infos):
    specs = []
    for vi in value_infos:
        tt = vi.type.tensor_type
        shape = tuple(d.dim_value for d in tt.shape.dim)
        specs.append((vi.name, shape, onnx.helper.tensor_dtype_to_np_dtype(tt.elem_type)))
    return specs


def npz_load(path: Path, prefix: str = "") -> dict:
    with np.load(path) as data:
        return {k: data[k] for k in data.files if k.startswith(prefix)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--axmodel", type=Path, required=True)
    p.add_argument("--payload", type=Path, required=True)
    p.add_argument("--save-rows", type=Path, required=True)
    p.add_argument("--runs", type=int, default=1)
    a = p.parse_args()

    payload = npz_load(a.payload)
    proto = onnx.ModelProto()
    proto.ParseFromString(a.axmodel.read_bytes())
    in_specs = _tensor_specs(proto.graph.input)
    out_specs = _tensor_specs(proto.graph.output)
    for name, shape, dtype in in_specs:
        print(f"[np-board] input  {name}: {shape} {dtype}", flush=True)
    for name, shape, dtype in out_specs:
        print(f"[np-board] output {name}: {shape} {dtype}", flush=True)

    executor = _load_npu_executor()(
        a.axmodel.read_bytes(),
        device_id=None,
        use_async=None,
        output_meta={name: (shape, dtype) for name, shape, dtype in out_specs},
    )
    executor.load()

    in_name = in_specs[0][0]

    a.save_rows.mkdir(parents=True, exist_ok=True)
    for index in sorted(int(k.rsplit("_", 1)[1]) for k in payload if k.startswith("input_")):
        # waveform in, normalized latent out — no host math at all
        feat = payload[f"input_{index}"].astype(in_specs[0][2])
        got = None
        for run in range(max(a.runs, 1)):
            t0 = time.time()
            result = executor.run({in_name: feat})
            got = list(result.values())[0].astype(np.float32)
            print(
                f"[np-board] cond {index} run {run}: {time.time() - t0:.2f}s " f"latent {got.shape}",
                flush=True,
            )
        # output already normalized: rows are a view away
        rows = got.transpose(0, 2, 1).reshape(-1, got.shape[1])
        np.savez(a.save_rows / f"rows_{index}.npz", rows=rows.astype(np.float32), latent=got)
        ref_key = f"ref_rows_{index}"
        if ref_key in payload:
            ref = payload[ref_key].astype(np.float32)
            err = rows - ref
            snr = 10.0 * np.log10((ref**2).sum() / (err**2).sum())
            corr = np.corrcoef(rows.ravel(), ref.ravel())[0, 1]
            print(
                f"[np-board] cond {index} rows vs GPU dump: SNR {snr:.2f} dB "
                f"corr {corr:.6f} max_abs {np.abs(err).max():.3e}",
                flush=True,
            )
    executor.unload()
    print("[np-board] done", flush=True)


if __name__ == "__main__":
    main()
