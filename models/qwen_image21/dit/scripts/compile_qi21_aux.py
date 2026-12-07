#!/usr/bin/env python3
"""Compile Qwen-Image-2.1 auxiliary NPU kernels (img_in, norm_proj_out) to .axmodel files.

Usage:
  compile_qi21_aux.py --sizes 4096,16384 --out /data2/qsmall/qimg21/dit/output/axmodels_aux
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

HIDDEN = 4096
LATENT_CH = 64


def compile_aux(sizes: list[int], out_dir: Path, core_num: int = 4) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = out_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    os.environ["RUN_MODE"] = "BRUN"

    import axnn.dsl as ax
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.ctx import ctx as dsl_ctx
    from sgl_kernel_axera.qwen_image21 import kernels as K

    ax.init(chip_num=1, core_num=core_num)
    for b in (K.qwen_image21_dit_img_in_kernel, K.qwen_image21_dit_norm_proj_out_kernel):
        b.run_mode = ax.RunMode.BRUN
        b.enable_cache = True
        b.cache_path = out_dir
        b.dump_path = out_dir / "compile_dumps" / f"{b.func.__name__}_pid{os.getpid()}"
        b.dump_path.mkdir(parents=True, exist_ok=True)

    original_call = KernelBuilder.__call__
    original_session = K.ensure_brun_session
    K.ensure_brun_session = lambda *a, **kw: None

    results: list[dict] = []
    current_info: dict = {}

    def compile_only(self, *launch_args, **launch_kwargs):
        t0 = time.time()
        self.process_io(*launch_args, **launch_kwargs)
        self._initialize_cache_metadata(using_compile_api=True)
        self._enable_cross_block_idma_prefetch = (
            os.getenv("ENABLE_CROSS_BLOCK_IDMA_PREFETCH", "1") == "1"
        )
        key = self.gen_cache_key()
        chip_ctx = dsl_ctx.sub_ctxs[dsl_ctx.chip_id][-1]
        signature = {
            "inputs": [
                {"name": name, "shape": list(chip_ctx.inputs[name].shape), "dtype": str(chip_ctx.inputs[name].dtype)}
                for name in chip_ctx.input_names
            ],
            "outputs": [
                {"name": name, "shape": list(chip_ctx.outputs[name].shape), "dtype": str(chip_ctx.outputs[name].dtype)}
                for name in chip_ctx.output_names
            ],
        }
        path = self._cache_model_path(key)
        self._cache_key = key
        reused = path.exists()
        if reused:
            dt = time.time() - t0
            print(f"[aux] reuse {current_info['name']} ({path.stat().st_size} B)", flush=True)
        else:
            chip_ctx = dsl_ctx.sub_ctxs[dsl_ctx.chip_id][-1]
            chip_ctx.tensors.clear()
            chip_ctx.inputs.clear()
            chip_ctx.outputs.clear()
            chip_ctx.ddr_tensor.clear()
            path = Path(self.compile(*launch_args, **launch_kwargs))
            dt = time.time() - t0
            print(f"[aux] built {current_info['name']} -> {path.name} ({path.stat().st_size} B, {dt:.1f}s)", flush=True)

        alias = out_dir / f"{current_info['name']}.axmodel"
        if alias.is_symlink() or alias.exists():
            alias.unlink()
        alias.symlink_to(path.name)

        entry = dict(current_info)
        entry.update({
            "kernel": self.func.__name__,
            "file": path.name,
            "alias": alias.name,
            "path": str(path),
            "bytes": path.stat().st_size,
            "cache_key": key,
            "compile_seconds": round(dt, 2),
            "reused": reused,
            "core_num": core_num,
            "signature": signature,
        })
        (meta_dir / f"{current_info['name']}.json").write_text(json.dumps(entry, indent=2))
        results.append(entry)
        return None

    KernelBuilder.__call__ = compile_only
    try:
        w_in = torch.zeros((HIDDEN, LATENT_CH), dtype=torch.bfloat16)
        w_out = torch.zeros((LATENT_CH, HIDDEN), dtype=torch.bfloat16)
        s_out = torch.ones((HIDDEN,), dtype=torch.bfloat16)
        for s in sizes:
            current_info = {"name": f"img_in_s{s}", "mode": "img_in", "s_tokens": s}
            x_in = torch.zeros((s, LATENT_CH), dtype=torch.bfloat16)
            K.run_qwen_image21_dit_img_in(x_in, w_in, core_num=core_num)

            current_info = {"name": f"norm_proj_out_s{s}", "mode": "norm_proj_out", "s_tokens": s}
            x_h = torch.zeros((s, HIDDEN), dtype=torch.bfloat16)
            K.run_qwen_image21_dit_norm_proj_out(x_h, s_out, w_out, core_num=core_num)
    finally:
        KernelBuilder.__call__ = original_call
        K.ensure_brun_session = original_session

    entries = [json.loads(p.read_text()) for p in sorted(meta_dir.glob("*.json"))]
    total_bytes = sum(e["bytes"] for e in entries)
    manifest = {
        "count": len(entries),
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / (1024 * 1024), 3),
        "models": entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[aux-manifest] {len(entries)} models ({manifest['total_mib']} MiB) -> {out_dir / 'manifest.json'}", flush=True)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="1024,2560,4096,4352,9472,16384,16896")
    ap.add_argument("--out", default="/data2/qsmall/qimg21/dit/output/axmodels_aux")
    ap.add_argument("--core-num", type=int, default=4)
    args = ap.parse_args()
    sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
    compile_aux(sizes, Path(args.out), core_num=args.core_num)
