"""Compile Qwen-Image-2.1 DiT prefill/target block kernels to AX8860 .axmodel files.

Usage examples:
  compile_qi21_axmodels.py --spec prefill:4352 --out /data2/qsmall/qimg21/dit/output/axmodels
  compile_qi21_axmodels.py --spec target:4096:256:r64 --out /data2/qsmall/qimg21/dit/output/axmodels
  compile_qi21_axmodels.py --merge-manifest --out /data2/qsmall/qimg21/dit/output/axmodels
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch


HIDDEN = 4096
HEAD_CNT = 32
HEAD_DIM = 128
FFN = 12288
CORE_NUM = 4


def parse_spec(spec: str) -> dict:
    parts = spec.strip().split(":")
    mode = parts[0]
    lora_rank = 0
    if parts[-1].startswith("r") and parts[-1][1:].isdigit():
        lora_rank = int(parts[-1][1:])
        parts = parts[:-1]
    if mode == "prefill":
        assert len(parts) == 2, f"Bad prefill spec: {spec}"
        s_prefill = int(parts[1])
        name = f"prefill_s{s_prefill}" + (f"_r{lora_rank}" if lora_rank else "")
        return {
            "spec": spec,
            "name": name,
            "mode": "prefill",
            "s_prefill": s_prefill,
            "lora_rank": lora_rank,
        }
    elif mode == "target":
        assert len(parts) == 3, f"Bad target spec: {spec}"
        s_target = int(parts[1])
        s_prefix = int(parts[2])
        name = f"target_t{s_target}_p{s_prefix}" + (f"_r{lora_rank}" if lora_rank else "")
        return {
            "spec": spec,
            "name": name,
            "mode": "target",
            "s_target": s_target,
            "s_prefix": s_prefix,
            "lora_rank": lora_rank,
        }
    else:
        raise ValueError(f"Unknown mode in spec: {spec}")


def dummy_nvfp4_weights():
    def mk(oc: int, ic: int):
        w = torch.zeros((oc, ic // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        s1 = torch.zeros((oc, ic // 16), dtype=torch.uint8).view(torch.float8_e4m3fn)
        s2 = torch.ones((1,), dtype=torch.float32)
        return w, s1, s2

    qkv_w, qkv_s1, qkv_s2 = mk(3 * HIDDEN, HIDDEN)
    out_w, out_s1, out_s2 = mk(HIDDEN, HIDDEN)
    fc1_w, fc1_s1, fc1_s2 = mk(2 * FFN, HIDDEN)
    fc2_w, fc2_s1, fc2_s2 = mk(HIDDEN, FFN)
    return {
        "qkv_weight": qkv_w,
        "qkv_scale": qkv_s1,
        "qkv_scale2": qkv_s2,
        "q_norm_weight": torch.ones((HEAD_DIM,), dtype=torch.bfloat16),
        "k_norm_weight": torch.ones((HEAD_DIM,), dtype=torch.bfloat16),
        "out_weight": out_w,
        "out_scale": out_s1,
        "out_scale2": out_s2,
        "fc1_weight": fc1_w,
        "fc1_scale": fc1_s1,
        "fc1_scale2": fc1_s2,
        "fc2_weight": fc2_w,
        "fc2_scale": fc2_s1,
        "fc2_scale2": fc2_s2,
    }


def dummy_lora_weights(rank: int) -> dict:
    if rank <= 0:
        return {}
    return {
        "lora_a_qkv": torch.zeros((rank, HIDDEN), dtype=torch.bfloat16),
        "lora_b_qkv": torch.zeros((3 * HIDDEN, rank), dtype=torch.bfloat16),
        "lora_a_out": torch.zeros((rank, HIDDEN), dtype=torch.bfloat16),
        "lora_b_out": torch.zeros((HIDDEN, rank), dtype=torch.bfloat16),
        "lora_a_fc1": torch.zeros((rank, HIDDEN), dtype=torch.bfloat16),
        "lora_b_fc1": torch.zeros((2 * FFN, rank), dtype=torch.bfloat16),
        "lora_a_fc2": torch.zeros((rank, FFN), dtype=torch.bfloat16),
        "lora_b_fc2": torch.zeros((HIDDEN, rank), dtype=torch.bfloat16),
    }


def merge_manifest(out_dir: Path) -> None:
    meta_dir = out_dir / "meta"
    entries = []
    if meta_dir.exists():
        for p in sorted(meta_dir.glob("*.json")):
            entries.append(json.loads(p.read_text()))
    total_bytes = sum(e["bytes"] for e in entries)
    manifest = {
        "count": len(entries),
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / (1024 * 1024), 3),
        "models": entries,
    }
    tmp_m = out_dir / f"manifest.json.tmp.{os.getpid()}"
    tmp_m.write_text(json.dumps(manifest, indent=2))
    tmp_m.replace(out_dir / "manifest.json")
    print(f"[manifest] merged {len(entries)} entries ({manifest['total_mib']} MiB) -> {out_dir / 'manifest.json'}", flush=True)


def compile_specs(specs: list[dict], out_dir: Path, core_num: int = 4) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = out_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    os.environ["RUN_MODE"] = "BRUN"

    import axnn.dsl as ax
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.ctx import ctx as dsl_ctx
    from sgl_kernel_axera.qwen_image21 import kernels as K

    ax.init(chip_num=1, core_num=core_num)
    builders = [v for v in vars(K).values() if isinstance(v, KernelBuilder)]
    for b in builders:
        b.run_mode = ax.RunMode.BRUN
        b.enable_cache = True
        b.cache_path = out_dir
        b.dump_path = out_dir / "compile_dumps" / f"{b.func.__name__}_pid{os.getpid()}"
        b.dump_path.mkdir(parents=True, exist_ok=True)

    original_call = KernelBuilder.__call__
    original_session = K.ensure_brun_session
    K.ensure_brun_session = lambda: None

    w = dummy_nvfp4_weights()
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
            print(f"[compile] reuse {current_info['name']} ({self.func.__name__}) {key[:12]} {path.stat().st_size} B", flush=True)
        else:
            chip_ctx = dsl_ctx.sub_ctxs[dsl_ctx.chip_id][-1]
            chip_ctx.tensors.clear()
            chip_ctx.inputs.clear()
            chip_ctx.outputs.clear()
            chip_ctx.ddr_tensor.clear()
            path = Path(self.compile(*launch_args, **launch_kwargs))
            dt = time.time() - t0
            print(f"[compile] built {current_info['name']} -> {path.name} ({path.stat().st_size} B, {dt:.1f}s)", flush=True)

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
        for info in specs:
            current_info = info
            lora = dummy_lora_weights(info["lora_rank"])
            if info["mode"] == "prefill":
                s_pre = info["s_prefill"]
                x = torch.zeros((s_pre, HIDDEN), dtype=torch.bfloat16)
                s1 = torch.ones((2, HIDDEN), dtype=torch.bfloat16)
                g1 = torch.zeros((2, HIDDEN), dtype=torch.bfloat16)
                s2 = torch.ones((2, HIDDEN), dtype=torch.bfloat16)
                g2 = torch.zeros((2, HIDDEN), dtype=torch.bfloat16)
                mod_idx = torch.zeros((s_pre,), dtype=torch.int32)
                rke = torch.ones((s_pre,), dtype=torch.int32)
                rope = torch.zeros((s_pre, HEAD_DIM), dtype=torch.bfloat16)
                K.run_qwen_image21_dit_prefill_block(
                    x, s1, g1, s2, g2, mod_idx, rke, rope,
                    **w, core_num=core_num, **lora,
                )
            else:
                s_tgt = info["s_target"]
                s_pfx = info["s_prefix"]
                local_heads = HEAD_CNT // core_num
                x = torch.zeros((s_tgt, HIDDEN), dtype=torch.bfloat16)
                s1 = torch.ones((HIDDEN,), dtype=torch.bfloat16)
                g1 = torch.zeros((HIDDEN,), dtype=torch.bfloat16)
                s2 = torch.ones((HIDDEN,), dtype=torch.bfloat16)
                g2 = torch.zeros((HIDDEN,), dtype=torch.bfloat16)
                k_pre = torch.zeros((core_num, local_heads, s_pfx, HEAD_DIM), dtype=torch.bfloat16)
                v_pre = torch.zeros((core_num, local_heads, s_pfx, HEAD_DIM), dtype=torch.bfloat16)
                rope = torch.zeros((s_tgt, HEAD_DIM), dtype=torch.bfloat16)
                K.run_qwen_image21_dit_target_block(
                    x, s1, g1, s2, g2, k_pre, v_pre, min(64, s_pfx), s_tgt, rope,
                    **w, core_num=core_num, **lora,
                )
    finally:
        KernelBuilder.__call__ = original_call
        K.ensure_brun_session = original_session
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", action="append", default=[], help="Spec e.g. prefill:4352 or target:4096:256[:r64|r128]")
    parser.add_argument("--out", default="/data2/qsmall/qimg21/dit/output/axmodels")
    parser.add_argument("--core-num", type=int, default=4)
    parser.add_argument("--merge-manifest", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out)
    if args.spec:
        specs = [parse_spec(s) for s in args.spec]
        compile_specs(specs, out_dir, core_num=args.core_num)
    if args.merge_manifest or args.spec:
        merge_manifest(out_dir)


if __name__ == "__main__":
    main()
