#!/usr/bin/env python3
"""Host 预编译 TE LLM 内核 (flash prefill 256 / mlp / llm_residual) — 无 NPU, 只落 axmodel cache.

按 compile_qwen_vit_host.py 同款手法: patch KernelBuilder.__call__ 为 compile-only,
然后直接调用引擎侧 wrapper (flash_attention / mlp / run_minimax_h3_llm_residual_add),
让它们按真实 ABI 组装参数 —— 权重值为占位 (shape/dtype 才进图 hash), 用形状忠实的
合成单层 nvfp4-awq safetensors 让 ComfyNvFp4Checkpoint 原样解析 (零 ABI 猜测)。

几何契约 (镜像 h3_text_llm, max_seq_len=8192):
  chunk 256 tokens, one prefill graph for every history count and tail
  per-layer KV pool [32, 2, 256, 8, 128] bf16 (pool_pages = 8192/256)
  M-RoPE: section (24,20,20), interleaved, scaling = 128^-0.5

用法 (host):
  RUN_MODE=BRUN TORCH_DEVICE_BACKEND_AUTOLOAD=0 \\
  PYTHONPATH=<repo>/axnn:<repo>/ax-kernels:<repo>/sgl-kernel-axera/python \\
  python tools/minimax_h3/compile_te_llm_host.py [OUT_DIR]
"""
import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from sglang_paths import text_encoder_directory

assert os.environ.get("RUN_MODE") == "BRUN", "必须 RUN_MODE=BRUN (builder 装饰器 import 时读取)"
assert os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") == "0", "主机无 NPU, AUTOLOAD 必须为 0"

SYNTH = Path(os.environ.get("TE_SYNTH_CKPT", "/tmp/te_llm_synth_layer0.safetensors"))

_MAX_SEQ = 8192
_CHUNK = 256
_KV_HEADS, _HEAD_DIM, _HIDDEN, _INTERMEDIATE = 8, 128, 5120, 25600
_SCALING = _HEAD_DIM**-0.5

NVFP4_MARKER = b'{"format": "nvfp4", "full_precision_matrix_mult": true}'


def synth_layer0_ckpt(path: Path) -> None:
    """形状忠实的 layer-0 nvfp4-awq 合成 checkpoint (值随机, 只为 shape/dtype 进 hash)."""
    if path.exists():
        print(f"[synth] reuse {path}", flush=True)
        return
    from safetensors.torch import save_file

    def proj(name, n_out, k_in):
        return {
            f"{name}.weight": torch.randint(0, 255, (n_out, k_in // 2), dtype=torch.uint8),
            f"{name}.weight_scale": torch.from_numpy(
                np.random.randint(0, 127, (n_out, k_in // 16), dtype=np.uint8)
            ).view(torch.float8_e4m3fn),
            f"{name}.weight_scale_2": torch.tensor([1.0], dtype=torch.float32),
            f"{name}.comfy_quant": torch.frombuffer(bytearray(NVFP4_MARKER), dtype=torch.uint8).clone(),
        }

    tensors = {}
    tensors.update(proj("model.layers.0.self_attn.q_proj", 8192, _HIDDEN))
    tensors.update(proj("model.layers.0.self_attn.k_proj", _KV_HEADS * _HEAD_DIM, _HIDDEN))
    tensors.update(proj("model.layers.0.self_attn.v_proj", _KV_HEADS * _HEAD_DIM, _HIDDEN))
    tensors.update(proj("model.layers.0.self_attn.o_proj", _HIDDEN, 8192))
    tensors["model.layers.0.self_attn.o_proj.pre_quant_scale"] = torch.ones(8192, dtype=torch.bfloat16)
    tensors["model.layers.0.input_layernorm.weight"] = torch.ones(_HIDDEN, dtype=torch.bfloat16)
    tensors["model.layers.0.self_attn.q_norm.weight"] = torch.ones(_HEAD_DIM, dtype=torch.bfloat16)
    tensors["model.layers.0.self_attn.k_norm.weight"] = torch.ones(_HEAD_DIM, dtype=torch.bfloat16)
    tensors.update(proj("model.layers.0.mlp.gate_proj", _INTERMEDIATE, _HIDDEN))
    tensors.update(proj("model.layers.0.mlp.up_proj", _INTERMEDIATE, _HIDDEN))
    tensors.update(proj("model.layers.0.mlp.down_proj", _HIDDEN, _INTERMEDIATE))
    tensors["model.layers.0.mlp.down_proj.pre_quant_scale"] = torch.ones(_INTERMEDIATE, dtype=torch.bfloat16)
    tensors["model.layers.0.post_attention_layernorm.weight"] = torch.ones(_HIDDEN, dtype=torch.bfloat16)
    save_file(tensors, str(path))
    print(f"[synth] wrote {path} ({len(tensors)} tensors)", flush=True)


def compile_only_patches() -> None:
    """KernelBuilder.__call__ -> compile-only; ensure_brun_session -> no-op.

    另给 torch.Tensor 补 memory_type=DDR 的 shim: 上游内核按板端语义检查
    ``x.memory_type == ax.MemoryType.DDR`` 决定是否 load_tile, host CPU 张量没有
    该属性; 声明为 DDR 使记录的图与板端一致 (load_tile 路径被采纳).
    """
    import axnn.dsl as _ax
    from axnn.dsl.builder_ import KernelBuilder

    def _compile_call(self, *args, **kwargs):
        path = self.compile(*args, **kwargs)
        print(f"[axmodel] compiled: {path}", flush=True)
        return path

    KernelBuilder.__call__ = _compile_call
    torch.Tensor.memory_type = property(lambda self: _ax.MemoryType.DDR)
    import sgl_kernel_axera.runtime as _rt

    _rt.ensure_brun_session = lambda: None
    print("[compile-only] patched", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=Path.home() / ".cache/axdsl/e2e_te_llm_host")
    parser.add_argument("--flash-only", action="store_true")
    parser.add_argument(
        "--phase1-baseline-pages",
        type=int,
        metavar="K",
        help="validation only: compile the compact [K] table for a phase-1 A/B replay",
    )
    parser.add_argument("--max-seq-len", type=int, default=_MAX_SEQ)
    args = parser.parse_args()
    if args.max_seq_len < 1:
        parser.error("--max-seq-len must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    synth_layer0_ckpt(SYNTH)
    compile_only_patches()

    # h3_text_llm 运行库经合成包挂载 (板上同手法; 主机无完整 sglang 安装)
    import types

    _pkg = types.ModuleType("h3_axera_runtime")
    _pkg.__path__ = [str(text_encoder_directory())]
    sys.modules.setdefault("h3_axera_runtime", _pkg)
    from h3_axera_runtime.comfy_nvfp4 import ComfyNvFp4Checkpoint
    from h3_axera_runtime.h3_text_llm import (
        _MIN_PAGED_GATHER_PAGES,
        _MROPE_INTERLEAVED,
        _MROPE_SECTION,
        prefill_chunk_metadata,
        rotary_tables,
    )

    import gc

    import sgl_kernel_axera
    from sgl_kernel_axera import mlp as sgl_mlp
    from sgl_kernel_axera.attention.flash_attn import flash_attention
    from sgl_kernel_axera.minimax_h3 import run_minimax_h3_llm_residual_add
    from axnn.dsl.builder_ import KernelBuilder

    for obj in gc.get_objects():
        if isinstance(obj, KernelBuilder):
            obj.cache_path = args.out

    ckpt = ComfyNvFp4Checkpoint(str(SYNTH))
    staged = ckpt.layer_weights(0)
    cos, sin = rotary_tables(args.max_seq_len)
    cos, sin = cos.contiguous(), sin.contiguous()
    attn_weights = {k: v for k, v in staged.items() if k != "mlp"}
    attn_weights["cos"] = cos
    attn_weights["sin"] = sin
    attn_weights["mrope_section"] = _MROPE_SECTION
    attn_weights["mrope_interleaved"] = _MROPE_INTERLEAVED

    pool_pages = max(-(-args.max_seq_len // _CHUNK), _MIN_PAGED_GATHER_PAGES)
    if args.phase1_baseline_pages is not None and not 1 <= args.phase1_baseline_pages < pool_pages:
        parser.error("--phase1-baseline-pages must be in [1, pool_pages)")
    paged = torch.zeros((pool_pages, 2, _CHUNK, _KV_HEADS, _HEAD_DIM), dtype=torch.bfloat16)
    x = torch.zeros((1, _CHUNK, _HIDDEN), dtype=torch.bfloat16)
    positions = torch.zeros((3, _CHUNK), dtype=torch.int32)
    out_buf = torch.zeros_like(x)

    flash_attention(
        x,
        attn_weights,
        output=out_buf,
        cache=paged,
        **prefill_chunk_metadata(
            positions, 0, torch.arange(args.phase1_baseline_pages or pool_pages, dtype=torch.int32)
        ),
        residual=None,
        has_mrope=True,
        mrope_section=_MROPE_SECTION,
        mrope_interleaved=_MROPE_INTERLEAVED,
        core_num=4,
    )
    if args.flash_only:
        return

    # ---- 3. mlp (nvfp4 gate/up/down + norm, caller-owned output) ----
    mlp_flat = staged["mlp"]
    mlp_inputs = SimpleNamespace(
        x=out_buf, residual=None, input_permutation=torch.zeros((1,), dtype=torch.int64), **mlp_flat
    )
    try:
        sgl_mlp(mlp_inputs, torch.zeros_like(x), core_num=4)
    except Exception as exc:
        print(f"[mlp] wrapper post-compile exception (expected): {type(exc).__name__}: {exc}", flush=True)

    # ---- 4. llm_residual (deepstack 加法): 行数 = 各 chunk 的 visual 行跨度,
    #     38k 口径下为 {252, 256, 244} 三个唯一形状 (2026-11-25 ai01 板端实测集合) ----
    for n_vis in (_CHUNK, 252, 244):
        rows = torch.zeros((n_vis, _HIDDEN), dtype=torch.bfloat16)
        try:
            run_minimax_h3_llm_residual_add(rows, rows.clone(), rows.clone(), core_num=4)
        except Exception as exc:
            print(
                f"[residual {n_vis}] wrapper post-compile exception (expected): " f"{type(exc).__name__}: {exc}",
                flush=True,
            )

    print(f"cache dir: {args.out}", flush=True)
    for f in sorted(args.out.glob("*.axmodel")):
        print(f"[axmodel] {f.name} ({f.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
