#!/usr/bin/env python3
"""板端 H3 Text Encoder 全链 (38k/5s 任务): keyframe PNG + input_ids -> context [1938,5376].

阶段:
  1. 像素预处理 (comfy 复刻, 与 GPU dump 逐位一致: lanczos→bilinear→±0.5→时序复制→patchify)
  2. ViT 4 段 axmodel 链 (NPU4) -> merger [1008,5120] + deepstack 3×
  3. embedding 查表 + merger splice (host)
  4. LLM 50 层 prefill (flash+mlp 内核, NPU4)
  5. token refiner (host CPU, 纯 torch) -> context [1938,5376]

板端用法:
  RUN_MODE=BRUN H3_TE_CKPT=$DATA/te_nvfp4/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
  H3_TE_IN=$DATA/board_payload/ref38k_8step/te_input_ids.pt \
  H3_VIT_DIR=$DATA/vit_axmodels python run_te_board_38k.py
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch_axera  # noqa: F401  (registers the "axera" device; AUTOLOAD=0 launches)
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# TE 运行库 (comfy_nvfp4 / weights / h3_text_llm) 的归宿是 serving 侧
# sglang_axera/python/sglang/multimodal_gen/runtime/models/encoders/minimax_h3_qwen3vl_axera/ —— 最终 H3 端到端走 serving 路径,
# 引擎从 sglang 包内正常 import。本板端驱动无完整 sglang 安装, 不能 import sglang 包,
# 故只把 axera 目录挂成合成包使用 (与上游 test/manual 的 stub 手法同族):
import types  # noqa: E402

from sglang_paths import text_encoder_directory  # noqa: E402

_axera_dir = text_encoder_directory()
_pkg = types.ModuleType("h3_axera_runtime")
_pkg.__path__ = [str(_axera_dir)]
sys.modules.setdefault("h3_axera_runtime", _pkg)
from h3_axera_runtime.comfy_nvfp4 import ComfyNvFp4Checkpoint  # noqa: E402
from h3_axera_runtime.h3_text_llm import H3TextLLMAxera  # noqa: E402
from token_refiner_torch import TokenRefinerTorch  # noqa: E402

DATA = os.environ.get("H3_BOARD_DATA", "/home/ai03/lihongjie_h3/data")
CKPT = os.environ.get("H3_TE_CKPT", f"{DATA}/te_nvfp4/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
TE_IN = os.environ.get("H3_TE_IN", f"{DATA}/board_payload/ref38k_8step/te_input_ids.pt")
IMG = os.environ.get("H3_TE_IMAGE", f"{DATA}/keyframe_4a3a90bf.png")
VIT_DIR = os.environ.get("H3_VIT_DIR", f"{DATA}/vit_axmodels")
OUT = os.environ.get("H3_TE_OUT", f"{DATA}/board_out38k/te")
PAYLOAD = os.environ.get("H3_PAYLOAD", f"{DATA}/board_payload/dit_fp8block")
WIDTH, HEIGHT = 1344, 768
PS, TPS, MS = 16, 2, 2
IMAGE_TOKEN_ID = 151655


def preprocess_keyframe(path):
    """comfy 复刻: /255 → lanczos(common_upscale, uint8 round-trip) → (bilinear 恒等) → ±0.5 → patchify."""
    arr = np.array(Image.open(path).convert("RGB"))
    x = torch.from_numpy(arr).float().div_(255.0)[None]  # [1,H,W,C]
    # common_upscale lanczos: float→uint8→PIL→float
    pil = Image.fromarray(np.clip(255.0 * x[0].numpy(), 0, 255).astype(np.uint8))
    pil = pil.resize((WIDTH, HEIGHT), resample=Image.Resampling.LANCZOS)
    img = torch.from_numpy(np.array(pil).astype(np.float32) / 255.0)[None]  # [1,H,W,C]
    factor = PS * MS
    h_bar = round(img.shape[1] / factor) * factor
    w_bar = round(img.shape[2] / factor) * factor
    im = F.interpolate(
        img.permute(0, 3, 1, 2)[0].unsqueeze(0), size=(h_bar, w_bar), mode="bilinear", align_corners=False
    ).squeeze(
        0
    )  # [3,H,W]
    im = (im - 0.5) / 0.5
    gh, gw = h_bar // PS, w_bar // PS
    pv = im.unsqueeze(0).repeat(TPS, 1, 1, 1)  # [2,3,H,W]
    patches = pv.reshape(TPS, 3, gh // MS, MS, PS, gw // MS, MS, PS)
    patches = patches.permute(2, 5, 3, 6, 1, 0, 4, 7)
    flat = patches.reshape(gh * gw, 3 * TPS * PS * PS)  # [4032,1536]
    return flat, torch.tensor([[1, gh, gw]])


def forbid_board_compile() -> dict:
    """交付红线: 板端禁止重编译。

    KernelBuilder._compile_graph 只在 BRUN cache-miss 分支被调用 (builder_.py
    compile_and_execute_by_brun), patch 成硬报错 = 板端物理上无法编译。
    同时返回 ~/.cache/axdsl 的 *.axmodel 快照 (path → mtime_ns), 供运行后审计
    是否有任何新 axmodel 产生 (兜住绕过该类的编译路径)。
    H3_ALLOW_BOARD_COMPILE=1 可显式放行 (仅调试用)。
    """
    import pathlib

    from axnn.dsl.builder_ import KernelBuilder

    def _no_compile(self, *args, **kwargs):
        name = getattr(getattr(self, "func", None), "__name__", "<unknown>")
        raise RuntimeError(
            f"BOARD-SIDE COMPILE FORBIDDEN (delivery requirement): kernel '{name}' "
            f"missed the axmodel cache ({self._cache_file_path(self._cache_key)}); "
            f"host-precompile this variant (tools/minimax_h3/compile_*_host.py) and push it"
        )

    KernelBuilder._compile_graph = _no_compile
    root = pathlib.Path.home() / ".cache" / "axdsl"
    if not root.is_dir():
        return {}
    return {str(p): p.stat().st_mtime_ns for p in root.rglob("*.axmodel")}


def audit_no_board_compile(snapshot: dict) -> dict:
    """对比运行前快照: 任何新增/改动的 axmodel 都算违规。"""
    import pathlib

    root = pathlib.Path.home() / ".cache" / "axdsl"
    changed = []
    if root.is_dir():
        for p in root.rglob("*.axmodel"):
            if str(p) not in snapshot or p.stat().st_mtime_ns != snapshot[str(p)]:
                changed.append(str(p))
    return {"new_or_modified_axmodels": sorted(changed), "violation": bool(changed)}


def main():
    os.makedirs(OUT, exist_ok=True)
    metrics = {"timings": {}, "cmm_samples": []}
    t0 = time.time()

    # ---- 0. 交付红线: 默认禁止板端编译 ----
    allow_compile = os.environ.get("H3_ALLOW_BOARD_COMPILE") == "1"
    if allow_compile:
        print("[te] WARNING: H3_ALLOW_BOARD_COMPILE=1, board-side compile allowed (debug)", flush=True)
        cache_snapshot = {}
    else:
        cache_snapshot = forbid_board_compile()
        print(f"[te] board-compile gate armed ({len(cache_snapshot)} cached axmodels snapshotted)", flush=True)

    d = torch.load(TE_IN, weights_only=False)
    ids = d["input_ids"].reshape(-1)
    grid = d["image_grid_thw"]
    metrics["n_tokens"] = int(ids.numel())

    # ---- 1. 像素预处理 ----
    px, grid_calc = preprocess_keyframe(IMG)
    assert tuple(grid_calc[0].tolist()) == tuple(grid[0].tolist()), (grid_calc, grid)
    metrics["timings"]["vit_preprocess_s"] = round(time.time() - t0, 2)
    print(f"[te] pixels {tuple(px.shape)} grid {grid_calc[0].tolist()} ({time.time()-t0:.1f}s)", flush=True)

    # ---- 2. LLM 常驻化: KV pool + 13GB 权重必须先于 ViT staging 落 CMM ----
    #     (ViT 的 1.3GB 插进 pool 与 LLM 权重之间会复发首次 encode 分配器异常)
    checkpoint = ComfyNvFp4Checkpoint(CKPT)
    runner = H3TextLLMAxera(
        checkpoint,
        num_layers=50,
        device="axera",
        core_num=4,
        profile=int(os.environ.get("H3_TE_PROFILE", "0")),
        max_seq_len=int(os.environ.get("H3_TE_MAX_SEQ_LEN", "8192")),
    )
    t_w = time.time()
    runner.warmup()
    metrics["timings"]["llm_weight_load_s"] = round(time.time() - t_w, 1)
    print(f"[te] llm weights resident ({time.time()-t_w:.1f}s)", flush=True)

    # ---- 3. ViT: DSL 内核塔 (H3_TE_VIT_DSL=1) 或 4 段 axmodel 链 ----
    import axnn.dsl as ax

    ax.init_session()
    if os.environ.get("H3_TE_VIT_DSL") == "1":
        # DSL Qwen3-VL 塔: 5 内核 (embed/attn_proj/attn_out/mlp/merger) + 常驻 runner
        from ax_kernels.minimax_h3_te import qwen_vit_kernels as K
        from ax_kernels.minimax_h3_te.runner import Qwen3VLDSLVisionRunner

        ax.init(chip_num=1, core_num=4)
        cd = Path(os.path.expanduser(os.environ.get("MINIMAX_H3_BRUN_CACHE", "~/.cache/axdsl/minimax_h3_qwen_vit")))
        cd.mkdir(parents=True, exist_ok=True)
        for name in (
            "minimax_h3_qwen_vit_embed",
            "minimax_h3_qwen_vit_attn_proj",
            "minimax_h3_qwen_vit_attn_out",
            "minimax_h3_qwen_vit_mlp",
            "minimax_h3_qwen_vit_merger",
        ):
            b = getattr(K, name)
            b.enable_cache = True
            b.cache_path = cd
        vit = Qwen3VLDSLVisionRunner(dict(checkpoint.visual_state_dict()))
        vit.warmup("axera")
        x = px.to(torch.bfloat16)[None].contiguous().to("axera")
        t_v = time.time()
        merger, deep_list = vit.encode(x)
        torch.axera.synchronize()
        vit.encode(x)  # 暖态计时 (权重已常驻)
        torch.axera.synchronize()
        print(f"[te] vit dsl encode: cold {time.time()-t_v:.2f}s (warm 单发见 timing)", flush=True)
        metrics["timings"]["vit_stages_s"] = round(time.time() - t_v, 1)
        merger = merger[0]  # [1008,5120] device bf16
        deepstack = [d[0] for d in deep_list]  # 3×[1008,5120] device bf16
        assert merger.shape == (1008, 5120), f"merger {tuple(merger.shape)}"
        if os.environ.get("H3_TE_SAVE_VIT") == "1":
            torch.save({"stage_outs": [[merger.detach().to("cpu", torch.float32)]]}, f"{OUT}/vit_dsl_out.pt")
    else:
        from axera_air.runtime.loaded_model import load_axmodel

        vit_outs_dev = []
        x = px.to(torch.bfloat16).to("axera")
        t_v = time.time()
        for i in range(4):
            model = load_axmodel(str(Path(VIT_DIR) / f"h3_vit_stage{i}_npu4.axmodel"), run_mode="NPU")
            with torch.no_grad():
                got = model(x)
            got = tuple(got) if isinstance(got, (tuple, list)) else (got,)
            x = got[0]  # device 直传下一段, 零往返
            vit_outs_dev.append(list(got))
            print(f"[te] vit stage{i}: {time.time()-t_v:.1f}s shapes={[tuple(t.shape) for t in got]}", flush=True)
        # 各段图输出 (axmodel 实测 IO): stage1/2/3 各带 1 个 deepstack 侧输出
        # [1008,5120], stage3 额外带 merger (insert(0) → 索引 1), 返回 (x, *outputs)
        merger = vit_outs_dev[3][1]  # device bf16
        deepstack = [vit_outs_dev[1][1], vit_outs_dev[2][1], vit_outs_dev[3][2]]  # device bf16
        assert merger.shape == (1008, 5120), f"merger {tuple(merger.shape)}"
        metrics["timings"]["vit_stages_s"] = round(time.time() - t_v, 1)
        if os.environ.get("H3_TE_SAVE_VIT") == "1":
            torch.save(
                {"stage_outs": [[t.detach().to("cpu", torch.float32) for t in outs] for outs in vit_outs_dev]},
                f"{OUT}/vit_board_out.pt",
            )

    # ---- 4. embedding + splice (device: merger 扁平写进 device embeds) ----
    t_e = time.time()
    embeds = checkpoint.embed(ids)[None]  # [1,S,5120] bf16 (host)
    start = int(torch.argwhere(ids == IMAGE_TOKEN_ID).reshape(-1)[0])
    embeds = embeds.to("axera")
    embeds.reshape(-1)[start * 5120 : (start + merger.shape[0]) * 5120] = merger.reshape(-1)
    visual_mask = ids == IMAGE_TOKEN_ID
    metrics["timings"]["embed_s"] = round(time.time() - t_e, 2)

    # ---- 5. LLM 50 层 prefill (常驻模块, encode 只推理) ----
    t_l = time.time()
    hidden = runner.encode(ids.reshape(1, -1), embeds, grid, deepstack_features=deepstack, visual_pos_mask=visual_mask)
    metrics["timings"]["llm_50layers_s"] = round(time.time() - t_l, 1)
    print(f"[te] llm done {tuple(hidden.shape)} ({time.time()-t_l:.1f}s)", flush=True)
    metrics["timings"].update(runner.timing)
    print("[te] llm timing", json.dumps(runner.timing), flush=True)
    if os.environ.get("H3_TE_ENCODE_TWICE") == "1":
        # 第二次 encode: 权重已常驻, 应与首次 infer 耗时一致且输出逐位相同
        t2 = time.time()
        hidden2 = runner.encode(
            ids.reshape(1, -1), embeds, grid, deepstack_features=deepstack, visual_pos_mask=visual_mask
        )
        metrics["timings"]["llm_encode2_s"] = round(time.time() - t2, 1)
        metrics["encode2_bit_identical"] = bool(torch.equal(hidden2, hidden))
        print(
            f"[te] llm encode #2 ({time.time()-t2:.1f}s) bit_identical={metrics['encode2_bit_identical']}", flush=True
        )
    if runner.profile is not None:
        metrics["llm_profile"] = runner.profile.summary()
        print("[te] llm profile", json.dumps(metrics["llm_profile"]), flush=True)
    # 上游 flash_attn 无 flash_profile_summary (可选诊断功能) —— 缺席时静默跳过
    try:
        from sgl_kernel_axera.attention.flash_attn import flash_profile_summary
    except ImportError:
        flash_profile_summary = None
    flash_prof = flash_profile_summary() if flash_profile_summary else None
    if flash_prof:
        metrics["flash_profile"] = flash_prof
        print("[te] flash profile", json.dumps(flash_prof), flush=True)
    runner.clear()
    torch.save({"hidden": hidden[0].to("cpu", torch.float32)}, f"{OUT}/llm_board_out.pt")

    # ---- 5. token refiner: NPU 常驻 (H3_TE_REFINER_DSL=1) 或 CPU ----
    if os.environ.get("H3_TE_REFINER_DSL") == "1":
        from sgl_kernel_axera.minimax_h3 import load_te_refiner_weights, run_te_refiner_dsl

        ref_w = load_te_refiner_weights(f"{PAYLOAD}/shared.pt", "axera")
        t_r = time.time()
        context_dev = run_te_refiner_dsl(hidden[0], ref_w)
        torch.axera.synchronize()
        run_te_refiner_dsl(hidden[0], ref_w)  # 暖态复跑
        torch.axera.synchronize()
        print(f"[te] refiner dsl: cold {time.time()-t_r:.2f}s", flush=True)
        context = (
            context_dev[0].to("cpu", torch.float32) if context_dev.ndim == 3 else context_dev.to("cpu", torch.float32)
        )
    else:
        t_r = time.time()
        # aarch64 板无 bf16 mkldnn, bf16 CPU matmul 病态慢 → H3_REFINER_DTYPE=float32
        refiner = TokenRefinerTorch(
            f"{PAYLOAD}/shared.pt",
            dtype=torch.float32 if os.environ.get("H3_REFINER_DTYPE") == "float32" else torch.bfloat16,
        )
        context = refiner(hidden[0].to("cpu", torch.float32))
    metrics["timings"]["token_refiner_s"] = round(time.time() - t_r, 1)
    torch.save({"context": context}, f"{OUT}/te_context.pt")
    # ---- 运行后审计: 确认全程未发生板端编译 ----
    if not allow_compile:
        metrics["board_compile_audit"] = audit_no_board_compile(cache_snapshot)
        if metrics["board_compile_audit"]["violation"]:
            raise RuntimeError(
                "BOARD COMPILE AUDIT FAILED: new axmodels appeared during the run: "
                + ", ".join(metrics["board_compile_audit"]["new_or_modified_axmodels"])
            )
        print("[te] board-compile audit PASSED (no new axmodels)", flush=True)
    metrics["total_s"] = round(time.time() - t0, 1)
    json.dump(metrics, open(f"{OUT}/te_metrics.json", "w"), indent=1)
    print("[te] DONE", json.dumps(metrics), flush=True)

    from axnn.dsl.device_npu.session import finalize as finalize_axcl_session

    finalize_axcl_session()


if __name__ == "__main__":
    main()
