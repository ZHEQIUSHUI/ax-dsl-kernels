"""Build the Hugging Face-ready MiniMax-H3-Image-AX8860 model release.

The release contains weights and compiled AXModels only.  Every tensor file is
stored as safetensors so a consumer can read it with numpy alone; no pickle or
torch-specific container is used.  Large unchanged files are hard-linked.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "release" / "MiniMax-H3-Image-AX8860"
BOARD = ROOT / "board_pkg"
HF = Path("/data/junda/hf/MiniMax-H3-Image")


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    os.link(src, dst)


def copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def save(path: Path, tensors: dict, metadata: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size > 8:
        try:
            with path.open("rb") as handle:
                length = struct.unpack("<Q", handle.read(8))[0]
                json.loads(handle.read(length))
            return
        except Exception:
            pass
    # ``clone`` also breaks shared storages (for example the three scalar MLP
    # zero-point tensors), which safetensors otherwise rejects.
    clean = {key: value.detach().cpu().clone().contiguous() for key, value in tensors.items()}
    tmp = path.with_name(path.name + ".tmp")
    save_file(clean, tmp, metadata=metadata or {})
    os.replace(tmp, path)


def tensor_note(value: torch.Tensor) -> dict:
    return {"shape": list(value.shape), "dtype": str(value.dtype).replace("torch.", "")}


def export_dit() -> None:
    shared = torch.load(ROOT / "payload" / "shared.pt", map_location="cpu", weights_only=True)
    save(
        OUT / "dit" / "shared.safetensors",
        shared,
        metadata={
            "format": "BF16 shared layers; includes six PDD output heads (pdd.0..pdd.5)",
            "note": "proj_in/context/final-norm/refiner; pdd heads are duplicated in pdd_heads.safetensors",
        },
    )
    (OUT / "dit" / "shared_manifest.json").write_text(
        json.dumps({key: tensor_note(value) for key, value in shared.items()}, indent=1)
    )

    block_manifest = {}
    for index in range(50):
        block = torch.load(
            ROOT / "payload" / "blocks" / f"block{index}.pt", map_location="cpu", weights_only=True
        )
        save(
            OUT / "dit" / "blocks" / f"block{index:02d}.safetensors",
            block,
            metadata={
                "block_index": str(index),
                "nvfp4_tensors": "qkv,out,fc1,fc2",
                "shape": "qkv 21504x5376, out 5376x7168, fc1 28672x5376, fc2 5376x14336",
                "fc1_layout": "kernel [silu-gate | up], row halves swapped from the original [x | gate]",
            },
        )
        block_manifest[index] = {key: tensor_note(value) for key, value in block.items()}
    (OUT / "dit" / "block_manifest.json").write_text(json.dumps(block_manifest, indent=1))
    del shared

    adaln = torch.load(ROOT / "payload" / "adaln.pt", map_location="cpu", weights_only=False)
    steps = len(adaln)
    blocks = torch.stack(
        [torch.stack([torch.stack(list(param)) for param in step["blocks"]]) for step in adaln]
    )
    final_shift = torch.stack([step["final"][0] for step in adaln])
    final_scale = torch.stack([step["final"][1] for step in adaln])
    timestep = torch.stack([step["timestep"] for step in adaln])
    temb = torch.stack([step["temb_fp32"] for step in adaln])
    adaln_input = torch.stack([step["adaln_input"] for step in adaln])
    save(
        OUT / "dit" / "adaln.safetensors",
        {
            "blocks": blocks,
            "final_shift": final_shift,
            "final_scale": final_scale,
            "timestep": timestep,
            "temb_fp32": temb,
            "adaln_input": adaln_input,
        },
        metadata={
            "steps": "6",
            "blocks_shape": "[step, layer, 6 modulation params, 3 shift sections, 5376]",
            "timestep_note": "the six fixed distillation timesteps used for the 6-step sampler",
        },
    )
    link(HF / "pdd_fused_heads.safetensors", OUT / "dit" / "pdd_heads.safetensors")
    copy(ROOT / "payload" / "snr.json", OUT / "dit" / "quantization_snr.json")
    copy(ROOT / "payload" / "meta.json", OUT / "dit" / "meta.json")
    copy(HF / "transformer" / "config.json", OUT / "dit" / "config.json")


def export_text() -> None:
    link(ROOT / "text_payload" / "embed_bf16.safetensors", OUT / "text_encoder" / "embed_bf16.safetensors")
    manifest = {}
    for index in range(50):
        payload = torch.load(
            ROOT / "text_payload" / "layers" / f"layer_{index:03d}.pt",
            map_location="cpu",
            weights_only=False,
        )
        tensors = payload["tensors"]
        save(
            OUT / "text_encoder" / "layers" / f"layer_{index:03d}.safetensors",
            tensors,
            metadata={
                "layer_index": str(index),
                "fp4": json.dumps(payload["fp4"]),
                "fp8": json.dumps(payload["fp8"]),
                "nvfp4_layout": "uint8 stores two E2M1 values per byte (low nibble first); scale uint8 is E4M3, one per 16 elements; scale2 is FP32 per tensor",
            },
        )
        manifest[index] = {
            "fp4": payload["fp4"],
            "fp8": payload["fp8"],
            "tensors": {key: tensor_note(value) for key, value in tensors.items()},
        }
    (OUT / "text_encoder" / "layer_manifest.json").write_text(json.dumps(manifest, indent=1))
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.json"):
        link(HF / "tokenizer" / name if (HF / "tokenizer" / name).exists() else HF / "text_encoder" / name,
             OUT / "text_encoder" / "tokenizer" / name)
    copy(HF / "text_encoder" / "config.json", OUT / "text_encoder" / "config.json")


def export_vae() -> None:
    link(ROOT / "payload" / "vae_bf16.safetensors", OUT / "vae" / "vae_bf16.safetensors")
    copy(HF / "vae" / "config.json", OUT / "vae" / "config.json")


AXMODEL_ENTRIES = [
    # 1024 static short path
    ("a6b8b674064a015b9b16723dc460ebf76204bd23ce460e7894af738d62dd9f88", "minimax_h3_image_embedding_kernel", "dit-embedding", "1024x1024 short prompt (1024 image tokens)"),
    ("2d7f89f61973a4919d21698f8c2a7c1a62336ef252d1f9f71beaae8e8cbc2d30", "minimax_h3_token_refiner_kernel", "dit-refiner", "64-row refiner buffer"),
    ("05f031829125872f82f227ed49eb6a2b29b4ee64bf9c615658e05b330eb0b1c2", "minimax_h3_rmsnorm_kernel", "dit-refiner-norm", "64-row refiner RMSNorm"),
    ("2c6928ac5f3a8cf9235e1cb205de3615b119ce9a04ab14c332508ebec9bd18ab", "minimax_h3_dit_block_kernel", "dit-block", "1024x1024 short prompt: padded 1280"),
    ("511a5c7f8b87b09c1e007bba04dafcac8a772b4997cb0d2ac8609f093e9c29f9", "minimax_h3_image_final_layer_kernel", "dit-final", "1024x1024 short prompt: padded 1280"),
    # 1024 arbitrary text length
    ("b21e536b5065bf21aa228e6ef63f7db2c7110cacbf0a6c2c171878abcc306137", "minimax_h3_dit_block_kernel", "dit-block", "1024x1024 arbitrary prompt: runtime sequence, padded 1536"),
    ("bbe9ce45ef77031355e30fef6f9920aac45cf70638e0d7915d9f472f1e36093b", "minimax_h3_image_final_layer_kernel", "dit-final", "1024x1024 arbitrary prompt: runtime sequence, padded 1536"),
    ("2b5cfc810c388a43ec1ce7137627f3e1e2ba260cfe400793ba2cc211a307d57a", "minimax_h3_token_refiner_kernel", "dit-refiner", "512-row refiner buffer for runtime text lengths"),
    ("d2db1969910ea9ef819666ed86584763dfecfa68a8309cae1896ee62a90df284", "minimax_h3_rmsnorm_kernel", "dit-refiner-norm", "512-row refiner RMSNorm"),
    # 2048 runtime path
    ("402eb94675eab59ddf6fbb615eb2ca82f8ffc82dc8777c6029434dddfa593db4", "minimax_h3_image_embedding_kernel", "dit-embedding", "2048x2048 (4096 image tokens)"),
    ("c1b8140c96bd64c2db43b5599b1cc4f8aaddbeb3c0b4a8180dab34b1dc87057c", "minimax_h3_dit_block_kernel", "dit-block", "2048x2048: runtime sequence, padded 4608"),
    ("27dfe16aa1b4b494618791a75ac56111b75add31f596825c7c10f1fdb8e8bc47", "minimax_h3_image_final_layer_kernel", "dit-final", "2048x2048: runtime sequence, padded 4608"),
    # VAE, batch 1 and batch 5
    ("af47eefd742ae3ba5055acc2d063a5c166b84044e7a27e5563e9c9e881278929", "minimax_h3_vit_embed", "image-vae-embed", "1 x 256 latent tokens"),
    ("92094bd2cffe5e3275e0280d9cfc2f6649c123fdc13574ef716355672208f420", "minimax_h3_vit_attn_proj", "image-vae-attn-proj", "1 x 261 tokens"),
    ("abfd2cd81b3facc85c26fe8d172ba6eb114e13d5d45101659ffd6173291c4366", "minimax_h3_vit_attn_out", "image-vae-attn-out", "1 x 261 tokens"),
    ("7caed68a9ef0bbe309a96dd1a77a3ec7778701efc2c5af94feeb92e96c2d12fc", "minimax_h3_vit_block_ffn", "image-vae-block-ffn", "1 x 261 tokens"),
    ("0cddae0fd95a81428af74dc23e5d0cb0da16a83b938ddc230a9fccf8dcd54268", "minimax_h3_vit_final", "image-vae-final", "1 x 261 tokens"),
    ("64c7d9420d1eba8ca914678232c80063c0772d0535d624bde51e9dcf8df2fe1b", "minimax_h3_vit_embed", "image-vae-embed", "5 x 256 latent tokens"),
    ("aa1fc34badae9ebccbab49d02e9d94cbaa65e964232dc71933c134a9437f7343", "minimax_h3_vit_attn_proj", "image-vae-attn-proj", "5 x 261 tokens"),
    ("8d8b8965814a7cbccadc0e37a3af581d6a70a6178f4151c780c048ad1edfe20c", "minimax_h3_vit_attn_out", "image-vae-attn-out", "5 x 261 tokens"),
    ("220d24b1867f9e92fd2f696aa1b35a5a04cdd63346ae34923d8d85b15538983e", "minimax_h3_vit_block_ffn", "image-vae-block-ffn", "5 x 261 tokens"),
    ("0c50012b4011dcc65f8ccea07b8a04fdf87662e809451a7cf5625d9440030ea4", "minimax_h3_vit_final", "image-vae-final", "5 x 261 tokens"),
    # text encoder
    ("ebdf64698cc96d74f6dda7be8b484aa6553a8c764be60766960ee1206126aeba", "vocab_embedding_kernel", "text-vocab-embedding", "256-token embedding"),
    ("69a30282e9a7882dcf53a1852845ec287a0e3f57df390bd472586afdd9863d4e", "flash_attn_with_kvcache", "text-attention", "256-token attention, no KV cache"),
    ("cb52c7c17202ee78c3137fbc2344b7b17b8aff664885bc5564c2822f10ce6039", "mlp_kernel", "text-mlp", "256-token MLP"),
]


def export_axmodels() -> None:
    search = []
    for directory in (BOARD / "axmodels_board_v3", BOARD / "axmodels_text256"):
        search.extend(directory.glob("*.axmodel"))
    by_key = {}
    for path in search:
        parts = path.name.split(".")
        if len(parts) >= 4:
            by_key.setdefault(parts[1], []).append(path)
    entries = []
    for key, kernel, purpose, shape in AXMODEL_ENTRIES:
        hits = by_key.get(key, [])
        if len(hits) != 1:
            raise SystemExit(f"AXModel key {key} matched {len(hits)} files: {hits}")
        src = hits[0]
        dst = OUT / "axmodels" / src.name
        link(src, dst)
        entries.append(
            {
                "file": src.name,
                "kernel": kernel,
                "purpose": purpose,
                "shape": shape,
                "cache_key": key,
                "bytes": src.stat().st_size,
            }
        )
    (OUT / "axmodels" / "manifest.json").write_text(json.dumps({"models": entries}, indent=1))


def export_config() -> None:
    config = OUT / "config"
    config.mkdir(parents=True, exist_ok=True)
    copy(HF / "pdd_config.json", config / "pdd_config.json")
    copy(HF / "scheduler" / "scheduler_config.json", config / "scheduler_config.json")
    copy(HF / "model_index.json", config / "model_index.json")
    sigma = json.loads((HF / "pdd_config.json").read_text())
    (config / "sigmas.json").write_text(
        json.dumps(
            {
                "steps": sigma["num_inference_steps"],
                "sigmas": sigma["sigmas"],
                "update": "euler velocity: x <- x + (sigma_i - sigma_{i+1}) * v",
                "cfg": False,
            },
            indent=1,
        )
    )
    (config / "shapes.json").write_text(
        json.dumps(
            {
                "dit": {
                    "hidden_size": 5376,
                    "heads": 56,
                    "head_dim": 128,
                    "ffn_size": 14336,
                    "layers": 50,
                    "text_dim": 5120,
                    "patch": [1, 2, 2],
                    "text_token_limit": 256,
                    "image_sizes": {
                        "1024x1024": {"latent": [64, 64], "image_tokens": 1024, "used_51_text": 1075, "padded_51_text": 1280, "padded_runtime": 1536},
                        "2048x2048": {"latent": [128, 128], "image_tokens": 4096, "used_51_text": 4147, "padded_runtime": 4608},
                    },
                    "padding_rule": "round used tokens up to 256; in runtime mode round again to 512; valid rows must satisfy padded-512 < used <= padded",
                },
                "vae": {
                    "latent_channels": 24,
                    "downsample": 16,
                    "tile_pixels": 256,
                    "tile_latent": [16, 16],
                    "min_overlap_pixels": 64,
                    "decoder_layers": 24,
                    "hidden_size": 1024,
                    "heads": 16,
                    "head_dim": 64,
                    "tile_tokens": 261,
                },
            },
            indent=1,
        )
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(64 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_docs() -> None:
    readme = """# MiniMax-H3-Image for AX8860

MiniMax-H3-Image 文生图模型在 AX8860 上的模型文件：文本编码器、DiT 与图像
VAE 全部在 NPU 上执行，6 步蒸馏采样，无 CFG。

## 性能

测试条件：AX8860（SDK 0.6.0），4 核 NPU，单提示词、单张图，6 步采样；
常驻进程把文本编码器、DiT、VAE 全部加载到 NPU 内存后测时。表中为板上实测。

| 项 | 结果 |
|---|---|
| 1024²，51-token 提示词，总耗时 | 75.1 s |
| 1024² 分段：文本 / DiT / VAE / PNG | 0.70 s / 71.7 s / 1.9 s / 0.41 s |
| 1024²，162-token 中文提示词，总耗时 | 93.9 s |
| 1024²，253-token 长提示词，总耗时 | 90.3 s |
| 2048²，51-token 提示词，总耗时 | 242.2 s |
| 2048² 分段：DiT / VAE | 220.0 s / 14.1 s |
| 文本编码（稳态） | 0.70 s |
| VAE 解码 1024² / 2048² | 1.9 s / 14.1 s |
| 常驻 NPU 内存 | 27.3 GiB |
| 2048² 峰值 NPU 内存 | 28.8 GiB |
| 冷启动（全部权重入 NPU 内存） | 248 s |

## 规格

| 项 | 值 |
|---|---|
| 分辨率 | 1024×1024、2048×2048 |
| 采样 | 6 步 Euler，sigma = 1.0 → 0.0，无 CFG |
| 提示词上限 | 256 token |
| DiT | 50 层，hidden 5376，56 头 × 128，FFN 14336，patch 1×2×2 |
| 文本编码器 | Qwen3-VL-32B 文本路径前 50 层，输出第 50 层未归一化 hidden |
| 图像 VAE | 2D ViT 24 层，16 头 × 64，宽 1024，24 通道 latent，16× 下采样 |
| 量化 | DiT 线性层与文本编码器线性层 NVFP4；norm、embedding、AdaLN、PDD 头等 bf16；VAE 全部 bf16 |

精度参考：文本 hidden 与 GPU 参考的 cos 约 0.9999；最终 latent 与 GPU 同
提示词同 seed 的 cos 为 0.83–0.87（1024²）和 0.967（2048²）。6 步采样轨迹
会分叉，latent cos 衡量“是否同一张图”，不是画质指标；板上出图目视无可见
劣化。

## 目录

```
axmodels/       服务使用的全部 AXModel，1024²/1536/4608 三档 DiT 形状、
                图像 VAE 单张/五行批、文本编码器；manifest.json 给出用途与形状
dit/            NVFP4 DiT 50 块、bf16 共享层、6 步 AdaLN 预算、6 个 PDD 头
vae/            图像 VAE bf16 权重与 config
text_encoder/   文本编码器 50 层 NVFP4、embedding、tokenizer 与 config
config/         sigma、PDD 配置、形状/补齐规则、文件清单与格式说明
assets/         板上实测示例图（1024²、2048²）
```

所有权重均为 safetensors，不依赖 pickle 或特定深度学习框架即可读取。
`config/payload_manifest.json` 列出每个权重文件的大小、SHA256 和全部张量；
`SHA256SUMS` 覆盖整个发布目录。

## 文件格式

NVFP4 张量以 `uint8` 存放：每个字节两个 E2M1 值（低半字节在前），逻辑形状为
`[rows, cols]`、存储形状为 `[rows, cols/2]`；缩放为每 16 个元素一个 E4M3
值（`uint8`，形状 `[rows, cols/16]`）再乘每张量一个 FP32 global scale。
bf16 张量按 safetensors 的 BF16 存储。完整说明见 `config/format.md`。

## 许可

本模型文件遵循 **MiniMax-H3-Image Community License**。适用地区为全球
**除欧盟、英国、韩国、美国**之外的地区；不得在上述排除地区使用、复制、
修改、分发或展示模型及其输出。其他条款（可接受使用政策、分发条件等）以
`LICENSE` 原文为准。使用本文件即表示同意该许可。

原模型：MiniMax-H3-Image。

## 推理代码

推理代码将在单独的 GitHub 仓库发布；本发布包只包含模型文件与 AXModel。
"""
    (OUT / "README.md").write_text(readme)
    fmt = """# 权重格式

## 容器

所有张量文件使用 safetensors。文件头是 8 字节小端 uint64 长度加 JSON 头；
张量数据按头中的 `data_offsets` 连续存放。bf16 为 2 字节小端，fp32 为
4 字节小端。

## NVFP4

逻辑张量形状 `[R, C]`，C 为 16 的倍数。

- `payload`：uint8，形状 `[R, C/2]`。每个字节存放两个 E2M1 值，低半字节
  对应较小的列号，高半字节对应下一个列号。
- `scale`：uint8，形状 `[R, C/16]`，每个字节是一个 E4M3 值。
- `scale2`：FP32，形状 `[1]`，每个张量的全局缩放。

反量化：`value[r, c] = E2M1(payload[r, c/2] 的对应半字节) *
E4M3(scale[r, c/16]) * scale2[0]`。

文本编码器层内还带有 `zeropoint`（当前为 0）与 `w_scale2_*`，语义相同。

## DiT 块

每个 `dit/blocks/blockNN.safetensors` 包含：

- `qkv.payload/scale/scale2`：Q、K、V 按行拼接，输出 21504 行。
- `out.payload/scale/scale2`：attention 输出投影。
- `fc1.payload/scale/scale2`：SwiGLU 的 gate/up 投影，行顺序已转换为
  内核使用的 `[silu-gate | up]`。
- `fc2.payload/scale/scale2`：FFN 输出投影。
- `norm1`、`norm2`、`q_norm`、`k_norm`：bf16。

## AdaLN

`dit/adaln.safetensors` 把 6 个固定时间步的预算表堆叠存放：

- `blocks`：`[6, 50, 6, 3, 5376]`，bf16。
- `final_shift` / `final_scale`：`[6, 1, 5376]`，bf16。
- `timestep`：`[6, 1]`，fp32；`temb_fp32`：`[6, 1, 2688]`，fp32。
- `adaln_input`：`[6, 1, 2688]`，bf16。

## 文本编码器

`text_encoder/layers/layer_NNN.safetensors` 的元数据里有 `fp4` 与 `fp8`
两个 JSON 列表，标明哪些键使用 NVFP4。其余 RMSNorm、QK norm 等为 bf16 或
fp32。
"""
    (OUT / "config" / "format.md").write_text(fmt)


def safetensors_index(path: Path) -> dict:
    with path.open("rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(length))
    return {
        key: {"shape": value["shape"], "dtype": value["dtype"]}
        for key, value in header.items()
        if key != "__metadata__"
    }


def finalize() -> None:
    weight_manifest = []
    sums = []
    for path in sorted(OUT.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS":
            continue
        rel = path.relative_to(OUT).as_posix()
        digest = sha256(path)
        if path.suffix == ".safetensors":
            weight_manifest.append(
                {
                    "file": rel,
                    "bytes": path.stat().st_size,
                    "sha256": digest,
                    "tensors": safetensors_index(path),
                }
            )
        else:
            sums.append(f"{digest}  {rel}")
    manifest_path = OUT / "config" / "payload_manifest.json"
    manifest_path.write_text(json.dumps(weight_manifest, indent=1))
    sums.append(f"{sha256(manifest_path)}  config/payload_manifest.json")
    sums.extend(f"{item['sha256']}  {item['file']}" for item in weight_manifest)
    sums.sort(key=lambda line: line.split("  ", 1)[1])
    (OUT / "SHA256SUMS").write_text("\n".join(sums) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    export_dit()
    export_text()
    export_vae()
    export_axmodels()
    export_config()
    write_docs()
    link(HF / "LICENSE", OUT / "LICENSE")
    link(ROOT / "board_out_service" / "output" / "a_1024.png", OUT / "assets" / "example_1024.png")
    link(ROOT / "board_out_service" / "output" / "a_2048.png", OUT / "assets" / "example_2048.png")
    finalize()
    print("RELEASE_READY", OUT)


if __name__ == "__main__":
    main()
