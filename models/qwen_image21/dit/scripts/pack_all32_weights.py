#!/usr/bin/env python3
"""Pack all 32 Qwen-Image-2.1 DiT blocks (NVFP4), 9 BF16 auxiliary tensors,
and all 32 blocks of the public 8-step LoRA (R128 NPU + GPU formats).

Outputs under /data2/qsmall/qimg21/dit/output/all32_pkg/:
  - blocks/block_{00..31}.bin + blocks_layout.json  (32 x ~117 MiB = 3.74 GiB)
  - aux_weights.npz                                 (9 BF16 uint16 tensors, ~260 MiB)
  - lora_8step_r128/block_{00..31}.bin + lora_layout.json (32 x 17 MiB = 544 MiB)
  - lora_8step_r128_gpu.pt                          (GPU interleaved R128 tensors)
  - lora_8step_r128_stats.json                      (per-block SVD energy stats)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nvfp4_utils import (
    permute_linear_heads_interleaved_to_neox,
    permute_norm_interleaved_to_neox,
    quantize_nvfp4_full,
)

MODEL_DIR = Path("/data/junda/models/Qwen-Image-2.1/transformer")
LORA_FILE = Path(
    "/data2/qsmall/qimg21/dit/output/lora_eval/hf_8step/loras/"
    "p_q_image_2.1_8_steps_v0.1_comfyui_bf16.safetensors"
)
OUT_DIR = Path("/data2/qsmall/qimg21/dit/output/all32_pkg")

ALIGN = 64


def write_flat_bin(path: Path, tensors: dict[str, np.ndarray]) -> dict:
    """Write contiguous numpy arrays into a 64B-aligned flat binary and return layout metadata."""
    layout = {}
    offset = 0
    with open(path, "wb") as f:
        for name, arr in tensors.items():
            arr = np.ascontiguousarray(arr)
            raw = arr.tobytes()
            nbytes = len(raw)
            if offset % ALIGN != 0:
                pad = ALIGN - (offset % ALIGN)
                f.write(b"\x00" * pad)
                offset += pad
            f.write(raw)
            layout[name] = {
                "offset": offset,
                "nbytes": nbytes,
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
            }
            offset += nbytes
    return {"total_bytes": offset, "tensors": layout}


def bf16_u16(t: torch.Tensor) -> np.ndarray:
    return t.detach().to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy()


def pack_aux_weights() -> None:
    t0 = time.time()
    idx = json.loads((MODEL_DIR / "diffusion_pytorch_model.safetensors.index.json").read_text())
    non_block = sorted(
        [(k, v) for k, v in idx["weight_map"].items() if not k.startswith("transformer_blocks.")]
    )
    by_shard: dict[str, list[str]] = {}
    for k, shard in non_block:
        by_shard.setdefault(shard, []).append(k)
    arrs: dict[str, np.ndarray] = {}
    for shard, keys in by_shard.items():
        with safe_open(str(MODEL_DIR / shard), framework="pt", device="cpu") as f:
            for k in keys:
                arrs[k] = bf16_u16(f.get_tensor(k))
    out_path = OUT_DIR / "aux_weights.npz"
    np.savez(out_path, **arrs)
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[aux] saved {len(arrs)} tensors ({mb:.2f} MiB) -> {out_path} in {time.time()-t0:.1f}s", flush=True)


def pack_all_blocks() -> None:
    t0 = time.time()
    bdir = OUT_DIR / "blocks"
    bdir.mkdir(parents=True, exist_ok=True)
    idx = json.loads((MODEL_DIR / "diffusion_pytorch_model.safetensors.index.json").read_text())
    wmap = idx["weight_map"]

    # Group keys by block -> shard
    layout_ref = None
    snr_stats = []
    for b in range(32):
        tb = time.time()
        prefix = f"transformer_blocks.{b}."
        by_shard: dict[str, list[str]] = {}
        for k, shard in wmap.items():
            if k.startswith(prefix):
                by_shard.setdefault(shard, []).append(k)
        sd: dict[str, torch.Tensor] = {}
        for shard, keys in by_shard.items():
            with safe_open(str(MODEL_DIR / shard), framework="pt", device="cpu") as f:
                for k in keys:
                    sd[k[len(prefix):]] = f.get_tensor(k)

        # Permute Q and K rows to Neox half-split before NVFP4 quantization
        wq_neox = permute_linear_heads_interleaved_to_neox(sd["attn.to_q.weight"])
        wk_neox = permute_linear_heads_interleaved_to_neox(sd["attn.to_k.weight"])
        wv = sd["attn.to_v.weight"]
        w_qkv = torch.cat([wq_neox, wk_neox, wv], dim=0).contiguous()
        _, qkv_p, qkv_s1, qkv_s2, qkv_st = quantize_nvfp4_full(w_qkv)

        qn_neox = permute_norm_interleaved_to_neox(sd["attn.norm_q.weight"])
        kn_neox = permute_norm_interleaved_to_neox(sd["attn.norm_k.weight"])

        _, out_p, out_s1, out_s2, out_st = quantize_nvfp4_full(sd["attn.to_out.0.weight"])

        w_fc1 = torch.cat([sd["img_mlp.gate_layer.weight"], sd["img_mlp.proj.weight"]], dim=0).contiguous()
        _, fc1_p, fc1_s1, fc1_s2, fc1_st = quantize_nvfp4_full(w_fc1)

        _, fc2_p, fc2_s1, fc2_s2, fc2_st = quantize_nvfp4_full(sd["img_mlp.out.weight"])

        tensors = {
            "qkv_weight": qkv_p.view(torch.uint8).numpy(),
            "qkv_scale": qkv_s1.view(torch.uint8).numpy(),
            "qkv_scale2": qkv_s2.to(torch.float32).numpy(),
            "q_norm_weight": bf16_u16(qn_neox),
            "k_norm_weight": bf16_u16(kn_neox),
            "out_weight": out_p.view(torch.uint8).numpy(),
            "out_scale": out_s1.view(torch.uint8).numpy(),
            "out_scale2": out_s2.to(torch.float32).numpy(),
            "fc1_weight": fc1_p.view(torch.uint8).numpy(),
            "fc1_scale": fc1_s1.view(torch.uint8).numpy(),
            "fc1_scale2": fc1_s2.to(torch.float32).numpy(),
            "fc2_weight": fc2_p.view(torch.uint8).numpy(),
            "fc2_scale": fc2_s1.view(torch.uint8).numpy(),
            "fc2_scale2": fc2_s2.to(torch.float32).numpy(),
        }
        layout = write_flat_bin(bdir / f"block_{b:02d}.bin", tensors)
        if layout_ref is None:
            layout_ref = layout
        else:
            assert layout == layout_ref, f"Layout mismatch at block {b}"
        snr_stats.append({
            "block": b,
            "qkv_snr_db": round(qkv_st["snr_db"], 3),
            "out_snr_db": round(out_st["snr_db"], 3),
            "fc1_snr_db": round(fc1_st["snr_db"], 3),
            "fc2_snr_db": round(fc2_st["snr_db"], 3),
        })
        if b in (0, 7, 15, 23, 31):
            print(
                f"[blocks] b={b:02d} {layout['total_bytes']/(1024*1024):.2f} MiB "
                f"snr=(qkv:{qkv_st['snr_db']:.2f}, out:{out_st['snr_db']:.2f}, "
                f"fc1:{fc1_st['snr_db']:.2f}, fc2:{fc2_st['snr_db']:.2f}) "
                f"({time.time()-tb:.1f}s)",
                flush=True,
            )

    (OUT_DIR / "blocks_layout.json").write_text(json.dumps(layout_ref, indent=2))
    (OUT_DIR / "blocks_snr.json").write_text(json.dumps(snr_stats, indent=2))
    total_gib = (32 * layout_ref["total_bytes"]) / (1024**3)
    print(f"[blocks] packed all 32 blocks ({total_gib:.3f} GiB) in {time.time()-t0:.1f}s", flush=True)


def svd_factorize(delta_w: torch.Tensor, rank: int, device: str) -> tuple[torch.Tensor, torch.Tensor, float]:
    mat = delta_w.to(device=device, dtype=torch.float32)
    u, s, vh = torch.linalg.svd(mat, full_matrices=False)
    total_e = float((s**2).sum().item())
    kept_e = float((s[:rank] ** 2).sum().item())
    sqrt_s = torch.sqrt(s[:rank])
    b = (u[:, :rank] * sqrt_s.unsqueeze(0)).to(dtype=torch.bfloat16).cpu().contiguous()
    a = (sqrt_s.unsqueeze(1) * vh[:rank, :]).to(dtype=torch.bfloat16).cpu().contiguous()
    return a, b, kept_e / max(total_e, 1e-30)


def pad_lora(a: torch.Tensor, b: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    r0 = a.shape[0]
    a_out = torch.zeros((rank, a.shape[1]), dtype=torch.bfloat16)
    b_out = torch.zeros((b.shape[0], rank), dtype=torch.bfloat16)
    a_out[:r0] = a.to(torch.bfloat16)
    b_out[:, :r0] = b.to(torch.bfloat16)
    return a_out, b_out


def pack_lora_all32(rank: int = 128, user_scale: float = 1.0, device: str = "cuda:0") -> None:
    t0 = time.time()
    ldir = OUT_DIR / f"lora_8step_r{rank}"
    ldir.mkdir(parents=True, exist_ok=True)

    raw: dict[str, torch.Tensor] = {}
    with safe_open(str(LORA_FILE), framework="pt", device="cpu") as f:
        metadata = f.metadata()
        for k in f.keys():
            raw[k] = f.get_tensor(k)

    layout_ref = None
    gpu_blocks = {}
    stats = []
    for b in range(32):
        def get_ab(sub: str) -> tuple[torch.Tensor, torch.Tensor]:
            p = f"transformer_blocks.{b}.{sub}"
            a = raw[f"{p}.lora_A.weight"].float()
            bw = raw[f"{p}.lora_B.weight"].float()
            alpha = float(raw[f"{p}.alpha"].item())
            scale = user_scale * (alpha / float(a.shape[0]))
            return a, bw * scale

        aq, bq = get_ab("attn.to_q")
        ak, bk = get_ab("attn.to_k")
        av, bv = get_ab("attn.to_v")
        ao, bo = get_ab("attn.to_out.0")
        ag, bg = get_ab("img_mlp.gate_layer")
        au, bu = get_ab("img_mlp.proj")
        af2, bf2 = get_ab("img_mlp.out")

        # Fused QKV: SVD to rank 128 (from 3x64=192)
        dw_qkv = torch.cat([bq @ aq, bk @ ak, bv @ av], dim=0)
        a_qkv, b_qkv_inter, e_qkv = svd_factorize(dw_qkv, rank, device)

        bq_neox = permute_linear_heads_interleaved_to_neox(b_qkv_inter[:4096])
        bk_neox = permute_linear_heads_interleaved_to_neox(b_qkv_inter[4096:8192])
        bv_raw = b_qkv_inter[8192:12288]
        b_qkv_npu = torch.cat([bq_neox, bk_neox, bv_raw], dim=0).contiguous()

        a_out, b_out = pad_lora(ao, bo, rank)

        # Fused FC1: exact lossless block-diagonal at rank=128
        a_fc1 = torch.zeros((rank, 4096), dtype=torch.bfloat16)
        b_fc1 = torch.zeros((24576, rank), dtype=torch.bfloat16)
        a_fc1[:64] = ag.to(torch.bfloat16)
        a_fc1[64:128] = au.to(torch.bfloat16)
        b_fc1[:12288, :64] = bg.to(torch.bfloat16)
        b_fc1[12288:24576, 64:128] = bu.to(torch.bfloat16)

        a_fc2, b_fc2 = pad_lora(af2, bf2, rank)

        npu_tensors = {
            "lora_a_qkv": bf16_u16(a_qkv),
            "lora_b_qkv": bf16_u16(b_qkv_npu),
            "lora_a_out": bf16_u16(a_out),
            "lora_b_out": bf16_u16(b_out),
            "lora_a_fc1": bf16_u16(a_fc1),
            "lora_b_fc1": bf16_u16(b_fc1),
            "lora_a_fc2": bf16_u16(a_fc2),
            "lora_b_fc2": bf16_u16(b_fc2),
        }
        layout = write_flat_bin(ldir / f"block_{b:02d}.bin", npu_tensors)
        if layout_ref is None:
            layout_ref = layout
        else:
            assert layout == layout_ref

        gpu_blocks[b] = {
            "lora_a_qkv": a_qkv, "lora_b_qkv": b_qkv_inter,
            "lora_a_out": a_out, "lora_b_out": b_out,
            "lora_a_fc1": a_fc1, "lora_b_fc1": b_fc1,
            "lora_a_fc2": a_fc2, "lora_b_fc2": b_fc2,
        }
        stats.append({"block": b, "qkv_svd_energy": round(e_qkv, 6), "fc1_svd_energy": 1.0})

    energies = [s["qkv_svd_energy"] for s in stats]
    summary = {
        "lora_file": str(LORA_FILE),
        "metadata": metadata,
        "rank": rank,
        "user_scale": user_scale,
        "qkv_svd_energy_min": min(energies),
        "qkv_svd_energy_mean": round(sum(energies) / len(energies), 6),
        "qkv_svd_energy_max": max(energies),
        "per_block": stats,
    }
    (OUT_DIR / f"lora_8step_r{rank}_layout.json").write_text(json.dumps(layout_ref, indent=2))
    (OUT_DIR / f"lora_8step_r{rank}_stats.json").write_text(json.dumps(summary, indent=2))
    torch.save(gpu_blocks, OUT_DIR / f"lora_8step_r{rank}_gpu.pt")
    total_mib = (32 * layout_ref["total_bytes"]) / (1024 * 1024)
    print(
        f"[lora_r{rank}] packed 32 blocks ({total_mib:.2f} MiB) in {time.time()-t0:.1f}s | "
        f"qkv_svd_energy min/mean/max = {summary['qkv_svd_energy_min']:.6f} / "
        f"{summary['qkv_svd_energy_mean']:.6f} / {summary['qkv_svd_energy_max']:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pack_aux_weights()
    pack_all_blocks()
    pack_lora_all32(rank=128, user_scale=1.0, device="cuda:0")
    print("PACK_ALL32_DONE", flush=True)
