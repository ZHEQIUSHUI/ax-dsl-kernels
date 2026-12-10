#!/usr/bin/env python3
"""B1: TE nvfp4-awq checkpoint 的 pqs 折叠重量化 (原位补丁).

背景: 上游 flash/mlp 内核 (End-To-End ABI v2) 没有 pre_quant_scale 参数, 而 TE 的
ComfyUI nvfp4-awq checkpoint 把 o_proj / down_proj 的 AWQ pre-quant scale 留在激活侧.
本脚本把 pqs 按列折进 fp4 权重后按 16-块重新量化, 并 **原位写回** checkpoint
(新张量与旧张量同形状同 dtype → safetensors 偏移不变, 无需额外 15GB 磁盘):

    y_n = Σ_k (x_k·pqs_k)·W_nk·s_n·g  ≡  Σ_k x_k·(W_nk·pqs_k)·s_n·g
                                           └─ 折列后按块重量化 ─┘

只动 o_proj / down_proj (唯一带 pqs 的两组投影); q/k/v/gate/up 与全部 norm/embed
逐字节不变, visual.* 不动. pqs 张量本身保留在文件里 (v2 加载器忽略).
每张量输出往返误差 |dequant_new − target|/max|target|; --dry-run 只报告不写.

编解码约定全部复用 comfy_nvfp4 的权威实现 (dequant_nvfp4/from_blocked/to_blocked/_E2M1):
hi-first nibble 打包, e4m3 swizzled 块 scale, fp32 全局 scale2.

用法 (板上, 任一有 torch+numpy+safetensors 的 env):
  python requant_te_nvfp4_pqs.py --ckpt <te_nvfp4.safetensors> [--dry-run] [--rows-chunk 512]
"""
import argparse
import json
import struct

import numpy as np
import torch

_E2M1_MAG = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
_E2M1_MIDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)


def _load_helpers():
    """comfy_nvfp4 的权威编解码 (synthetic mount, 板上驱动同手法)."""
    import sys
    import types
    from sglang_paths import text_encoder_directory

    import os

    repo = os.environ.get("H3_AXERA_DIR")
    if not repo:
        repo = str(text_encoder_directory())
    pkg = types.ModuleType("h3_axera_runtime")
    pkg.__path__ = [repo]
    sys.modules.setdefault("h3_axera_runtime", pkg)
    from h3_axera_runtime.comfy_nvfp4 import (  # noqa: E402
        _E2M1,
        dequant_nvfp4,
        from_blocked,
        to_blocked,
    )

    return _E2M1, dequant_nvfp4, from_blocked, to_blocked


_E2M1, dequant_nvfp4, from_blocked, to_blocked = _load_helpers()


def header_offsets(path: str) -> dict:
    """safetensors header -> {name: (abs_offset, size_bytes)}."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    data_start = 8 + n
    return {
        name: (data_start + meta["data_offsets"][0], meta["data_offsets"][1] - meta["data_offsets"][0])
        for name, meta in header.items()
        if name != "__metadata__"
    }


def _dequant(packed: np.ndarray, scale_sw, scale2: float) -> np.ndarray:
    """dequant_nvfp4 的 env 无关版 (板上旧 torch 不收 np.uint8 的 .view)."""
    n, k2 = packed.shape
    k = k2 * 2
    hi = (packed >> 4) & 0x0F
    lo = packed & 0x0F
    codes = np.empty((n, k), dtype=np.int64)
    codes[:, 0::2] = hi
    codes[:, 1::2] = lo
    vals = _E2M1[codes]  # [N, K]
    scale_bytes = from_blocked(scale_sw.view(torch.uint8).numpy(), n, k // 16)
    scale = torch.from_numpy(np.ascontiguousarray(scale_bytes)).view(torch.float8_e4m3fn).float().numpy()  # [N, K/16]
    return (vals.reshape(n, k // 16, 16) * scale[:, :, None]).reshape(n, k) * scale2


def requant_layer(
    f, path, offsets, layer: int, proj: str, report: list, dry: bool, rows_chunk: int = 512, backup: str | None = None
) -> None:
    """一组投影: dequant -> 折 pqs -> 按块重量化 -> 原位写回."""
    base = f"model.layers.{layer}.{proj}"
    n_off, n_size = offsets[f"{base}.weight"]
    s_off, s_size = offsets[f"{base}.weight_scale"]
    packed = f.get_tensor(f"{base}.weight").numpy()  # u8 [N, K/2] hi-first
    scale_sw = f.get_tensor(f"{base}.weight_scale")  # e4m3 swizzled
    scale2 = float(f.get_tensor(f"{base}.weight_scale_2"))
    pqs = f.get_tensor(f"{base}.pre_quant_scale").float().numpy()  # [K]
    n_out, k2 = packed.shape
    k_in = k2 * 2
    nb = k_in // 16
    assert pqs.shape == (k_in,), (base, pqs.shape, k_in)

    vals = _dequant(packed, scale_sw, scale2)  # [N, K] fp32 (含 scale2)
    print(f"[requant] {base} scale2={scale2}", flush=True)
    target = vals * pqs[None, :] / scale2  # 折 pqs 列, 回到 pre-scale2 域
    del vals

    new_packed = np.empty((n_out, k2), dtype=np.uint8)
    new_scale_rows = np.empty((n_out, nb), dtype=np.float32)
    worst_rt = 0.0
    for i in range(0, n_out, rows_chunk):
        t = target[i : i + rows_chunk].reshape(-1, nb, 16)  # [c, nb, 16]
        amax = np.abs(t).max(axis=2)  # [c, nb]
        s_new = np.maximum((amax / 6.0).astype(np.float32), 1e-12)
        ratio = np.abs(t) / s_new[:, :, None]  # [c, nb, 16] ∈ [0, ~6.2]
        mag = np.searchsorted(_E2M1_MIDS, ratio.ravel()).reshape(ratio.shape)  # 0..7; searchsorted 会拍平多维 v
        sign = (t < 0).astype(np.uint8)
        nib = sign * 8 + mag.astype(np.uint8)  # [c, nb, 16]
        dequant = (
            _E2M1_MAG[mag] * s_new[:, :, None] * np.where(t < 0, -1.0, 1.0)
        )  # [c, nb, 16] pre-scale2 域 (= target 域)
        flat_err = np.abs(dequant.reshape(-1, k_in) - target[i : i + rows_chunk])
        chunk_rt = float(flat_err.max() / max(np.abs(target[i : i + rows_chunk]).max(), 1e-9))
        if layer == 0 and i == 0 and worst_rt == 0.0:
            idx = np.unravel_index(flat_err.argmax(), flat_err.shape)
            r, cidx = idx[0], idx[1]
            print(
                f"[probe-loop] chunk_rt={chunk_rt:.3e} worst@row={r} col={cidx} "
                f"target={target[i + r, cidx]} dequant={dequant.reshape(-1, k_in)[idx[0], cidx]} "
                f"mag={mag.reshape(-1, k_in)[idx[0], cidx]} s_new={s_new[r, cidx // 16]} "
                f"nb_amax={np.abs(t[r, cidx // 16]).max()}",
                flush=True,
            )
        worst_rt = max(worst_rt, chunk_rt)
        out = nib.reshape(-1, k_in)
        new_packed[i : i + rows_chunk] = ((out[:, 0::2] << 4) | out[:, 1::2]).astype(np.uint8)
        new_scale_rows[i : i + rows_chunk] = s_new

    report.append((base, worst_rt, n_out, k_in))
    if layer == 0:
        print(
            f"[probe] {base} packed[:6]={packed[0, :6].tolist()} "
            f"scale_sw[:6]={scale_sw.flatten()[:6].tolist()} "
            f"scale2={scale2} pqs[:6]={pqs[:6].tolist()}",
            flush=True,
        )
        print(f"[probe] target[0,:8]={target[0, :8].tolist()}", flush=True)
        print(f"[probe] dequant[0,:8]={dequant.reshape(-1, k_in)[0, :8].tolist()}", flush=True)
        print(
            f"[probe] s_new[0,:4]={s_new[0, :4].tolist()} " f"mag[0,:8]={mag.reshape(-1, k_in)[0, :8].tolist()}",
            flush=True,
        )
    if dry:
        return

    new_scale_sw = to_blocked(
        torch.from_numpy(new_scale_rows).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    ).reshape(-1)
    with open(path, "r+b") as w, open(backup, "ab") as b:
        w.seek(n_off)
        b.write(struct.pack("<I", n_size))
        orig = w.read(n_size)
        b.write(orig)
        b.write(struct.pack("<I", s_size))
        b.write(w.read(s_size))
        w.seek(n_off)
        assert n_size == new_packed.size, (base, n_size, new_packed.size)
        w.write(new_packed.tobytes())
        w.seek(s_off)
        assert s_size == new_scale_sw.size, (base, s_size, new_scale_sw.size)
        w.write(new_scale_sw.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rows-chunk", type=int, default=512)
    ap.add_argument("--backup", default=None, help="原字节备份文件 (写入侧追加); 建议正式执行时提供")
    args = ap.parse_args()
    backup = args.backup

    offsets = header_offsets(args.ckpt)
    from safetensors import safe_open

    report = []
    with safe_open(args.ckpt, framework="pt") as f:
        for layer in range(50):
            requant_layer(
                f, args.ckpt, offsets, layer, "self_attn.o_proj", report, args.dry_run, args.rows_chunk, backup
            )
            requant_layer(f, args.ckpt, offsets, layer, "mlp.down_proj", report, args.dry_run, args.rows_chunk, backup)
            if layer % 10 == 0:
                print(f"[requant] layer {layer} done", flush=True)

    worst = max(report, key=lambda r: r[1])
    print("[requant] per-tensor round-trip errors (|dequant_new − target| / max|target|):", flush=True)
    for base, e1, n, k in report[:4] + report[-2:]:
        print(f"  {base}: rt={e1:.2e} [{n}x{k}]", flush=True)
    print(f"  worst: {worst[0]} rt={worst[1]:.2e}", flush=True)
    print(f"REQUANT_{'DRYRUN' if args.dry_run else 'DONE'} {len(report)} tensors", flush=True)


if __name__ == "__main__":
    main()
