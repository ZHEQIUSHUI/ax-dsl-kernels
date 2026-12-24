#!/usr/bin/env python3
"""CRUN parity check & compilation for single-launch 64L Qwen3.8-27B batch_decode_b8_dyn kernel."""
import argparse
import os
import sys
import time
from pathlib import Path

THIS = Path(__file__).resolve()
MB_DIR = THIS.parent.parent
MODEL_DIR = MB_DIR.parent
MODELS_ROOT = MODEL_DIR.parent
for p in (str(MB_DIR), str(MODEL_DIR), str(MODEL_DIR / "dflash"), str(MODELS_ROOT / "qwen36_35b_a3b")):
    if p not in sys.path:
        sys.path.insert(0, p)

TG_NB = 16
TG_H = 5120


def run_crun():
    os.environ["RUN_MODE"] = "CRUN"
    import torch
    import torch.nn.functional as F
    import axnn.dsl as ax
    from kernels.batch_decode_dyn_27b import batch_decode_qwen38_27b_dyn
    from kernels.batch_decode_27b import batch_decode_qwen38_27b_blocks
    from scripts.meta_27b import build_27b_256k_multislot_metadata

    ax.init(chip_num=1)
    torch.manual_seed(13)
    NB, MAX_SLOTS, PAGES, ROWS = 2, 8, 8, 8
    layout, banks = build_27b_256k_multislot_metadata(nb=NB, max_slots=MAX_SLOTS, pages=PAGES, seed=13)
    kv_list = [((torch.rand(banks.pop(f"b3_kv{bi}").shape) - 0.5) * 0.2).to(torch.float8_e4m3fn) for bi in range(NB)]
    kv_all = torch.cat(kv_list, dim=0).contiguous()
    for k, v in list(banks.items()):
        if "conv" in k and "state" not in k:
            banks[k] = (torch.randn(v.shape) * 0.1).to(v.dtype)
        elif "a_log" in k:
            banks[k] = torch.full(v.shape, -3.0, dtype=v.dtype)

    banks_ref = {k: v.clone() for k, v in banks.items()}
    kv_ref = [k.clone() for k in kv_list]
    banks_dyn = {k: v.clone() for k, v in banks.items()}
    kv_dyn = kv_all.clone()

    x_in = (torch.randn((ROWS, TG_H)) * 0.25).to(torch.bfloat16)
    pos = torch.arange(ROWS, dtype=torch.int32).unsqueeze(0).expand(3, ROWS).contiguous()
    req_cnt = torch.tensor([5], dtype=torch.int32)
    slots = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int32)
    indptr = torch.tensor([0, 1, 2, 3, 4, 5, 5, 5, 5], dtype=torch.int32)
    indices = torch.arange(PAGES, dtype=torch.int32)
    vlen = torch.tensor([10, 12, 8, 15, 6, 0, 0, 0], dtype=torch.int32)
    cloc = torch.zeros((ROWS, 2), dtype=torch.int32)
    for r in range(5):
        cloc[r, 0], cloc[r, 1] = r, 20 + r

    x_ref = x_in.clone()
    out_ref = torch.zeros_like(x_in)
    for bi in range(NB):
        batch_decode_qwen38_27b_blocks[4, 4](
            x_ref, position_ids=pos, request_count=req_cnt, mamba_slots=slots,
            indptr=indptr, indices=indices, valid_kv_len=vlen, cache_location=cloc,
            block_index=torch.tensor([bi], dtype=torch.int32), paged_kv_cache=kv_ref[bi],
            output=out_ref, layout=layout, **banks_ref,
        )

    x_dyn = x_in.clone()
    out_dyn = torch.zeros_like(x_in)
    batch_decode_qwen38_27b_dyn[4, 4](
        x_dyn, kv_all=kv_dyn, kv_layer_stride=torch.tensor([PAGES], dtype=torch.int32),
        position_ids=pos, request_count=req_cnt, mamba_slots=slots,
        indptr=indptr, indices=indices, valid_kv_len=vlen, cache_location=cloc,
        output=out_dyn, layout=layout, **banks_dyn,
    )

    cos_x = F.cosine_similarity(x_dyn[:5].float().reshape(1, -1), x_ref[:5].float().reshape(1, -1)).item()
    cos_st = F.cosine_similarity(banks_dyn["b0_attn_state_in"][: 5 * 3 * NB].reshape(1, -1),
                                 banks_ref["b0_attn_state_in"][: 5 * 3 * NB].reshape(1, -1)).item()
    cos_kv0 = F.cosine_similarity(kv_dyn[:PAGES].float().reshape(1, -1), kv_ref[0].float().reshape(1, -1)).item()
    cos_kv1 = F.cosine_similarity(kv_dyn[PAGES:].float().reshape(1, -1), kv_ref[1].float().reshape(1, -1)).item()
    print(f"[CRUN 27B batch_decode dyn vs 1blk] cos_x={cos_x:.7f} cos_st={cos_st:.7f} cos_kv0={cos_kv0:.7f} cos_kv1={cos_kv1:.7f}", flush=True)
    assert cos_x >= 0.997 and cos_st >= 0.999 and cos_kv0 >= 0.9999 and cos_kv1 >= 0.998
    print("ALL_27B_BATCH_DECODE_DYN_CRUN_PASSED", flush=True)


def build(out_dir, rows=8, max_slots=8, pages=1024):
    os.environ["RUN_MODE"] = "CRUN"
    import torch
    import axnn.dsl as ax
    from board_io import fix as board_io_fix
    from kernels.batch_decode_dyn_27b import batch_decode_qwen38_27b_dyn
    from scripts.meta_27b import build_27b_256k_multislot_metadata

    ax.init(chip_num=1)
    t0 = time.time()
    layout, banks = build_27b_256k_multislot_metadata(nb=TG_NB, max_slots=max_slots, pages=pages)
    kv_shape = banks["b3_kv0"].shape
    for bi in range(TG_NB):
        banks.pop(f"b3_kv{bi}", None)
    kv_all = torch.empty((TG_NB * pages, *kv_shape[1:]), dtype=torch.uint8).view(torch.float8_e4m3fn)

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    dst = out_p / f"qwen38_27b_batch_decode_b{rows}_dyn_s{max_slots}_256k_fp8kv.axmodel"

    builder = ax.builder(
        run_mode=ax.RunMode.CRUN,
        enable_cache=False,
        dump_path=str(out_p / f"build_bdec_b{rows}_dyn"),
    )(batch_decode_qwen38_27b_dyn.func)
    builder.simulate_for_1_chip = lambda: builder.dump_compiled_axmodel(dst)
    builder[4, 4](
        torch.empty((rows, TG_H), dtype=torch.bfloat16),
        kv_all=kv_all,
        kv_layer_stride=torch.tensor([pages], dtype=torch.int32),
        position_ids=torch.zeros((3, rows), dtype=torch.int32),
        request_count=torch.ones((1,), dtype=torch.int32),
        mamba_slots=torch.arange(rows, dtype=torch.int32),
        indptr=torch.arange(rows + 1, dtype=torch.int32),
        indices=torch.arange(pages, dtype=torch.int32),
        valid_kv_len=torch.ones((rows,), dtype=torch.int32),
        cache_location=torch.zeros((rows, 2), dtype=torch.int32),
        output=torch.empty((rows, TG_H), dtype=torch.bfloat16),
        layout=layout,
        **banks,
    )
    changed = board_io_fix(str(dst))
    print(f"Built {dst.name} ({dst.stat().st_size:,} B, board_io.fix={len(changed)}) in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crun", action="store_true")
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--max-slots", type=int, default=8)
    ap.add_argument("--pages", type=int, default=1024)
    ap.add_argument("--out", default=str(MB_DIR / "output_dyn"))
    args = ap.parse_args()
    if args.crun:
        run_crun()
    else:
        build(args.out, rows=args.rows, max_slots=args.max_slots, pages=args.pages)


if __name__ == "__main__":
    main()
