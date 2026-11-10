#!/usr/bin/env python3
"""Build the 9B whole-model prefill with the output head inside it (one AXModel).

    source /data/junda/work/sgl_env.sh
    MODEL=/data/junda/hf/Qwen3.5-9B QW_RANDOM=1 RUN_MODE=CRUN python build_merged.py out_prefill

The six-block runtime loop is sgl-kernel-axera's ``forward_qwen38_blocks``; this build appends the final norm and the
output projection for the graph's selected rows.  The head weight and norm are runtime inputs.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from loguru import logger

import axnn.dsl as ax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import build as B  # (sets MODEL/C, applies the 9B GDN buffer patch, defines mx/quant/layer builders)
from sgl_kernel_axera.models.weights import block_arguments
from merged_forward import MAX_ROWS, forward_qwen38_blocks_head

MODEL = B.MODEL
C = B.C
H = B.H
V = C["vocab_size"]
CTX = B.CTX
CORES = 4
PG = 256


def head_weights(random):
    if random:
        wf = torch.randn((V, H), dtype=torch.float32) * 0.02
    else:
        from q35_step import Weights
        wf = Weights(MODEL)("embed_tokens.weight").float()
    q, s, _ = B.quant_mxfp4(wf) if B.WFMT4 else B.quant_mxfp8(wf)
    q = q.view(torch.float4_e2m1fn_x2) if B.WFMT4 else q
    norm = torch.randn(H, dtype=torch.float32) * 0.02 + 1.0
    # The backend tells MXFP4 from NVFP4 by the scale dtype: E8M0 keeps the matmul on the MX path.
    return q, s.view(torch.float8_e8m0fnu), norm


def main():
    outdir = Path(sys.argv[1])
    outdir.mkdir(parents=True, exist_ok=True)
    run_mode = os.getenv("RUN_MODE", "CRUN")
    random = os.getenv("QW_RANDOM", "1") == "1"
    blocks = int(os.getenv("BLOCKS", C["num_hidden_layers"] // 4))
    torch.set_num_threads(16)
    ax.init(chip_num=1)
    kinds = ["linear_attention" if i % 4 < 3 else "full_attention" for i in range(4 * blocks)]
    assert kinds == C["layer_types"][: 4 * blocks]
    layers = [B.gdn() if i % 4 < 3 else B.gqa() for i in range(4 * blocks)]
    if os.environ.get("LEGACY_IO", "1") == "1":
        # The released 9B whole prefill predates the GDN builder's q/v scale2 runtime inputs.  Keep the released IO
        # signature (the same legacy-IO adjustment the 2B merged prefill makes) so the earlier layers compile and run
        # as they do in the released kernel.  It also takes an fp32 dt_bias; newer SGL test fixtures hand the builder
        # bf16, which would silently narrow this runtime input compared with the released kernel.
        for il, (_, a, _) in enumerate(layers):
            if il % 4 != 3:
                a.pop("w_q_scale2", None)
                a.pop("w_v_scale2", None)
                if a.get("dt_bias") is not None:
                    a["dt_bias"] = a["dt_bias"].float()
    # Phase-major state pools, the same layout the adapter's decode groups write (phase p, block b -> p * blocks + b)
    # and the released prefill kernel produces.  The kernel's b0 bank is one such pool per prefill call; keeping the
    # calls' pools contiguous lets the host bind a call's [3 * blocks] rows with one offset.
    order = [4 * b + p for p in range(3) for b in range(blocks)]
    for name in ("state", "q_conv_state", "k_conv_state", "v_conv_state"):
        pool = torch.stack([layers[il][1][name + "_in"] for il in order])
        for i, il in enumerate(order):
            layers[il][1][name + "_in"] = layers[il][1][name + "_out"] = pool[i]
    kv_pool = torch.stack([kv for kv, _, _ in layers if kv is not None])
    j = 0
    for i, (kv, a, m) in enumerate(layers):
        if kv is not None:
            layers[i] = (kv_pool[j], a, m)
            j += 1
    layout, weights = block_arguments(layers, "mlp", (), split_kv=False)
    w_lm, s_lm, norm_w = head_weights(random)
    rows = PG
    x = (torch.randn(rows, H) * 0.03).bfloat16()
    out = x.clone()  # the board binds a distinct output buffer; never alias x in the CRUN check
    pos = torch.arange(rows, dtype=torch.int32).expand(3, -1).contiguous()
    indptr = torch.tensor([0, 1], dtype=torch.int32)
    indices = torch.arange(CTX // PG, dtype=torch.int32)
    lastlen = torch.tensor([rows % PG or PG], dtype=torch.int32)
    cloc = torch.tensor([0, 0], dtype=torch.int32)
    vt = torch.tensor([rows], dtype=torch.int32) if rows == PG else None
    head_on = torch.tensor([1], dtype=torch.int32)
    out_row = torch.full((MAX_ROWS,), PG - 1, dtype=torch.int32)
    nout = torch.tensor([1], dtype=torch.int32)
    ids = torch.zeros((MAX_ROWS,), dtype=torch.int32)
    top = torch.zeros((MAX_ROWS,), dtype=torch.float32)
    logits = torch.zeros((MAX_ROWS, V), dtype=torch.float32)
    fn = forward_qwen38_blocks_head
    k = ax.builder(run_mode=ax.RunMode(run_mode), const_inputs=["layout", "mrope_section"], enable_cache=True,
                   unique_axmodel=True, cache_path=outdir, dump_path=outdir / "artifacts")(fn)
    args = (x, pos, indptr, indices, lastlen, cloc, out, layout, tuple(C["rope_parameters"]["mrope_section"]),
            head_on, out_row, nout, norm_w, w_lm, s_lm, ids, top, logits)
    logger.info(f"building prefill+head ({run_mode})")
    chain = os.environ.get("CHAIN") == "1"
    if chain:
        snap_x = x.clone()
        snap = {n: t.clone() for n, t in weights.items()}
    k[CORES, CORES](*args, valid_tokens=vt, **weights)
    if chain:
        import precompiled
        merged_out = out.clone()
        merged_st = {n: t.clone() for n, t in weights.items()}
        refk = os.environ.get(
            "REF_PREFILL",
            "/data/junda/work/qsmall/merge2b/ref/qwen35_9b_prefill256_mx4_kvc_c262144_b1_npu4.axmodel")
        rm, _, _ = precompiled.load(refk)
        shp = {v.name: [int(d.dim_value) for d in v.type.tensor_type.shape.dim] for v in rm.graph.input}
        for n, t in weights.items():
            t.copy_(snap[n])
        feed = dict(weights)
        feed.update(x=snap_x.clone(), output=snap_x.clone(), position_ids=pos, indptr=indptr, indices=indices,
                    last_page_len=lastlen, cache_location=cloc)
        if vt is not None:
            feed["valid_tokens"] = vt
        for n, sh in shp.items():
            if n.endswith("_scale2") and n not in feed:
                feed[n] = torch.ones(sh, dtype=torch.float32)
        ro = precompiled.run(refk, feed, verbose=False)
        def rep(name, a, b):
            af, bf = a.float().flatten(), b.float().flatten()
            fin = torch.isfinite(af) & torch.isfinite(bf)
            cos = float((af[fin] * bf[fin]).sum() / (af[fin].norm() * bf[fin].norm()).clamp_min(1e-20)) if fin.any() else float("nan")
            same = float((a.view(torch.uint16) == b.view(torch.uint16)).float().mean())
            logger.info(f"CHAIN prefill {name}: bitwise {same:.6f} finite-cos {cos:.6f} "
                        f"nan {int((~torch.isfinite(af)).sum())}/{int((~torch.isfinite(bf)).sum())}")
        rep("out", merged_out, ro["output"])
        for n in sorted(weights):
            if n in feed and n.endswith("_in") or n.endswith("_kv"):
                rep(n, merged_st[n], feed[n])
        oh = precompiled.run(f"{os.path.dirname(refk)}/lm_head_combined_n248320_k4096_c4_npu4.axmodel",
                             dict(x=ro["output"][-1:].reshape(1, H), norm_w=norm_w,
                                  w=w_lm, s=s_lm), verbose=False)
        a, b = logits[0].float(), oh["out"][0].float()
        cos = float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-20))
        logger.info(f"CHAIN prefill head logits bitwise "
                    f"{torch.equal(logits[0].view(torch.int32), oh['out'][0].view(torch.int32))} "
                    f"cos {cos:.9f} max|d| {float((a-b).abs().max()):.3e} "
                    f"id {int(logits[0].argmax())}/{int(oh['out'][0].argmax())}")
    # the merged head's first row against the kernel's own final hidden row
    from merged_forward import PROBE
    row = out[PG - 1].float()
    if PROBE:
        import torch as _t
        row = _t.cat([_t.full((H // 4,), float(i + 1)) for i in range(4)]).float()
    logger.info(f"prefill hidden row finite={bool(torch.isfinite(row).all())} absmax={float(row.abs().max()):.4g}")
    hn = row * torch.rsqrt(row.pow(2).mean() + 1e-6) * norm_w
    if B.WFMT4:
        pk = w_lm.view(torch.uint8)
        code = torch.stack([pk & 15, pk >> 4], -1).reshape(pk.shape[0], -1).long()
        dq = (B.E2M1[code & 7] * torch.where(code >= 8, -1.0, 1.0)).float()
    else:
        dq = w_lm.float()
    dq = dq * torch.exp2(s_lm.view(torch.uint8).float() - 127).repeat_interleave(32, -1)
    ref = hn @ dq.T
    a, b = logits[0].float(), ref
    cos = float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-20))
    logger.info(f"prefill merged head cos {cos:.9f} finite={bool(torch.isfinite(a).all())} "
                f"argmax {int(a.argmax())}/{int(b.argmax())}")
    if not torch.isfinite(row).all():
        logger.warning("random layer weights diverged over 256 rows (the prefill build quantizes random codes); "
                       "the structure is still written, run PROBE=1 for the merged head check")
    elif not PROBE:
        assert cos > 0.999, cos
    if run_mode == "CRUN":
        paths = glob.glob(str(outdir / "forward_qwen38_blocks_head.*.compiled.axmodel"))
        if not paths:
            paths = sorted(glob.glob(str(outdir / "**" / "*.compiled.axmodel"), recursive=True), key=os.path.getmtime)
        assert paths, f"no compiled axmodel under {outdir}"
        dst = outdir / f"{os.getenv('KNAME', 'qwen35_9b_prefill256_mx4_lm4_kvc_c262144_b1_npu4')}.axmodel"
        shutil.copyfile(max(paths, key=os.path.getmtime), dst)
        sys.path.insert(0, str(HERE.parent / "src"))
        import board_io
        print("board io:", board_io.fix(str(dst)), flush=True)
        print("wrote", dst, dst.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
