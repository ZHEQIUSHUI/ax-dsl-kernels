#!/usr/bin/env python3
"""Build the Qwen3.8-27B MTP M=8 kernel with the real 27B pack layout."""
from __future__ import annotations

import glob
import os
import shutil
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("SRC_KS", os.path.join(HERE, "..", "decode")))
sys.path.insert(0, HERE)
for k, v in dict(KVL="cell", BC="256", CORES="4", LMAX="262144", WFMT="mx8", WFMT4="1",
                 BLOCK="1", KVX="1", DEC_SPLIT="1", KV8="0", KV_UNROLL="4",
                 MODEL="/data/junda/hf/Qwen3.8-27B").items():
    os.environ.setdefault(k, v)

import torch
from loguru import logger

import axnn.dsl as ax
import q35_layer_mc as L
import q35_step as q
from group_common import dump_json
import q35_group as Q
from mtp_kernel import make_bundle
if os.environ.get("MTP_KERNEL", "m8") == "if":
    from mtp_m8_if_kernel import M8_IF_INPUTS as M8_INPUTS, M8_IF_OUTPUTS as M8_OUTPUTS, T, mtp_m8_if as mtp_m8
else:
    from mtp_m8_kernel import M8_INPUTS, M8_OUTPUTS, T, mtp_m8, mtp_m8_head
from mtp_ref import H, MtpWeights, ROT

MODEL = os.environ.get("MODEL", "/data/junda/hf/Qwen3.8-27B")
RUN_MODE = os.environ.get("RUN_MODE", "PYRUN")
QW_RANDOM = os.environ.get("QW_RANDOM", "1") == "1"
CORES = int(os.environ.get("CORES", "4"))
NBLK, BC, HKV, D = L.NBLK, L.BC, L.HKV, L.D


def dtype_name(dt):
    return {
        torch.bfloat16: "bfloat16", torch.float32: "float32", torch.int32: "int32",
        torch.float8_e4m3fn: "float8_e4m3fn", torch.float8_e8m0fnu: "float8_e8m0fnu",
        torch.float4_e2m1fn_x2: "float4_e2m1fn_x2",
    }.get(dt, str(dt).removeprefix("torch."))


def desc(name, t):
    return {"name": name, "shape": list(t.shape), "dtype": dtype_name(t.dtype)}


def lm_head_weights():
    if QW_RANDOM:
        wf = torch.randn((248320, H), dtype=torch.float32) * 0.02
    else:
        wf = Q.q.Weights(MODEL)("embed_tokens.weight").float()
    wq, sq = Q.K.quant_mxfp4(wf)
    return wq.view(torch.float4_e2m1fn_x2), sq.view(torch.float8_e8m0fnu)


def make_state(c0=0, full=None, norm=None):
    torch.manual_seed(23)
    e = torch.randn((1, T, H), dtype=torch.float32).bfloat16()
    h = torch.randn((1, T, H), dtype=torch.float32).bfloat16()
    cs = torch.zeros((T, 2, ROT // 2), dtype=torch.bfloat16)
    pn = torch.zeros((T, 3), dtype=torch.int32)
    mask = torch.zeros((T, NBLK, BC), dtype=torch.bfloat16)
    for t in range(T):
        p = c0 + t
        c, s = q.rope_cos_sin(p)
        cs[t, 0], cs[t, 1] = c, s
        pn[t] = torch.tensor([p, p // BC + 1, (p // BC) * 2 * BC + p % BC], dtype=torch.int32)
        mask[t] = L.mask_rows(p).reshape(NBLK, BC)
    case = dict(e=e, h=h, cs=cs, pn=pn, mask=mask, ntok=torch.tensor([T], dtype=torch.int32),
                kv=torch.zeros((NBLK, 2, BC, HKV * D), dtype=torch.bfloat16),
                hnext=torch.zeros((1, T, H), dtype=torch.bfloat16),
                hraw=torch.zeros((1, T, H), dtype=torch.bfloat16))
    if full is not None:
        case.update(wl=full[0], sl=full[1], hw=norm, full_on=torch.tensor([0], dtype=torch.int32),
                    ids=torch.zeros((1,), dtype=torch.int32), top_logits=torch.zeros((1,)),
                    logits=torch.zeros((1, full[0].shape[0]), dtype=torch.float32))
    return case


def main():
    out_dir = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "out_mtp_m8")
    os.makedirs(out_dir, exist_ok=True)
    W = MtpWeights(MODEL, random=QW_RANDOM)
    bundle, args, deq = make_bundle(W)
    packs = bundle.packs
    full = lm_head_weights()
    norm = torch.randn(H, dtype=torch.float32) * 0.02 + 1.0
    case = make_state(int(os.environ.get("C0", "0")), full, norm)
    is_if = os.environ.get("MTP_KERNEL", "m8") == "if"
    name = os.environ.get("NAME", "qwen35_mtp_m8_mx4_kvc_c16384_npu4")
    sub = os.environ.get("SUB", "m8if" if is_if else "m8")
    build = os.path.abspath(out_dir)
    os.makedirs(f"{build}/{sub}", exist_ok=True)
    os.chdir(f"{build}/{sub}")
    ax.init(chip_num=1, core_num=CORES)
    logger.info(f"building {name} ({RUN_MODE})")
    entry = mtp_m8_head if os.environ.get("FULL_HEAD", "0") == "1" and not is_if else mtp_m8
    k = ax.builder(run_mode=ax.RunMode(RUN_MODE), enable_cache=RUN_MODE == "CRUN", dump_path=f"{build}/{sub}")(entry)
    order = list(entry.__code__.co_varnames[: entry.__code__.co_argcount])
    kwargs = dict(case, **packs)
    k[CORES](*[kwargs[n] for n in order])
    if RUN_MODE == "CRUN":
        stem = entry.__name__
        paths = glob.glob(f"{build}/{sub}/cache/{stem}.*.compiled.axmodel")
        if not paths:
            raise RuntimeError("no compiled axmodel")
        dst = Path(out_dir) / f"{name}.axmodel"
        shutil.copy(max(paths, key=os.path.getmtime), dst)
        logger.info(f"wrote {dst} ({dst.stat().st_size} bytes)")
        if os.environ.get("CHAIN") == "1" and not is_if:
            sys.path.insert(0, os.environ.get("CHAIN_DIR", "/data/junda/work/qsmall/merge27/check"))
            import chain_util as CU
            nin, _ = CU.spec(str(dst))
            feeds = {n: kwargs[n] for n, _, _ in nin}
            feeds["full_on"] = torch.tensor([1], dtype=torch.int32)
            new = CU.run(str(dst), feeds)
            op = CU.old("qwen35_mtp_m8_mx4_kvc_c262144_npu4.axmodel")
            oin, _ = CU.spec(op)
            oldo = CU.run(op, {n: kwargs[n] for n, _, _ in oin})
            ok = True
            for n in ("hnext", "hraw", "kv"):
                ok &= CU.compare(f"mtp.m8.{n}", new[n], oldo[n])
            last = int(case["ntok"][0]) - 1
            hc = CU.run(CU.old("lm_head_combined_n248320_k5120_c4_npu4.axmodel"),
                        dict(x=oldo["hraw"].reshape(T, H)[last:last + 1], norm_w=case["hw"],
                             w=case["wl"], s=case["sl"]))
            ok &= CU.compare("mtp.m8.full.logits", new["logits"].reshape(1, -1), hc["out"].float())
            ok &= CU.compare("mtp.m8.full.ids", new["ids"], hc["ids"])
            ok &= CU.compare("mtp.m8.full.top_logits", new["top_logits"], hc["top_logits"])
            logger.info(f"CHAIN mtp.m8: {'ALL BITWISE' if ok else 'MISMATCH'}")
    io = {"kernel": name, "run_mode": RUN_MODE,
          "inputs": [desc(n, kwargs[n]) for n in M8_INPUTS],
          "outputs": [desc(n, kwargs[n]) for n in M8_OUTPUTS],
          "weight_packs": [desc(n, packs[n]) for n in packs]}
    dump_json(Path(out_dir) / f"{name}.inputs.json", io)
    with open(Path(out_dir) / f"{name}.layout", "w") as f:
        for p in bundle.pdt:
            f.write(f"{p} - 0 {packs[p].numel() * packs[p].element_size()}\n")
        f.write("\n".join(bundle.lines) + "\n")


if __name__ == "__main__":
    main()
