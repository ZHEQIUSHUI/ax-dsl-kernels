"""Driver to compile optimized pre_gdn variants using exact manifest.json ABI.

Supports Wave 3A `--hc-nvfp4` (with proper `load_tile(..., banks=banks)` staging
of per-layer `hc_{attn,ffn}_{down,up}_scale2` to avoid `bank_linear`'s silent
layer-0 `scale2` bug) and `OPT_NO_FFN_HC=1` (skips FFN HC read when MoE fuses it).
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NPU_DIR = Path(os.environ.get("Q4_NPU_DIR", "/data/qtang/qwen4-work/prefill_opt/npu_work"))
TOOLS_DIR = HERE.parent / "tools"
for p in (
    str(TOOLS_DIR),
    str(NPU_DIR / "r31_variants"),
    str(NPU_DIR / "sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn"),
    str(NPU_DIR / "sgl-kernel-axera/python"),
    str(NPU_DIR / "ax-kernels"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("Q38_V8G_DIR", str(NPU_DIR / "sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn"))
os.environ.setdefault("RUN_MODE", "CRUN")
os.environ.setdefault("ENABLE_CROSS_BLOCK_IDMA_PREFETCH", "0")
os.environ.setdefault("Q38_DISABLE_BUILD_CACHE", "1")
os.environ.setdefault("Q4_CONFIG", "35b_a3b")
os.environ.setdefault("Q4_SINGLE_LAYER", "0")
os.environ.setdefault("Q38_R31_VARIANTS", "1")
os.environ.setdefault("Q38_R31_FUSED", "1")
os.environ.setdefault("Q38_R31_ATTN_LEGACY", "1")
os.environ.setdefault("Q38_R31_FFN_PRIVATE", "1")
os.environ.setdefault("Q38_HC_SHARDED", "0")
os.environ.setdefault("Q38_GDN_FRESH_ZERO", "1")
os.environ.setdefault("Q38_GDN_STATE_SNAPSHOT", "1")
os.environ.setdefault("Q38_GDN_STATE_SINGLE_STORE", "1")
os.environ.setdefault("Q38_GDN_STATE_PRODUCT_FIX", "zero_out")
os.environ.setdefault("Q38_GDN_CHUNK_SIZE", "32")


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name, "")
    return int(v) if v else default


# Must set Q38_DENSE_* BEFORE importing dense_nvfp4 / pre_gdn_v2 (frozen at import time).
if "--hc-nvfp4" in sys.argv:
    os.environ["Q38_DENSE_NVFP4_GROUPS"] = "gdn,hc"
    os.environ["Q38_DENSE_FP8_GROUPS"] = "qsa,ple,shared,lm_head"
else:
    os.environ.setdefault("Q38_DENSE_NVFP4_GROUPS", "gdn")
    os.environ.setdefault("Q38_DENSE_FP8_GROUPS", "qsa,hc,ple,shared,lm_head")

import torch  # noqa: E402
torch.set_grad_enabled(False)
import axnn.dsl as ax  # noqa: E402
from axnn.dsl import parallel as axd  # noqa: E402

from build_q4a35 import install_mixed, make_tensor  # noqa: E402
from sgl_kernel_axera.models.bank_access import load_tile  # noqa: E402
from sgl_kernel_axera.models.kernel import create_kernel  # noqa: E402
import pre_gdn_v2 as base  # noqa: E402
from hc_sharded import hc_read_sharded_fast  # noqa: E402
from hc_fused import (  # noqa: E402
    hc_read_from_normed,
    hc_read_from_normed_private,
    hc_write_norm,
)

ROWS = base.ROWS
BRANCHES = base.BRANCHES
HIDDEN = base.HIDDEN


def pre_gdn_opt_value(
    res_in, layer_index, gdn_index, valid_tokens, state_active,
    res_mid, mixed_attn, injection_attn, mixed_ffn, injection_ffn,
    name_suffix="",
    **weights,
):
    rows = res_in.shape[0]
    assert rows == ROWS and res_in.shape[1:] == (BRANCHES, HIDDEN)
    no_ffn_hc = bool(_env_int("OPT_NO_FFN_HC", 0))
    layer_index = base._stage_scalar(layer_index)
    gdn_index = base._stage_scalar(gdn_index)
    valid_tokens = base._stage_scalar(valid_tokens)
    state_active = base._stage_scalar(state_active)
    banks = {}
    hc_attn, hc_ffn = base._hc_attn_ffn_fp8(weights, banks, layer_index)

    def _stage_hc_s2(hc_t):
        items = list(hc_t)
        if items[5] is not None:
            items[5] = load_tile(items[5], banks=banks)
        if items[7] is not None:
            items[7] = load_tile(items[7], banks=banks)
        return tuple(items)

    hc_attn = _stage_hc_s2(hc_attn)
    if not no_ffn_hc:
        hc_ffn = _stage_hc_s2(hc_ffn)
    start, stop = base._row_shard(rows)

    attn_tag = f"attn{name_suffix}"
    if os.environ.get("Q38_R43_HC_READ_RECIP") == "1":
        base._v8g.rmsnorm = base._v8g.rmsnorm_recip
    if os.environ.get("Q38_R31_ATTN_LEGACY") == "1":
        mixed = base._hc_read_rows_fp8(
            res_in, hc_attn, banks, mixed_attn, injection_attn, start, stop,
            tag=attn_tag,
        )
    else:
        mixed = hc_read_sharded_fast(
            res_in, hc_attn, banks, mixed_attn, injection_attn, start, stop,
            tag=attn_tag,
        )
    axd.pub(mixed_attn)
    axd.sub(mixed_attn)
    axd.pub(injection_attn)
    axd.sub(injection_attn)

    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"v10p_pre_gdn_branch{name_suffix}",
    )
    prior_state_scale = (
        None if os.environ.get("Q38_GDN_STATE_MASK") == "0" else state_active
    )
    fresh_prefill = os.environ.get("Q38_GDN_FRESH") == "1"
    if fresh_prefill:
        prior_state_scale = None
    base._gdn_layer(
        mixed, branch, base._gdn_weights_fp8(weights, banks, gdn_index),
        banks, rows, valid_tokens, prior_state_scale=prior_state_scale,
        fresh_prefill=fresh_prefill, chunk_size=base._v8g.GDN_CHUNK_SIZE,
        name_suffix=name_suffix,
    )

    if no_ffn_hc:
        tile = int(os.environ.get("Q38_R43_HC_TILE", "16"))
        for r0 in range(start, stop, tile):
            r1 = min(r0 + tile, stop)
            n = r1 - r0
            base_r = ax.dsl.load(res_in[r0:r1])
            inj_t = ax.dsl.cast(ax.dsl.load(injection_attn[r0:r1]), dtype=ax.fp32).reshape(n, BRANCHES, 1)
            br_t = ax.dsl.cast(branch[r0:r1], dtype=ax.fp32).reshape(n, 1, HIDDEN)
            upd = ax.dsl.add(base_r, ax.dsl.mul(br_t, inj_t, output_dtype=ax.fp32), output_dtype=ax.fp32)
            ax.dsl.store(upd, r=res_mid[r0:r1])
        return res_mid

    normed_local = ax.dsl.create_tensor(
        (stop - start, BRANCHES, HIDDEN), ax.bf16,
        name=f"v10p_pre_gdn_ffn_normed_local{name_suffix}",
    )
    private_ffn = os.environ.get("Q38_R31_FFN_PRIVATE") == "1"
    normed_all = None if private_ffn else ax.dsl.create_tensor(
        (rows, BRANCHES, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"v10p_pre_gdn_ffn_normed_all{name_suffix}",
    )
    hc_write_norm(
        res_in, branch, injection_attn, hc_ffn[0], banks, res_mid,
        normed_local, normed_all, start, stop,
        tile=int(os.environ.get("Q38_R43_HC_TILE", "16")),
        write_all=not private_ffn,
    )
    if private_ffn:
        hc_read_from_normed_private(
            normed_local, hc_ffn, banks, mixed_ffn, injection_ffn,
            start, stop, tag=f"ffn{name_suffix}",
        )
    else:
        hc_read_from_normed(
            normed_local, normed_all, hc_ffn, banks, mixed_ffn, injection_ffn,
            start, stop, tag=f"ffn{name_suffix}",
        )
    axd.pub(mixed_ffn)
    axd.sub(mixed_ffn)
    axd.pub(injection_ffn)
    axd.sub(injection_ffn)
    return res_mid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=HERE.parent / "manifest.json")
    ap.add_argument("--hc-nvfp4", action="store_true", help="Wave 3A NVFP4 hc_{attn,ffn}_{down,up} + scale2")
    args = ap.parse_args()

    ax.init(chip_num=1)
    install_mixed(NPU_DIR)

    wnames = set(base.WEIGHT_NAMES)
    kernel = create_kernel(pre_gdn_opt_value, wnames, run_mode=base.RUN_MODE)[4, 4]
    no_ffn_hc = bool(_env_int("OPT_NO_FFN_HC", 0))
    prefer_older = bool(_env_int("OPT_PREFER_OLDER_OCM", 1))
    if hasattr(kernel, "_prefer_older_ocm"):
        kernel._prefer_older_ocm = prefer_older
        print(f"prefer_older_ocm={prefer_older} no_ffn_hc={no_ffn_hc} hc_nvfp4={args.hc_nvfp4}", flush=True)

    manifest = json.loads(args.manifest.read_text())["kernels"]["pre_gdn"]
    descs = {d["name"]: dict(d) for d in manifest["in"] + manifest["out"]}
    if args.hc_nvfp4:
        for pfx in ("hc_attn", "hc_ffn"):
            descs[f"{pfx}_down"] = {"name": f"{pfx}_down", "shape": [40, 256, 4096], "dtype": 15}
            descs[f"{pfx}_down_scale"] = {"name": f"{pfx}_down_scale", "shape": [40, 256, 512], "dtype": 11}
            descs[f"{pfx}_down_scale2"] = {"name": f"{pfx}_down_scale2", "shape": [40, 1], "dtype": 3}
            descs[f"{pfx}_up"] = {"name": f"{pfx}_up", "shape": [40, 8192, 128], "dtype": 15}
            descs[f"{pfx}_up_scale"] = {"name": f"{pfx}_up_scale", "shape": [40, 8192, 16], "dtype": 11}
            descs[f"{pfx}_up_scale2"] = {"name": f"{pfx}_up_scale2", "shape": [40, 1], "dtype": 3}

    sig = inspect.signature(kernel.func)
    pos_args, kw_args = [], {}
    for pname, param in sig.parameters.items():
        if pname not in descs:
            continue
        t = make_tensor(descs[pname], torch)
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD) and param.default is inspect.Parameter.empty:
            pos_args.append(t)
        else:
            kw_args[pname] = t

    t0 = time.monotonic()
    kernel._prepare_context(pos_args, kw_args)
    kernel._compile_graph()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    kernel.dump_compiled_axmodel(args.out)
    md5 = hashlib.md5(args.out.read_bytes()).hexdigest()
    print(f"COMPILED {args.out} ({args.out.stat().st_size:,} B, md5={md5}) in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
