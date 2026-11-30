#!/usr/bin/env python3
"""CRUN real-weight T=1 Inkling layer versus the official transformers layer output."""
from __future__ import annotations

import argparse, os, sys, time
import numpy as np
import torch

ROOT = "/data/junda/work/qsmall/inkling"
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "kernels"))
from inkling2_gguf_torch import GGUFWeights  # noqa: E402
from inkling2_layer import inkling2_decode_layer  # noqa: E402
from inkling2_torch_ref import layer_forward as torch_layer_forward  # noqa: E402


def T(x):
    return x.transpose(0, 1).contiguous() if x.ndim == 2 else x


def build_weights(layer, full):
    g = GGUFWeights()
    p = f"blk.{layer}."
    w = {}
    def q(name, key):
        a, b, c = g.quantized(p + name)
        w[key], w[key + "_s"], w[key + "_s2"] = a, b, c
    q("attn_q.weight", "wq")
    q("attn_k.weight", "wk")
    q("attn_v.weight", "wv")
    q("attn_output.weight", "wo")
    q("attn_gate.weight", "attn_gate")
    if full:
        w["attn_q_norm_w"] = g.dense(p + "attn_q_input_norm.weight").float()
        w["attn_k_norm_w"] = g.dense(p + "attn_k_input_norm.weight").float()
        w["attn_v_norm_w"] = g.dense(p + "attn_v_input_norm.weight").float()
        w["k_conv_static"] = g.dense(p + "k_conv_static.weight").float().T.contiguous()
        w["v_conv_static"] = g.dense(p + "v_conv_static.weight").float().T.contiguous()
        w["k_conv_proj"] = g.dense(p + "k_conv_proj.weight").float()
        w["v_conv_proj"] = g.dense(p + "v_conv_proj.weight").float()
        w["attn_input_q"] = g.dense(p + "attn_input_q.weight").float().contiguous()
    else:
        w["attn_norm_w"] = g.dense(p + "attn_norm.weight").float()
        w["k_conv"] = g.dense(p + "k_conv.weight").float().T.contiguous()
        w["v_conv"] = g.dense(p + "v_conv.weight").float().T.contiguous()
        w["attn_input_q"] = torch.zeros((3, 2304), dtype=torch.float32)
    w["q_scale"] = g.dense(p + "attn_q_scale.weight").float().contiguous()
    w["rel_linear"] = g.dense(p + "attn_rel_linear.weight").float().contiguous()
    w["rel_scale"] = g.dense(p + "attn_rel_scale.weight").float().contiguous()
    w["rel_proj"] = g.dense(p + "attn_rel_proj.weight").float().contiguous()
    w["sink_proj"] = g.dense(p + "attn_sink_proj.weight").float().contiguous()
    w["attn_conv"] = g.dense(p + "attn_conv.weight").float().T.contiguous()
    w["mlp_conv"] = g.dense(p + "mlp_conv.weight").float().T.contiguous()
    w["mlp_input_q"] = g.dense(p + "mlp_input_q.weight").float().reshape(2304)
    w["ffn_norm_w"] = g.dense(p + "ffn_norm.weight").float()
    w["router_w"] = g.dense(p + "ffn_gate_inp.weight").bfloat16().contiguous()
    w["router_b"] = g.dense(p + "exp_probs_b.weight").float().reshape(128)
    w["wup"], w["wup_s"], w["wup_s2"] = g.quantized_experts(p + "ffn_gate_up_exps.weight")
    w["wdn"], w["wdn_s"], w["wdn_s2"] = g.quantized_experts(p + "ffn_down_exps.weight")
    return w


def cosine(a, b):
    return float(torch.nn.functional.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0))


def bank_from_torch_packs(packs, u):
    """Materialise one layer from the flat torch packs (packed tensors stay packed)."""
    import inkling2_packs as pm

    out = {}
    for key, (pack, off, shape, _) in pm.LAYOUT[u].items():
        t = packs[pack]
        n = 1
        for d in shape:
            n *= d
        if pack in ("misc", "misc_bf16"):
            out[key] = t[off:off + n].reshape(*shape)
        else:
            out[key] = t[off:off + 1].reshape(*shape)
    return out


def run(layer, packed_bf16=False):
    full = layer in (5, 11, 17, 23)
    ref = torch.load(os.path.join(ROOT, "ref/gpu_all/decode_layer_inputs.pt"), map_location="cpu")["L5" if full else "L0"]
    x = ref["hidden"].reshape(1, 2304).bfloat16()
    blocks = ref["blocks"].reshape(-1, 2304).bfloat16()
    nb = 0 if layer == 0 else blocks.shape[0]
    if nb == 0:
        blocks = torch.zeros((1, 2304), dtype=torch.bfloat16)
    keys = ref["keys"].reshape(8, -1, 128).bfloat16().transpose(0, 1).contiguous()
    vals = ref["values"].reshape(8, -1, 128).bfloat16().transpose(0, 1).contiguous()
    conv = ref["conv"]
    def conv_history(x):
        # Official cache is [1, C, 4] (channel-major). The kernel consumes [4, C].
        return x.reshape(x.shape[1], 4).transpose(0, 1).contiguous().float()
    kstate = conv_history(conv[0])
    vstate = conv_history(conv[1])
    pastate = conv_history(conv[2])
    pmstate = conv_history(conv[3])
    pos = torch.tensor([keys.shape[0]], dtype=torch.int32)
    rel_idx = torch.arange(keys.shape[0], -1, -1, dtype=torch.int32)
    w = build_weights(layer, full)
    from crun_inkling2_full_decode import build_weights as _bw2
    _w2 = _bw2(GGUFWeights(), layer)
    w.update({k: v for k, v in _w2.items() if k.startswith("msg")})
    print("msg keys", sorted(k for k in w if k.startswith("msg")), flush=True)
    if packed_bf16:
        import inkling2_packs as pm
        packs = pm.build_packs(GGUFWeights())
        w = bank_from_torch_packs(packs, layer)
        for key in pm.BF16_MISC:
            if key in w:
                assert w[key].dtype == torch.bfloat16, (key, w[key].dtype)
        print(f"layer {layer}: using packed BF16 misc bank", flush=True)
    print(f"layer {layer} full={full} x={tuple(x.shape)} blocks={nb} K={keys.shape[1]+1} weights={len(w)}", flush=True)

    from sgl_kernel_axera.models.kernel import create_kernel
    import axnn.dsl as ax
    outdir = os.path.join(ROOT, "output", f"msgold_layer{layer}")
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    kernel = create_kernel(inkling2_decode_layer, w, run_mode=ax.RunMode.CRUN,
                           enable_cache=False, dump_path=outdir)
    print(f"registered in {time.time()-t0:.1f}s", flush=True)
    ax.init(chip_num=1, core_num=1)
    y = torch.empty((1, 2304), dtype=torch.bfloat16)
    boundary = layer % 6 == 0
    bo = torch.empty((nb + 1 if boundary else nb, 2304), dtype=torch.bfloat16)
    ko = torch.empty_like(kstate); vo = torch.empty_like(vstate)
    pao = torch.empty_like(pastate); pmo = torch.empty_like(pmstate)
    g_=torch.Generator().manual_seed(7); messages = (torch.randn((1, 4, 2304), generator=g_)*float(os.environ.get("MSG_SCALE","1.0"))).bfloat16()
    dbg = {name: torch.empty(shape, dtype=torch.bfloat16) for name, shape in {
        "q": (1, 3072), "k": (1, 1024), "v": (1, 1024), "attn": (1, 3072),
        "gated": (1, 3072), "post_attn": (1, 2304), "residual": (1, 2304),
        "moe_in": (1, 2304), "moe": (1, 2304), "post_mlp": (1, 2304)}.items()}
    dbg["rel"] = torch.empty((24, keys.shape[0] + 1), dtype=torch.bfloat16)
    dbg["sink"] = torch.empty((24, 1), dtype=torch.bfloat16)
    t0 = time.time()
    kernel[1](x, pos, blocks, keys, vals, rel_idx, kstate, vstate, pastate, pmstate, messages,
              w["attn_input_q"], w["mlp_input_q"], y, bo, ko, vo, pao, pmo,
              dbg["q"], dbg["k"], dbg["v"], dbg["rel"], dbg["sink"], dbg["attn"],
              dbg["gated"], dbg["post_attn"], dbg["residual"], dbg["moe_in"],
              dbg["moe"], dbg["post_mlp"],
              has_attn_input=(layer != 0), full_layer=full, boundary=boundary,
              num_blocks_in=nb, use_messages=True)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    print(f"CRUN launch {time.time()-t0:.1f}s", flush=True)
    torch.save(dict(y=y, ko=ko, vo=vo, pao=pao, pmo=pmo), os.path.join(ROOT, "mc", "msg_old_L%d.pt" % layer)); print("SAVED", flush=True); return
    exp = ref["output"].reshape(1, 2304)
    cos = cosine(y, exp)
    rel = float((y.float()-exp.float()).norm()/exp.float().norm())
    print(f"layer {layer}: y cos={cos:.7f} rel={rel:.4e} maxabs={(y.float()-exp.float()).abs().max().item():.4e}", flush=True)
    for tag, got, want in (("kstate", ko, ref["conv_after"][0]), ("vstate", vo, ref["conv_after"][1]),
                           ("pastate", pao, ref["conv_after"][2]), ("pmstate", pmo, ref["conv_after"][3])):
        want = conv_history(want)
        want = want.reshape(got.shape)
        if want.numel():
            print(f"  {tag} cos={cosine(got, want):.7f} rel={(got.float()-want.float()).norm()/want.float().norm():.4e}", flush=True)
    stages = torch.load(os.path.join(ROOT, "ref/gpu_all/layer0_stages.pt"), map_location="cpu")["cap"] if layer == 0 else {}
    stage_map = {
        "q": ("q_proj", (1, 3072)), "k": ("k_proj", (1, 1024)), "v": ("v_proj", (1, 1024)),
        "rel": ("rel_bias", (24, keys.shape[0] + 1)), "sink": ("sink_proj", (24, 1)),
        "post_attn": ("post_attention_convolution", (1, 2304)),
        "moe_in": ("mlp_input", (1, 2304)), "moe": ("moe", (1, 2304)),
        "post_mlp": ("post_mlp_convolution", (1, 2304)),
    }
    for name, (ref_name, shape) in stage_map.items():
        if ref_name not in stages:
            continue
        want = stages[ref_name]["out"]
        if isinstance(want, tuple):
            continue
        want = want.float().reshape(dbg[name].shape)
        print(f"  {name:10s} cos={cosine(dbg[name], want):.7f} "
              f"rel={(dbg[name].float()-want).norm()/want.norm():.4e}", flush=True)

    cpu = torch_layer_forward(
        GGUFWeights(), layer, x, blocks if nb else torch.empty((0, 2304)),
        keys.transpose(0, 1).contiguous(), vals.transpose(0, 1).contiguous(),
        rel_idx, (kstate, vstate, pastate, pmstate), pos.item(),
        w["attn_input_q"], full=full, boundary=boundary)
    print("  CPU-NVFP4 vs CRUN:", flush=True)
    for name in ("q", "k", "v", "rel", "sink", "post_attn", "moe_in", "moe", "post_mlp"):
        got = dbg[name].float().reshape(-1)
        want = cpu[name].float().reshape(-1)
        print(f"    {name:10s} cos={cosine(got, want):.7f} "
              f"rel={(got-want).norm()/want.norm():.4e}", flush=True)
    for tag, got, want in (("y", y, cpu["y"]), ("kstate", ko, cpu["kstate"]),
                           ("vstate", vo, cpu["vstate"]), ("pastate", pao, cpu["pastate"]),
                           ("pmstate", pmo, cpu["pmstate"])):
        print(f"    {tag:10s} cos={cosine(got, want):.7f} "
              f"rel={(got.float()-want.float()).norm()/want.float().norm():.4e}", flush=True)
    assert cos > 0.999, cos


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--packed-bf16", action="store_true")
    a = ap.parse_args()
    run(a.layer, a.packed_bf16)
