#!/usr/bin/env python3
"""CRUN whole-model decode: 48 applications, 24 reused physical layer kernels."""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = "/data/junda/work/qsmall/inkling"
for p in ("tools", "kernels"):
    sys.path.insert(0, os.path.join(ROOT, p))
from inkling2_gguf_torch import GGUFWeights  # noqa: E402
from inkling2_layer import inkling2_decode_layer  # noqa: E402
from inkling2_message import inkling2_message_decode  # noqa: E402
from inkling2_head import inkling2_decode_head  # noqa: E402
from inkling2_packs import BF16_MISC  # noqa: E402

H = 2304
FULL = {5, 11, 17, 23}


def cosine(a, b):
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0))


def conv_hist(x):
    return x.reshape(x.shape[1], 4).transpose(0, 1).contiguous().float()


def build_weights(g, layer):
    full = layer in FULL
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
        w["attn_input_q"] = (g.dense(p + "attn_input_q.weight").float().contiguous()
                             if layer else torch.zeros((3, H), dtype=torch.float32))
    else:
        w["attn_norm_w"] = g.dense(p + "attn_norm.weight").float()
        w["k_conv"] = g.dense(p + "k_conv.weight").float().T.contiguous()
        w["v_conv"] = g.dense(p + "v_conv.weight").float().T.contiguous()
        w["attn_input_q"] = (g.dense(p + "attn_input_q.weight").float().contiguous()
                             if layer else torch.zeros((3, H), dtype=torch.float32))
    w["q_scale"] = g.dense(p + "attn_q_scale.weight").float().contiguous()
    w["rel_linear"] = g.dense(p + "attn_rel_linear.weight").float().contiguous()
    w["rel_scale"] = g.dense(p + "attn_rel_scale.weight").float().contiguous()
    w["rel_proj"] = g.dense(p + "attn_rel_proj.weight").float().contiguous()
    w["sink_proj"] = g.dense(p + "attn_sink_proj.weight").float().contiguous()
    w["attn_conv"] = g.dense(p + "attn_conv.weight").float().T.contiguous()
    w["mlp_conv"] = g.dense(p + "mlp_conv.weight").float().T.contiguous()
    w["mlp_input_q"] = g.dense(p + "mlp_input_q.weight").float().reshape(H)
    w["ffn_norm_w"] = g.dense(p + "ffn_norm.weight").float()
    w["router_w"] = g.dense(p + "ffn_gate_inp.weight").bfloat16().contiguous()
    w["router_b"] = g.dense(p + "exp_probs_b.weight").float().reshape(128)
    w["wup"], w["wup_s"], w["wup_s2"] = g.quantized_experts(p + "ffn_gate_up_exps.weight")
    w["wdn"], w["wdn_s"], w["wdn_s2"] = g.quantized_experts(p + "ffn_down_exps.weight")
    if p + "msg_down.weight" in g.by_name:
        w["msg_down"] = g.dense(p + "msg_down.weight").float().contiguous()
        w["msg_forget"] = g.dense(p + "msg_forget.weight").float().contiguous()
        w["msg_gain"] = g.dense(p + "msg_gain.weight").float().contiguous()
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", default=os.path.join(ROOT, "ref/gpu_all/decode_full_model.pt"))
    ap.add_argument("--cpu-ref", default=os.path.join(ROOT, "ref/gpu_all/cpu_full_decode.pt"))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=48)
    ap.add_argument("--misc-bf16", action="store_true",
                    help="evaluate the candidate BF16 misc pack; default keeps the existing F32 path")
    ap.add_argument("--out", default=os.path.join(ROOT, "ref/crun_full_decode.pt"))
    ap.add_argument("--reuse-pre", action="store_true",
                    help="reuse the saved post-app-47 hidden/blocks and only rebuild/run the head")
    a = ap.parse_args()
    cap = torch.load(a.capture, map_location="cpu")
    cpu = torch.load(a.cpu_ref, map_location="cpu") if os.path.exists(a.cpu_ref) else None
    g = GGUFWeights()
    from sgl_kernel_axera.models.kernel import create_kernel
    import axnn.dsl as ax
    ax.init(chip_num=1, core_num=1)

    pre_path = a.out + ".pre_head.pt"
    reuse = a.reuse_pre and os.path.exists(pre_path)
    if reuse:
        ck = torch.load(pre_path, map_location="cpu")
        hidden = ck["hidden"].bfloat16()
        blocks = ck["blocks"].bfloat16()
        print(f"reuse pre-head state {pre_path} blocks={tuple(blocks.shape)}", flush=True)
    else:
        kextra = {u: build_weights(g, u) for u in sorted(set(c[0] for c in app_plan()))}
        if a.misc_bf16:
            for u, w in kextra.items():
                for key in BF16_MISC:
                    if key in w:
                        w[key] = w[key].bfloat16().contiguous()
            print("whole-model decode: BF16 misc candidate", flush=True)
        kernels = {}
        # message kernel, one physical graph reused for all loop layers
        msg_kernel = create_kernel(inkling2_message_decode, {}, run_mode=ax.RunMode.CRUN,
                                   enable_cache=False, dump_path=os.path.join(ROOT, "output/full_decode/msg"))
        # per-physical-layer kernel, exact block count fixed by that layer's role
        for u in sorted(kextra):
            nb = 0 if u == 0 else 3 if u in (13, 14, 15, 16, 17, 18) else 2 if u in (7, 8, 9, 10, 11, 12) else 1
            if u in (19, 20, 21, 22, 23):
                nb = 4
            kernels[u] = create_kernel(
                inkling2_decode_layer, kextra[u], run_mode=ax.RunMode.CRUN, enable_cache=False,
                dump_path=os.path.join(ROOT, f"output/full_decode/l{u}"))

        def cache_for(i):
            c = cap["cache_before"][cap["calls"][i]["cache_idx"]]
            keys = c["keys"].reshape(8, -1, 128).bfloat16().transpose(0, 1).contiguous()
            vals = c["values"].reshape(8, -1, 128).bfloat16().transpose(0, 1).contiguous()
            return keys, vals, [conv_hist(c["conv"][j]) for j in range(4)]

        def call_layer(i, u, hidden, blocks, nb, messages, use_msg):
            keys, vals, hist = cache_for(i)
            pos = torch.tensor([keys.shape[0]], dtype=torch.int32)
            rel_idx = torch.arange(keys.shape[0], -1, -1, dtype=torch.int32)
            kstate, vstate, pastate, pmstate = hist
            boundary = (u % 6 == 0)
            bo = torch.empty((nb + 1 if boundary else max(nb, 1), H), dtype=torch.bfloat16)
            nb_in = nb
            y = torch.empty((1, H), dtype=torch.bfloat16)
            ko = torch.empty_like(kstate); vo = torch.empty_like(vstate)
            pao = torch.empty_like(pastate); pmo = torch.empty_like(pmstate)
            dbg = {name: torch.empty(shape, dtype=torch.bfloat16) for name, shape in {
                "q": (1, 3072), "k": (1, 1024), "v": (1, 1024), "attn": (1, 3072),
                "gated": (1, 3072), "post_attn": (1, 2304), "residual": (1, 2304),
                "moe_in": (1, 2304), "moe": (1, 2304), "post_mlp": (1, 2304)}.items()}
            dbg["rel"] = torch.empty((24, keys.shape[0] + 1), dtype=torch.bfloat16)
            dbg["sink"] = torch.empty((24, 1), dtype=torch.bfloat16)
            blocks_in = blocks if nb else torch.zeros((1, H), dtype=torch.bfloat16)
            t0 = time.time()
            kernels[u][1](hidden, pos, blocks_in, keys, vals, rel_idx, kstate, vstate, pastate, pmstate,
                          messages, kextra[u]["attn_input_q"], kextra[u]["mlp_input_q"],
                          y, bo, ko, vo, pao, pmo,
                          dbg["q"], dbg["k"], dbg["v"], dbg["rel"], dbg["sink"], dbg["attn"],
                          dbg["gated"], dbg["post_attn"], dbg["residual"], dbg["moe_in"],
                          dbg["moe"], dbg["post_mlp"],
                          has_attn_input=(u != 0), full_layer=(u in FULL), boundary=boundary,
                          num_blocks_in=nb_in, use_messages=use_msg)
            print(f"app {i:02d} u{u:02d} B{nb} launch {time.time()-t0:.1f}s", flush=True)
            return y, bo, ko, vo, pao, pmo

        hidden = cap["calls"][0]["hidden"].reshape(1, H).bfloat16()
        blocks = torch.empty((0, H), dtype=torch.bfloat16)
        msg_q = g.dense("message_input_q.weight")
        outs = []
        plan = app_plan()

        def check(i, y):
            cg = cosine(y, cap["calls"][i]["output"])
            cs = None if cpu is None else cosine(y, cpu["states"][i]["y"])
            print(f"app {i:02d} u{plan[i][0]:02d} p{plan[i][1]} cos_gpu={cg:.7f}"
                  + (f" cos_cpu={cs:.7f}" if cs is not None else ""), flush=True)
            return cg, cs

        def run(i, msg, use_msg):
            nonlocal hidden, blocks
            u, p, _ = plan[i]
            nb = blocks.shape[0]
            y, bo, *_ = call_layer(i, u, hidden, blocks, nb, msg, use_msg)
            check(i, y)
            hidden, blocks = y, bo
            return y

        for u in range(6):
            run(len(outs), torch.zeros((1, 4, H), dtype=torch.bfloat16), False)
            outs.append(u)
        pre_hidden, pre_blocks = hidden, blocks
        for u in range(6, 18):
            run(len(outs), torch.zeros((1, 4, H), dtype=torch.bfloat16), False)
            outs.append(u)
        prev_hidden, prev_blocks = hidden, blocks[-1:]

        for p in (1, 2):
            hidden, blocks = pre_hidden, pre_blocks
            for li, u in enumerate(range(6, 18)):
                q = msg_q[li].contiguous()
                mo = torch.empty((1, 4, H), dtype=torch.bfloat16)
                msg_kernel[1](prev_blocks.reshape(-1, H).contiguous(), prev_hidden.reshape(-1, H).contiguous(),
                              q.reshape(-1, H).contiguous(), mo)
                cg = cosine(mo, cap["calls"][len(outs)]["messages"].reshape(1, 4, H))
                print(f"message app {len(outs):02d} L{li} cos_gpu={cg:.7f}", flush=True)
                run(len(outs), mo, True)
                outs.append(u)
            prev_hidden, prev_blocks = hidden, blocks[-1:]

        for u in range(18, 24):
            run(len(outs), torch.zeros((1, 4, H), dtype=torch.bfloat16), False)
            outs.append(u)

        torch.save({"hidden": hidden.cpu(), "blocks": blocks.cpu()}, pre_path)
        print(f"saved pre-head state {pre_path} blocks={tuple(blocks.shape)}", flush=True)

    head_w, head_s, head_s2 = g.quantized("output.weight")
    head_kernel = create_kernel(inkling2_decode_head, {
        "head_w": head_w, "head_s": head_s, "head_s2": head_s2,
    }, run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=os.path.join(ROOT, "output/full_decode/head"))
    logits = torch.empty((1, 200058), dtype=torch.float32)
    tok = torch.empty((1,), dtype=torch.int32)
    t0 = time.time()
    head_kernel[1](blocks.contiguous(), hidden.reshape(1, H).contiguous(),
                   g.dense("attn_res_final_q.weight").float().contiguous(),
                   g.dense("output_norm.weight").float().contiguous(), logits, tok)
    print(f"head launch {time.time()-t0:.1f}s argmax={int(tok[0])} official={int(cap['last_logits'].argmax())}", flush=True)
    if cpu is not None:
        print(f"logits cos_cpu={cosine(logits, cpu['logits']):.7f} "
              f"rel={(logits-cpu['logits']).norm()/cpu['logits'].norm():.5f}", flush=True)
    print(f"logits cos_gpu={cosine(logits, cap['last_logits']):.7f} "
          f"rel={(logits-cap['last_logits']).norm()/cap['last_logits'].norm():.5f}", flush=True)
    torch.save({"logits": logits.cpu(), "token_id": int(tok[0])}, a.out)


def app_plan():
    p = []
    for u in range(6): p.append((u, 0, False))
    for u in range(6, 18): p.append((u, 0, False))
    for q in (1, 2):
        for u in range(6, 18): p.append((u, q, True))
    for u in range(18, 24): p.append((u, 0, False))
    return p


if __name__ == "__main__":
    main()
