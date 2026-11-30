#!/usr/bin/env python3
"""Write the Inkling-2-Mini vision tower as an mtmd mmproj GGUF (projector type inkling2).

Tensor names follow the fork's clip conventions: v.patch_embd.weight [1200,1024],
v.position_embd.weight [1024,32*32], v.class_embd (class + class position), v.pre_ln.*,
v.blk.N.{ln1,ln2,attn_q,attn_k,attn_v,attn_out,ffn_up,ffn_down,ls1,ls2}, mm.0/mm.2.
All matrices keep the HF row-major [out, in] layout, i.e. ggml ne0 = in.
"""
import json
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = "/data/junda/work/qsmall/inkling"
sys.path.insert(0, ROOT + "/llama/gguf-py")
from gguf import GGUFWriter, GGMLQuantizationType  # noqa: E402

MODEL = os.environ.get("MODEL", "/data/junda/hf/Inkling-2-Mini")
OUT = sys.argv[1] if len(sys.argv) > 1 else ROOT + "/gguf/mmproj-inkling2-mini-bf16.gguf"


def load():
    idx = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]
    files = sorted({v for k, v in idx.items() if k.startswith("model.visual.")})
    w = {}
    for f in files:
        with safe_open(f"{MODEL}/{f}", framework="pt") as h:
            for k in h.keys():
                if k.startswith("model.visual."):
                    w[k[len("model.visual."):]] = h.get_tensor(k)
    return w


def f32(t):
    return t.float().numpy()


def bf16(t):
    """[out, in] bf16 tensor as uint8 bytes [out, 2*in] (raw_shape supplies the logical shape)"""
    return t.to(torch.bfloat16).contiguous().view(torch.uint8).numpy()


def main():
    w = load()
    ow = GGUFWriter(OUT, "clip")
    ow.add_type("mmproj")
    ow.add_name("Inkling-2-Mini vision")
    ow.add_uint32("clip.vision.image_size", 0)
    ow.add_uint32("clip.vision.patch_size", 20)
    ow.add_uint32("clip.vision.spatial_merge_size", 2)
    ow.add_uint32("clip.vision.embedding_length", 1024)
    ow.add_uint32("clip.vision.feed_forward_length", 4096)
    ow.add_uint32("clip.vision.block_count", 23)
    ow.add_uint32("clip.vision.attention.head_count", 16)
    ow.add_uint32("clip.vision.projection_dim", 2304)
    ow.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-5)
    ow.add_array("clip.vision.image_mean", [0.5, 0.5, 0.5])
    ow.add_array("clip.vision.image_std", [0.5, 0.5, 0.5])
    ow.add_bool("clip.has_vision_encoder", True)
    ow.add_bool("clip.use_gelu", True)
    ow.add_string("clip.projector_type", "inkling2")

    def add_bf(name, t):
        # the uint8 view is [out, 2*in]; the writer's byte-shape rule restores [in, out]
        a = bf16(t)
        ow.add_tensor(name, a, raw_dtype=GGMLQuantizationType.BF16)

    def add_bf4(name, t):
        # uint16 (not uint8) so the writer does not apply its byte-shape halving to a 4-D tensor
        a = t.to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
        ow.add_tensor(name, a, raw_dtype=GGMLQuantizationType.BF16)

    def add_f32(name, t):
        ow.add_tensor(name, f32(t))

    # linear patch embedding [oc, 1200] with the in-dim flattened as (ky, kx, c), i.e. c fastest;
    # im2col taps (c, ky, kx) with kx fastest, i.e. ggml ne = [kw, kh, ic, oc]
    pw = w["backbone.embeddings.patch_embedding.weight"].view(1024, 20, 20, 3)
    add_bf4("v.patch_embd.weight", pw.permute(0, 3, 1, 2).contiguous())
    add_f32("v.position_embd.weight", w["backbone.embeddings.position_embedding"])
    add_f32("v.class_embd", w["backbone.embeddings.class_embedding"] + w["backbone.embeddings.cls_position_embedding"])
    add_f32("v.pre_ln.weight", w["backbone.ln_pre.weight"])
    add_f32("v.pre_ln.bias", w["backbone.ln_pre.bias"])
    for i in range(23):
        p = f"backbone.layers.{i}."
        q = f"v.blk.{i}."
        add_f32(q + "ln1.weight", w[p + "ln_1.weight"])
        add_f32(q + "ln1.bias", w[p + "ln_1.bias"])
        add_f32(q + "ln2.weight", w[p + "ln_2.weight"])
        add_f32(q + "ln2.bias", w[p + "ln_2.bias"])
        for nm, hf in (("attn_q", "self_attn.q_proj"), ("attn_k", "self_attn.k_proj"),
                       ("attn_v", "self_attn.v_proj"), ("attn_out", "self_attn.out_proj")):
            add_bf(q + nm + ".weight", w[p + hf + ".weight"])
            add_f32(q + nm + ".bias", w[p + hf + ".bias"])
        add_bf(q + "ffn_up.weight", w[p + "mlp.c_fc.weight"])
        add_f32(q + "ffn_up.bias", w[p + "mlp.c_fc.bias"])
        add_bf(q + "ffn_down.weight", w[p + "mlp.c_proj.weight"])
        add_f32(q + "ffn_down.bias", w[p + "mlp.c_proj.bias"])
        add_f32(q + "ls1.weight", w[p + "ls_1.gamma"])
        add_f32(q + "ls2.weight", w[p + "ls_2.gamma"])
    add_bf("mm.0.weight", w["proj_in.weight"])
    add_bf("mm.2.weight", w["proj_out.weight"])
    ow.write_header_to_file()
    ow.write_kv_data_to_file()
    ow.write_tensors_to_file()
    ow.close()
    print("wrote", OUT, os.path.getsize(OUT))


if __name__ == "__main__":
    main()
