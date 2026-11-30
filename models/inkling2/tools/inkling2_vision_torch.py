#!/usr/bin/env python3
"""Inkling2 vision tower in torch from the safetensors weights, checked layer by layer
against the official GPU capture in ref/vision_bus/vision_forward.pt."""
import json, math, os, sys
import torch, torch.nn.functional as F
from safetensors import safe_open

MODEL = "/data/junda/hf/Inkling-2-Mini"
ROOT = "/data/junda/work/qsmall/inkling"
H, NH, HD, F_, OUT = 1024, 16, 64, 4096, 2304
PS, MERGE, GRID, EPS = 20, 2, 32, 1e-5


def load_visual(prefix="model.visual."):
    idx = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]
    files = sorted({v for k, v in idx.items() if k.startswith(prefix)})
    w = {}
    for f in files:
        with safe_open(f"{MODEL}/{f}", framework="pt") as h:
            for k in h.keys():
                if k.startswith(prefix):
                    w[k[len(prefix):]] = h.get_tensor(k).float()
    return w


def layernorm(x, w, b):
    return F.layer_norm(x, (H,), w, b, EPS)


def rope_tables(gh, gw):
    """cos/sin [1+gh*gw, HD] for the class token at (0,0) then patches in merge-block order."""
    rows = torch.arange(0, gh, MERGE).repeat_interleave(MERGE).repeat(gw // MERGE)
    # block order: (block_row, block_col, in_row, in_col)
    pos = []
    for by in range(gh // MERGE):
        for bx in range(gw // MERGE):
            for ir in range(MERGE):
                for ic in range(MERGE):
                    pos.append((by * MERGE + ir + 1, bx * MERGE + ic + 1))
    pos = torch.tensor(pos, dtype=torch.float32)
    pos = torch.cat([torch.zeros(1, 2), pos], 0)  # class at (0,0) -> zero angle
    inv = 1.0 / (10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float32) / 32.0))
    f = pos[:, :, None] * inv  # [n,2,8]
    fh, fw = f[:, 0], f[:, 1]
    f = torch.cat([fw, fh], -1).repeat_interleave(2, -1)  # [n,64]
    return f.cos(), f.sin()


def rotate_pairwise(x):
    x = x.view(*x.shape[:-1], -1, 2)
    x1, x2 = x.unbind(-1)
    return torch.stack((-x2, x1), -1).flatten(-2)


def pos_table(gh, gw, table):
    """bilinear (align_corners=False) of the 32x32 learned table at each patch's (row,col)."""
    side = GRID
    rows, cols = [], []
    for by in range(gh // MERGE):
        for bx in range(gw // MERGE):
            for ir in range(MERGE):
                for ic in range(MERGE):
                    rows.append(by * MERGE + ir)
                    cols.append(bx * MERGE + ic)
    rows = torch.tensor(rows, dtype=torch.float32)
    cols = torch.tensor(cols, dtype=torch.float32)

    def taps(p, n):
        s = (p + 0.5) * (side / n) - 0.5
        s = s.clamp(min=0)
        i0 = s.floor().long()
        i1 = (i0 + 1).clamp(max=side - 1)
        i0 = i0.clamp(max=side - 1)
        return i0, i1, (s - i0.float()).unsqueeze(-1)

    r0, r1, fr = taps(rows, gh)
    c0, c1, fc = taps(cols, gw)
    tab = table.view(side, side, H)
    a = tab[r0, c0]; b = tab[r0, c1]; c = tab[r1, c0]; d = tab[r1, c1]
    return (1 - fr) * ((1 - fc) * a + fc * b) + fr * ((1 - fc) * c + fc * d)


def forward(px, gh, gw, w, want_layers=False, nlayers=23, cap=None):
    # px [gh*gw/4, 40,40,3] float -> patches in the same order as pos_table
    ntok = gh * gw // (MERGE * MERGE)
    p = px.reshape(ntok, MERGE, PS, MERGE, PS, 3).transpose(2, 3).reshape(gh * gw, 3 * PS * PS)
    x = p @ w["backbone.embeddings.patch_embedding.weight"].T
    x = x + pos_table(gh, gw, w["backbone.embeddings.position_embedding"])
    cls = (w["backbone.embeddings.class_embedding"] + w["backbone.embeddings.cls_position_embedding"])
    x = torch.cat([cls[None], x], 0)
    emb = x
    x = layernorm(x, w["backbone.ln_pre.weight"], w["backbone.ln_pre.bias"])
    if cap is not None:
        cap["emb"] = emb
        cap["lnpre"] = x
    cos, sin = rope_tables(gh, gw)
    cos, sin = cos[:, None, :], sin[:, None, :]
    layers = []
    for l in range(nlayers):
        t = f"backbone.layers.{l}."
        r = x
        h = layernorm(x, w[t + "ln_1.weight"], w[t + "ln_1.bias"])
        q = (h @ w[t + "self_attn.q_proj.weight"].T + w[t + "self_attn.q_proj.bias"]).view(-1, NH, HD)
        k = (h @ w[t + "self_attn.k_proj.weight"].T + w[t + "self_attn.k_proj.bias"]).view(-1, NH, HD)
        v = (h @ w[t + "self_attn.v_proj.weight"].T + w[t + "self_attn.v_proj.bias"]).view(-1, NH, HD)
        q = (q * cos + rotate_pairwise(q) * sin)
        k = (k * cos + rotate_pairwise(k) * sin)
        att = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None],
                                             v.transpose(0, 1)[None], is_causal=False)[0].transpose(0, 1)
        if cap is not None:
            cap.setdefault("attn", []).append(att.reshape(-1, H))
        att = (att.reshape(-1, H) @ w[t + "self_attn.out_proj.weight"].T + w[t + "self_attn.out_proj.bias"])
        x = r + w[t + "ls_1.gamma"] * att
        r = x
        h = layernorm(x, w[t + "ln_2.weight"], w[t + "ln_2.bias"])
        h = F.gelu(h @ w[t + "mlp.c_fc.weight"].T + w[t + "mlp.c_fc.bias"], approximate="none")
        h = h @ w[t + "mlp.c_proj.weight"].T + w[t + "mlp.c_proj.bias"]
        x = r + w[t + "ls_2.gamma"] * h
        layers.append(x)
    pooled = F.gelu(x[1:].reshape(-1, 4 * H) @ w["proj_in.weight"].T)
    pooled = pooled @ w["proj_out.weight"].T
    return emb, torch.stack(layers), x, pooled


def cos(a, b):
    a = a.float().reshape(-1); b = b.float().reshape(-1)
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def main():
    ref = torch.load(ROOT + "/ref/vision_bus/vision_forward.pt", map_location="cpu")
    inp = torch.load(ROOT + "/ref/vision_bus/processor_inputs.pt", map_location="cpu")
    gh, gw = int(inp["image_grid_thw"][0, 1]) * MERGE, int(inp["image_grid_thw"][0, 2]) * MERGE
    print("grid", gh, gw, "pixels", tuple(inp["pixel_values"].shape))
    w = load_visual()
    with torch.no_grad():
        emb, layers, last, pooled = forward(inp["pixel_values"].float(), gh, gw, w, True)
    print("emb cos", cos(emb, ref["embeddings"]))
    for i in range(23):
        print("layer", i, cos(layers[i], ref["layers"][i]))
    print("last cos", cos(last, ref["last_hidden_state"]))
    print("pooled cos", cos(pooled, ref["pooler_output"]),
          "maxabs", float((pooled - ref["pooler_output"].float()).abs().max()))
    torch.save({"pooled": pooled, "last": last}, ROOT + "/ref/vision_bus/torch_ref.pt")


if __name__ == "__main__":
    main()
