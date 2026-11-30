#!/usr/bin/env python3
"""Check GGUF expert layout and MoE math against the captured official L0 output."""
import os
import sys

import numpy as np
import torch

ROOT = "/data/junda/work/qsmall/inkling"
sys.path.insert(0, os.path.join(ROOT, "llama", "gguf-py"))
sys.path.insert(0, os.path.join(ROOT, "llama", "tools", "axera"))
from inkling2_nvfp4_pack import E2M1, E4M3, unpack_rows  # noqa: E402
from inkling2_gguf_torch import GGUFWeights  # noqa: E402


def dequant(g, name):
    t = g.by_name[name]
    shape = [int(x) for x in t.shape]
    raw = np.asarray(t.data).view(np.uint8).reshape(-1)
    if t.tensor_type.name == "F32":
        return torch.from_numpy(raw.view("<f4").copy()).reshape(shape)
    if t.tensor_type.name == "BF16":
        u = raw.view("<u2").astype(np.uint32)
        return torch.from_numpy((u << 16).view(np.float32).copy()).reshape(shape)
    assert t.tensor_type.name == "NVFP4", (name, t.tensor_type)
    k, rows, experts = shape
    rowbytes = k // 64 * 36
    codes, scales = unpack_rows(raw.reshape(experts * rows, rowbytes), experts * rows, k)
    vals = E2M1[codes] * np.repeat(E4M3[scales], 16, axis=1)
    vals = vals.reshape(experts, rows, k)
    side = name.replace(".weight", ".scale").replace("ffn_gate_up_exps.scale", "ffn_up_exps.scale")
    global_scale = g.get(side).float().numpy()
    vals *= global_scale[:, None, None]
    return torch.from_numpy(vals.copy())


def cos(a, b):
    return torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def main():
    g = GGUFWeights()
    payload = torch.load(os.path.join(ROOT, "ref/gpu_all/layer0_stages.pt"), map_location="cpu")
    cap = payload["cap"]
    x = cap["post_attention_layernorm"]["out"].float().reshape(1, 2304)
    router_w = g.get("blk.0.ffn_gate_inp.weight").float()
    router_b = dequant(g, "blk.0.exp_probs_b.weight").float().reshape(128)
    logits = x @ router_w.T
    print("router shapes", router_w.shape, "logits cos",
          cos(logits, cap["router"]["out"][0].float()))
    scores = torch.sigmoid(logits)
    vals, ids = torch.topk(scores + router_b, 8, dim=-1, sorted=False)
    weights = scores.gather(1, ids)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * 8.0
    official_logits, official_weights, official_ids = (z.float() for z in cap["router"]["out"])

    up = dequant(g, "blk.0.ffn_gate_up_exps.weight")
    down = dequant(g, "blk.0.ffn_down_exps.weight")
    selected = payload["selected_experts"].reshape(-1)
    print("selected official", selected.tolist(), "hook ids", official_ids.tolist())
    for j, e in enumerate(selected.tolist()):
        gu = up[e].float()
        dn = down[e].float()
        print(f"  expert {e} up cos={cos(gu, payload['w13'][j].float()):.7f} "
              f"down cos={cos(dn, payload['w2'][j].float()):.7f}")
    want = cap["moe"]["out"].float().reshape(1, 2304)
    print("ids", ids.tolist(), "weights", weights.tolist())
    out2 = torch.zeros(1, 2304, dtype=torch.float32)
    model_weights = weights
    for j, e in enumerate(selected.tolist()):
        gu = x @ up[e].T
        gate, upv = gu[:, :1152], gu[:, 1152:]
        gate = torch.tanh(gate / 4.0) * 4.0 * torch.sigmoid(gate) * (torch.tanh(upv / 25.0) * 25.0)
        out2 += (gate @ down[e].T) * official_weights[0, j]
    print(f"moe with official weights cos={cos(out2, want):.7f} rel={(out2-want).norm()/want.norm():.5e}")
    print("router top8", torch.topk(scores + router_b, 8, dim=-1).indices.tolist())
    print("official hook weights", cap["router"]["out"][0].tolist())


if __name__ == "__main__":
    main()
