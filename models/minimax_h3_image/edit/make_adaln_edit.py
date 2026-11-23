"""Build the M=2 AdaLN budget table for reference editing.

Rows per step: [t_i image, t_i text, t_i audio, 0.999 image, 0.999 text,
0.999 audio].  The 0.999 slot is identical in every step; the t_i slots are
reused from the existing T2I payload after re-validation against the official
projection weights.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from diffusers.models.embeddings import TimestepEmbedding, Timesteps

ROOT = Path("/data/junda/work/qsmall/h3edit")
H3IMG = Path("/data/junda/work/qsmall/h3img")
CKPT = "/data/junda/hf/MiniMax-H3-Image-diffusers/transformer_diffusers"
REF_T = 0.999
HIDDEN = 5376
TIME_DIM = 2688


def main() -> None:
    out = ROOT / "release_add" / "dit"
    out.mkdir(parents=True, exist_ok=True)
    existing = torch.load(H3IMG / "payload" / "adaln.pt", map_location="cpu", weights_only=False)

    index = json.loads((Path(CKPT) / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    handles = {}
    def get(name):
        shard = index[name]
        if shard not in handles:
            handles[shard] = safe_open(Path(CKPT) / shard, framework="pt", device="cpu")
        return handles[shard].get_tensor(name)
    time_keys = [k for k in index if k.startswith("time_embedder.")]
    print("time_embedder keys", time_keys, flush=True)
    time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0)
    time_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=5376, out_dim=TIME_DIM)
    sd = {k[len("time_embedder."):]: get(k) for k in time_keys}
    missing, unexpected = time_embedder.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"timestep embedder mismatch: {missing} {unexpected}")

    with torch.no_grad():
        ref_t = torch.tensor([REF_T], dtype=torch.float32)
        temb_ref = time_embedder(time_proj(ref_t).float()).float()
        act_ref = F.silu(temb_ref).to(torch.bfloat16)

        # Validate the recipe on step 0 before trusting the new slot.
        t0 = existing[0]["timestep"].float()
        temb0 = time_embedder(time_proj(t0).float()).float()
        act0 = F.silu(temb0).to(torch.bfloat16)
        for label, got, want in (("temb0", temb0, existing[0]["temb_fp32"]),
                                 ("adaln_input0", act0, existing[0]["adaln_input"])):
            print(label, "maxabs", (got.float() - want.float()).abs().max().item(), flush=True)

        ref_blocks = []
        for block in range(50):
            prefix = f"transformer_blocks.{block}.adaln_proj.linear"
            weight = get(prefix + ".weight").float()
            bias = get(prefix + ".bias").float()
            out0 = F.linear(act0.float(), weight, bias).to(torch.bfloat16)
            want = torch.stack(list(existing[0]["blocks"][block]), dim=0)
            err = (out0.reshape(3, 6, HIDDEN).permute(1, 0, 2) - want).abs().max().item()
            if block in (0, 24, 49):
                print(f"validate block {block} maxabs {err}", flush=True)
            ref = F.linear(act_ref.float(), weight, bias).to(torch.bfloat16)
            ref_blocks.append(ref.reshape(3, 6, HIDDEN).permute(1, 0, 2).contiguous())

        norm_w = get("norm_out.linear.weight").float()
        norm_b = get("norm_out.linear.bias").float()
        ref_final = F.linear(act_ref.float(), norm_w, norm_b).to(torch.bfloat16)
        ref_shift, ref_scale = ref_final.reshape(1, 2, HIDDEN).unbind(1)

    blocks = torch.empty((6, 50, 6, 6, HIDDEN), dtype=torch.bfloat16)
    final_shift = torch.empty((6, 2, HIDDEN), dtype=torch.bfloat16)
    final_scale = torch.empty((6, 2, HIDDEN), dtype=torch.bfloat16)
    timestep = torch.empty((6, 2), dtype=torch.float32)
    temb = torch.empty((6, 2, TIME_DIM), dtype=torch.float32)
    adaln_input = torch.empty((6, 2, TIME_DIM), dtype=torch.bfloat16)
    for step in range(6):
        t = existing[step]["timestep"].float().reshape(1)
        timestep[step, 0] = t
        timestep[step, 1] = REF_T
        temb[step, 0] = existing[step]["temb_fp32"].reshape(-1)
        temb[step, 1] = temb_ref.reshape(-1)
        adaln_input[step, 0] = existing[step]["adaln_input"].reshape(-1)
        adaln_input[step, 1] = act_ref.reshape(-1)
        for block in range(50):
            blocks[step, block, :, :3, :] = torch.stack(list(existing[step]["blocks"][block]), dim=0)
            blocks[step, block, :, 3:, :] = ref_blocks[block]
        final_shift[step, 0] = existing[step]["final"][0].reshape(-1)
        final_scale[step, 0] = existing[step]["final"][1].reshape(-1)
        final_shift[step, 1] = ref_shift.reshape(-1)
        final_scale[step, 1] = ref_scale.reshape(-1)

    path = out / "adaln_edit.safetensors"
    save_file(
        {
            "blocks": blocks.contiguous(),
            "final_shift": final_shift.contiguous(),
            "final_scale": final_scale.contiguous(),
            "timestep": timestep.contiguous(),
            "temb_fp32": temb.contiguous(),
            "adaln_input": adaln_input.contiguous(),
        },
        str(path),
        metadata={"format": "M=2 rows [t_i image,text,audio | 0.999 image,text,audio]"},
    )
    meta = {
        "path": str(path),
        "bytes": path.stat().st_size,
        "shapes": {"blocks": list(blocks.shape), "final_shift": list(final_shift.shape),
                   "final_scale": list(final_scale.shape), "timestep": list(timestep.shape),
                   "temb_fp32": list(temb.shape), "adaln_input": list(adaln_input.shape)},
        "timesteps": timestep.tolist(),
        "reference_t": REF_T,
    }
    (out / "adaln_edit.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1), flush=True)


if __name__ == "__main__":
    main()
