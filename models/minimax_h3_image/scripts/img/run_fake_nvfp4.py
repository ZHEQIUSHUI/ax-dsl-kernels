"""Fake-NVFP4 MiniMax-H3-Image DiT experiment on two RTX 4090s.

The checkpoint's 50 AdaLN projections total about 26 GiB and are not part of
the deployed path: this run consumes the offline six-step AdaLN table instead.
It keeps only the NVFP4 payload for the four large projections of each block,
splits 25 blocks per GPU, and dequantizes a projection immediately before its
BF16 matmul.  The text encoder is outside the experiment; both teacher-forced
and end-to-end runs start from the golden prompt embeddings and initial rows.

Checks:
1. Teacher-forced: every bf16-golden DiT input goes through the fake-NVFP4 DiT
   and is compared with the corresponding golden output.
2. End-to-end: the same six-step Euler schedule starts from the golden initial
   noise and is compared against bf16 final latents and image.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from diffusers import AutoencoderKLMiniMaxH3Image
from diffusers.models.transformers.transformer_minimax_h3_image import MiniMaxH3ImageRotaryPosEmbed

from payload_io import ROOT, load_adaln, load_block, load_shared


MODEL = "/data/junda/hf/MiniMax-H3-Image-diffusers"
SIGMAS = [1.0, 0.9675, 0.8875, 0.75, 0.5328, 0.2320, 0.0]
HIDDEN = 5376
QKV_DIM = 7168
FFN_DIM = 14336
HEADS = 56
HEAD_DIM = 128
EPS = 1e-5
SPLIT_BLOCK = 25
FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def dequant_gpu(payload: torch.Tensor, scale: torch.Tensor, scale2: torch.Tensor) -> torch.Tensor:
    """Unpack one NVFP4 tensor (low nibble first, group=16) on its GPU."""
    assert payload.device.type == "cuda"
    raw = payload.view(torch.uint8)
    out_channels, packed_cols = raw.shape
    nibbles = torch.empty((out_channels, packed_cols * 2), dtype=torch.uint8, device=raw.device)
    nibbles[:, 0::2] = raw & 0x0F
    nibbles[:, 1::2] = raw >> 4
    values = FP4_LUT.to(device=raw.device)[nibbles.long()]
    groups = packed_cols * 2 // 16
    values = values.reshape(out_channels, groups, 16)
    group_scale = scale.view(torch.float8_e4m3fn).float()
    return (values * group_scale[:, :, None] * scale2.float()).reshape(
        out_channels, packed_cols * 2
    ).to(torch.bfloat16)


class NVFP4Linear(torch.nn.Module):
    def __init__(self, entry: dict, swap_rows: bool = False):
        super().__init__()
        self.register_buffer("payload", entry["payload"].contiguous())
        self.register_buffer("scale", entry["scale"].contiguous())
        self.register_buffer("scale2", entry["scale2"].float().reshape(1))
        self.swap_rows = swap_rows

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        weight = dequant_gpu(self.payload, self.scale, self.scale2)
        if self.swap_rows:
            half = weight.shape[0] // 2
            weight = torch.cat([weight[half:], weight[:half]], dim=0)
        return F.linear(value, weight)


class BF16Linear(torch.nn.Module):
    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.register_buffer("weight", weight.detach().float().cpu().to(torch.bfloat16).contiguous())

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return F.linear(value, self.weight)


class RMSNormWeight(torch.nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float = EPS):
        super().__init__()
        self.register_buffer("weight", weight.detach().float().cpu().to(torch.bfloat16).contiguous())
        self.eps = eps

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(value, (value.shape[-1],), self.weight, self.eps)


def apply_rotary(value: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rotary_dim = cos.shape[-1]
    rotary = value[..., :rotary_dim]
    passthrough = value[..., rotary_dim:]
    cos = cos.to(value.dtype)[None, :, None, :]
    sin = sin.to(value.dtype)[None, :, None, :]
    first, second = rotary.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    rotary = rotary * cos + rotated * sin
    return torch.cat((rotary, passthrough), dim=-1).contiguous()


class RefinerBlock(torch.nn.Module):
    def __init__(self, shared: dict, index: int, device):
        super().__init__()
        p = f"refiner.{index}"
        self.device = torch.device(device)
        self.norm1 = RMSNormWeight(shared[f"{p}.norm1"])
        self.norm2 = RMSNormWeight(shared[f"{p}.norm2"])
        self.qkv = BF16Linear(shared[f"{p}.qkv"])
        self.q_norm = RMSNormWeight(shared[f"{p}.q_norm"])
        self.k_norm = RMSNormWeight(shared[f"{p}.k_norm"])
        self.out = BF16Linear(shared[f"{p}.out"])
        self.fc1 = BF16Linear(shared[f"{p}.fc1"])
        self.fc2 = BF16Linear(shared[f"{p}.fc2"])
        self.to(self.device)

    def attend(self, value):
        qkv = self.qkv(value).reshape(value.shape[0], value.shape[1], 3, HEADS, HEAD_DIM)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        return self.out(out.transpose(1, 2).reshape(value.shape[0], value.shape[1], QKV_DIM))

    def forward(self, value):
        value = value + self.attend(self.norm1(value))
        gate_up = self.fc1(self.norm2(value))
        gate, up = gate_up.chunk(2, dim=-1)
        return value + self.fc2(F.silu(gate) * up)


class TokenRefiner(torch.nn.Module):
    def __init__(self, shared: dict, device):
        super().__init__()
        self.device = torch.device(device)
        self.blocks = torch.nn.ModuleList([RefinerBlock(shared, i, device) for i in range(2)])
        self.final_norm = RMSNormWeight(shared["refiner.final_norm"]).to(device)

    def forward(self, value):
        for block in self.blocks:
            value = block(value)
        return self.final_norm(value)


class DiTBlock(torch.nn.Module):
    def __init__(self, packed: dict, step_params: list[list[torch.Tensor]], device):
        super().__init__()
        self.device = torch.device(device)
        self.norm1 = RMSNormWeight(packed["norm1"])
        self.norm2 = RMSNormWeight(packed["norm2"])
        self.qkv = torch.nn.ModuleList(
            [
                NVFP4Linear({"payload": packed["qkv.payload"][i * QKV_DIM : (i + 1) * QKV_DIM],
                             "scale": packed["qkv.scale"][i * QKV_DIM : (i + 1) * QKV_DIM],
                             "scale2": packed["qkv.scale2"]})
                for i in range(3)
            ]
        )
        self.q_norm = RMSNormWeight(packed["q_norm"])
        self.k_norm = RMSNormWeight(packed["k_norm"])
        self.out = NVFP4Linear(
            {"payload": packed["out.payload"], "scale": packed["out.scale"], "scale2": packed["out.scale2"]}
        )
        self.fc1 = NVFP4Linear(
            {"payload": packed["fc1.payload"], "scale": packed["fc1.scale"], "scale2": packed["fc1.scale2"]}
        )
        self.fc2 = NVFP4Linear(
            {"payload": packed["fc2.payload"], "scale": packed["fc2.scale"], "scale2": packed["fc2.scale2"]}
        )
        self.step_params = [[part.to(device=device, dtype=torch.bfloat16) for part in row] for row in step_params]
        self.to(self.device)

    def attend(self, value, cos, sin):
        q, k, v = (linear(value).reshape(value.shape[0], value.shape[1], HEADS, HEAD_DIM)
                   for linear in self.qkv)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), dropout_p=0.0, is_causal=False
        )
        return self.out(out.transpose(1, 2).reshape(value.shape[0], value.shape[1], QKV_DIM))

    def forward(self, value, step: int, adaln_indices, cos, sin):
        if value.device != self.device:
            value = value.to(self.device)
        cos = cos.to(self.device)
        sin = sin.to(self.device)
        indices = adaln_indices.to(self.device)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.step_params[step]

        residual = value
        normed = self.norm1(value)
        normed = normed * (1.0 + scale_msa.index_select(0, indices)) + shift_msa.index_select(0, indices)
        value = residual + gate_msa.index_select(0, indices) * self.attend(normed, cos, sin)

        residual = value
        normed = self.norm2(value)
        normed = normed * (1.0 + scale_mlp.index_select(0, indices)) + shift_mlp.index_select(0, indices)
        gate_up = self.fc1(normed)
        gate, up = gate_up.chunk(2, dim=-1)
        value = residual + gate_mlp.index_select(0, indices) * self.fc2(F.silu(gate) * up)
        return value


class FakeNVFP4DiT(torch.nn.Module):
    def __init__(self, shared: dict, adaln: list, devices: tuple[str, str]):
        super().__init__()
        self.devices = tuple(torch.device(item) for item in devices)
        self.embed_device = self.devices[0]
        self.proj_in = BF16Linear(shared["proj_in.weight"]).to(self.embed_device)
        self.proj_in_bias = shared["proj_in.bias"].to(self.embed_device, torch.bfloat16)
        self.context = BF16Linear(shared["context.weight"]).to(self.embed_device)
        self.context_bias = shared["context.bias"].to(self.embed_device, torch.bfloat16)
        self.refiner = TokenRefiner(shared, self.embed_device)
        self.rope = MiniMaxH3ImageRotaryPosEmbed(rope_freq_dim=16, rope_theta=10000.0).to(self.embed_device)
        self.blocks = torch.nn.ModuleList()
        for index in range(50):
            device = self.devices[0] if index < SPLIT_BLOCK else self.devices[1]
            step_params = [adaln[step]["blocks"][index] for step in range(6)]
            self.blocks.append(DiTBlock(load_block(index), step_params, device))
        self.final_device = self.devices[1]
        self.final_norm = RMSNormWeight(shared["final.norm"]).to(self.final_device)
        self.final_adaln = [
            (step["final"][0].to(self.final_device, torch.bfloat16),
             step["final"][1].to(self.final_device, torch.bfloat16))
            for step in adaln
        ]
        self.pdd = [
            (BF16Linear(shared[f"pdd.{index}.weight"]).to(self.final_device),
             shared[f"pdd.{index}.bias"].to(self.final_device, torch.bfloat16))
            for index in range(6)
        ]
        self.capture = None

    def set_capture(self, enabled: bool):
        self.capture = {} if enabled else None

    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        timestep,
        timestep_indices,
        token_tags,
        position_ids,
        image_indices,
        text_indices,
        pdd_step_index,
        return_dict=False,
    ):
        del timestep  # the six precomputed AdaLN tables already contain it
        if hidden_states.device != self.embed_device:
            hidden_states = hidden_states.to(self.embed_device)
        if encoder_hidden_states.device != self.embed_device:
            encoder_hidden_states = encoder_hidden_states.to(self.embed_device)
        hidden_states = hidden_states.to(torch.bfloat16)
        encoder_hidden_states = encoder_hidden_states.to(torch.bfloat16)
        if position_ids.device != self.embed_device:
            position_ids = position_ids.to(self.embed_device)
        image_embeds = F.linear(hidden_states, self.proj_in.weight, self.proj_in_bias)
        text_embeds = F.linear(encoder_hidden_states, self.context.weight, self.context_bias)
        text_embeds = self.refiner(text_embeds)
        sequence_length = position_ids.shape[0]
        packed = text_embeds.new_zeros((text_embeds.shape[0], sequence_length, HIDDEN))
        packed = packed.index_copy(1, text_indices.to(self.embed_device), text_embeds)
        packed = packed.index_copy(1, image_indices.to(self.embed_device), image_embeds)
        cos, sin = self.rope(position_ids)
        adaln_indices = (timestep_indices.to(self.embed_device) * 3 + token_tags.to(self.embed_device)).long()
        for block in self.blocks:
            packed = block(packed, pdd_step_index, adaln_indices, cos, sin)

        if packed.device != self.final_device:
            packed = packed.to(self.final_device)
        if self.capture is not None and "x" not in self.capture:
            self.capture["x"] = packed.detach().cpu()
            self.capture["timestep_indices"] = timestep_indices.detach().cpu()
        indices = timestep_indices.to(self.final_device).long()
        shift, scale = self.final_adaln[pdd_step_index]
        packed = self.final_norm(packed)
        packed = packed * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)
        weight, bias = self.pdd[pdd_step_index]
        output = F.linear(packed, weight.weight, bias)
        return (output.index_select(1, image_indices.to(self.final_device)),)


def teacher_forced(model, golden, capture: bool = False) -> list[dict]:
    rows = []
    model.set_capture(capture)
    with torch.no_grad():
        for index, step in enumerate(golden["steps"]):
            kwargs = step["kwargs"]
            output = model(
                hidden_states=kwargs["hidden_states"],
                encoder_hidden_states=kwargs["encoder_hidden_states"],
                timestep=kwargs["timestep"],
                timestep_indices=kwargs["timestep_indices"],
                token_tags=kwargs["token_tags"],
                position_ids=kwargs["position_ids"],
                image_indices=kwargs["image_indices"],
                text_indices=kwargs["text_indices"],
                pdd_step_index=kwargs["pdd_step_index"],
            )[0]
            expected = step["out"][0].float()
            actual = output.float().cpu()
            row = {
                "step": index,
                "cos": F.cosine_similarity(actual.flatten(), expected.flatten(), dim=0).item(),
                "rel_l2": ((actual - expected).norm() / expected.norm()).item(),
                "shape": list(actual.shape),
            }
            rows.append(row)
            print(f"[teacher] step {index}: {row}", flush=True)
    return rows


def dump_kernel_refs(golden, capture, size: int) -> None:
    if not capture or "x" not in capture:
        return
    shared = load_shared()
    step0 = golden["steps"][0]["kwargs"]
    image_input = step0["hidden_states"][0].to(torch.bfloat16).contiguous()
    text_input = golden["prompt_embeds"][0].to(torch.bfloat16).contiguous()

    def weight(name):
        return shared[name].to(torch.bfloat16).contiguous()

    with torch.no_grad():
        image_embeds = F.linear(image_input, weight("proj_in.weight"), weight("proj_in.bias"))
        text_embeds = F.linear(text_input, weight("context.weight"), weight("context.bias"))
    refiner_path = ROOT / "ref" / f"{size}_refiner.pt"
    if not refiner_path.exists():
        refiner_path = ROOT / "ref" / "1024_refiner.pt"
    refined = torch.load(refiner_path, map_location="cpu", weights_only=True)["output"]
    packed = torch.cat([text_embeds.cpu(), image_embeds.cpu()], dim=0)
    packed[: text_embeds.shape[0]] = refined.to(torch.bfloat16)
    torch.save(
        {
            "image_input": image_input.cpu(),
            "text_input": text_input.cpu(),
            "image_embeds": image_embeds.cpu(),
            "text_embeds": text_embeds.cpu(),
            "packed_pre_refiner": packed,
        },
        ROOT / "ref" / f"{size}_embedding.pt",
    )

    x = capture["x"][0].to(torch.bfloat16)
    indices = capture["timestep_indices"].long()
    shift, scale = load_adaln()[0]["final"]
    normalized = F.rms_norm(x.float(), (HIDDEN,), weight("final.norm").float(), EPS).to(torch.bfloat16)
    modulated = (normalized * (1.0 + scale.float()[indices]) + shift.float()[indices]).to(torch.bfloat16)
    video = F.linear(modulated, weight("pdd.0.weight"), weight("pdd.0.bias"))
    image_indices = step0["image_indices"].long()
    rows = video.index_select(0, image_indices).float().cpu()
    torch.save(
        {
            "x": capture["x"],
            "temb": load_adaln()[0]["temb_fp32"],
            "timestep_indices": capture["timestep_indices"],
            "adaln_input": load_adaln()[0]["adaln_input"],
            "image_indices": image_indices,
            "video_rows": rows,
        },
        ROOT / "ref" / f"{size}_final.pt",
    )
    print(f"[refs] wrote {size} embedding/final references", flush=True)


def psnr(path_a: Path, path_b: Path) -> float:
    a = torch.from_numpy(np.asarray(Image.open(path_a).convert("RGB"), dtype=np.float32) / 255.0)
    b = torch.from_numpy(np.asarray(Image.open(path_b).convert("RGB"), dtype=np.float32) / 255.0)
    mse = torch.mean((a - b) ** 2).item()
    return float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse)


def unpack_rows(rows: torch.Tensor, height: int, width: int) -> torch.Tensor:
    rows = rows.reshape(1, height // 2, width // 2, 24, 2, 2)
    return rows.permute(0, 3, 1, 4, 2, 5).reshape(1, 24, height, width).contiguous()


def run_size(model, vae, size: int, golden_path: Path, out_dir: Path) -> dict:
    golden = torch.load(golden_path, map_location="cpu", weights_only=False)
    t0 = time.time()
    teacher = teacher_forced(model, golden, capture=True)
    dump_kernel_refs(golden, model.capture, size)
    print(f"[teacher] {size}: {time.time() - t0:.0f}s", flush=True)
    model.set_capture(False)

    step0 = golden["steps"][0]["kwargs"]
    sample = step0["hidden_states"][0].float()
    e2e = []
    t1 = time.time()
    with torch.no_grad():
        for index, golden_step in enumerate(golden["steps"]):
            kwargs = golden_step["kwargs"]
            velocity = model(
                hidden_states=sample.unsqueeze(0),
                encoder_hidden_states=kwargs["encoder_hidden_states"],
                timestep=kwargs["timestep"],
                timestep_indices=kwargs["timestep_indices"],
                token_tags=kwargs["token_tags"],
                position_ids=kwargs["position_ids"],
                image_indices=kwargs["image_indices"],
                text_indices=kwargs["text_indices"],
                pdd_step_index=index,
            )[0]
            expected = golden_step["out"][0].float()
            row = {
                "step": index,
                "cos": F.cosine_similarity(
                    velocity.float().flatten(), expected.to(velocity.device).flatten(), dim=0
                ).item(),
                "rel_l2": ((velocity.float().cpu() - expected).norm() / expected.norm()).item(),
            }
            e2e.append(row)
            print(f"[e2e] step {index}: {row}", flush=True)
            sample = sample.to(velocity.device) + (SIGMAS[index] - SIGMAS[index + 1]) * velocity[0].float()
            sample = sample.cpu()
    gen_seconds = time.time() - t1

    token_side = int(math.isqrt(sample.shape[0]))
    latents = unpack_rows(sample.float(), token_side * 2, token_side * 2)
    expected_latents = golden["latents"].float().cpu()
    lat_cos = F.cosine_similarity(latents.flatten(), expected_latents.flatten(), dim=0).item()
    lat_rel = ((latents - expected_latents).norm() / expected_latents.norm()).item()

    vae_device = next(vae.parameters()).device
    with torch.no_grad():
        mean = torch.tensor(vae.config.latents_mean, device=vae_device).view(1, -1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device=vae_device).view(1, -1, 1, 1)
        decoded = vae.decode(latents.to(vae_device) * std + mean, return_dict=False)[0]
        pixel_mean = torch.tensor((0.485, 0.456, 0.406), device=vae_device).view(1, -1, 1, 1)
        pixel_std = torch.tensor((0.229, 0.224, 0.225), device=vae_device).view(1, -1, 1, 1)
        image = (decoded.float() * pixel_std + pixel_mean).clamp(0, 1)
        image = (image * 255).clamp(0, 255).to(torch.uint8).float() / 255
        image = image[0].permute(1, 2, 0).cpu().numpy()
    image_path = out_dir / f"{size}.png"
    Image.fromarray((image * 255).round().astype(np.uint8)).save(image_path)
    result = {
        "size": size,
        "teacher_forced_steps": teacher,
        "end_to_end_steps": e2e,
        "final_latent_cos": lat_cos,
        "final_latent_rel_l2": lat_rel,
        "image_psnr_db": psnr(image_path, golden_path.parent / "image.png"),
        "image": str(image_path),
        "generation_seconds": gen_seconds,
    }
    torch.save({"latents": latents.cpu()}, out_dir / f"{size}_latents.pt")
    print(f"[size {size}] {json.dumps(result, indent=1)}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", default="cuda:0,cuda:1")
    parser.add_argument("--vae-device", default="cuda:0")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1024, 2048])
    parser.add_argument("--skip-vae-image", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    out_dir = ROOT / "gpu_nvfp4"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    shared = load_shared()
    adaln = load_adaln()
    model = FakeNVFP4DiT(shared, adaln, tuple(args.devices.split(","))).eval()
    print(f"[load] fake-NVFP4 DiT {time.time() - t0:.0f}s", flush=True)

    refiner_ref = torch.load(ROOT / "ref" / "1024_refiner.pt", map_location="cpu", weights_only=True)
    with torch.no_grad():
        got_refiner = model.refiner(
            refiner_ref["input"][None].to(model.embed_device, torch.bfloat16)
        ).float().cpu()[0]
    refiner_cos = F.cosine_similarity(
        got_refiner.flatten(), refiner_ref["output"].float().flatten(), dim=0
    ).item()
    refiner_rel = ((got_refiner - refiner_ref["output"].float()).norm() / refiner_ref["output"].float().norm()).item()
    print(f"[check] refiner cos={refiner_cos} rel={refiner_rel}", flush=True)
    if refiner_cos < 0.999:
        raise RuntimeError(f"custom token refiner mismatch: cos={refiner_cos}")

    quant = json.loads((ROOT / "payload" / "meta.json").read_text())["weight_snr_db"]
    snr_table = json.loads((ROOT / "payload" / "snr.json").read_text())
    quant_summary = {
        "layers": snr_table,
        "layer_count": len(snr_table),
        "snr_db": quant,
        "refiner_check": {"cos": refiner_cos, "rel_l2": refiner_rel},
    }
    (out_dir / "quantization.json").write_text(json.dumps(quant_summary, indent=1))

    vae = AutoencoderKLMiniMaxH3Image.from_pretrained(
        str(Path(MODEL) / "vae_diffusers"), torch_dtype=torch.bfloat16
    ).eval().to(args.vae_device)
    print(f"[load] vae {time.time() - t0:.0f}s", flush=True)

    results = {}
    for size in args.sizes:
        results[str(size)] = run_size(
            model, vae, size,
            Path("/data/junda/h3img/out") / f"t2i_{size}" / "golden.pt",
            out_dir,
        )
    (out_dir / "metrics.json").write_text(
        json.dumps({"quantization": quant, "refiner_check": quant_summary["refiner_check"], "sizes": results}, indent=1)
    )
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
