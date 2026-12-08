"""GPU reference for MiniMax-H3-Image's Qwen3-VL-32B text tower (layers 0..49).

The script streams one native bf16 checkpoint layer at a time, reproduces the
Qwen3-VL text forward, and optionally fake-quantizes every linear with the same
NVFP4 E2M1/group16-E4M3/per-tensor-FP32 ABI used by the AX8860 kernels.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nvfp4_fake import quantize_nvfp4_weight

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path("/data/junda/hf/MiniMax-H3-Image/text_encoder")
PROMPT = (
    "A photograph of an orange tabby cat sitting on a wooden windowsill in soft afternoon light. Sunlight falls "
    "across its fur, and a green garden is visible through the window behind it. Shallow depth of field, natural "
    "colors, fine fur detail."
)
HIDDEN = 5120
HEADS = 64
KV_HEADS = 8
HEAD_DIM = 128
INTERMEDIATE = 25600
EPS = 1e-6
ROPE_THETA = 5_000_000.0


def stats(got: torch.Tensor, want: torch.Tensor) -> dict:
    got = got.float()
    want = want.float()
    return {
        "cos": F.cosine_similarity(got.flatten(), want.flatten(), dim=0).item(),
        "rel_l2": ((got - want).norm() / want.norm()).item(),
        "max_abs": (got - want).abs().max().item(),
        "rms_got": got.square().mean().sqrt().item(),
        "rms_want": want.square().mean().sqrt().item(),
    }


class NativeWeights:
    def __init__(self):
        import json as _json

        index = _json.loads((MODEL / "model.safetensors.index.json").read_text())
        self.weight_map = index["weight_map"]
        self.handles = {}
        self.fake_quant = False
        self.records = {}
        self.quant_seconds = 0.0

    def raw(self, name: str) -> torch.Tensor:
        shard = self.weight_map[name]
        handle = self.handles.get(shard)
        if handle is None:
            handle = safe_open(MODEL / shard, framework="pt", device="cpu")
            self.handles[shard] = handle
        return handle.get_tensor(name)

    def linear(self, name: str) -> torch.Tensor:
        weight = self.raw(name).to(torch.bfloat16)
        if not self.fake_quant:
            return weight
        t0 = time.time()
        weight, record = quantize_nvfp4_weight(weight)
        self.quant_seconds += time.time() - t0
        self.records[name] = record
        return weight


def rmsnorm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    dtype = x.dtype
    x32 = x.float()
    x32 = x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + EPS)
    return weight * x32.to(dtype)


def qk_rmsnorm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    dtype = x.dtype
    x32 = x.float()
    x32 = x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + EPS)
    return weight * x32.to(dtype)


def rotary(seq_len: int, device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32, device=device) / HEAD_DIM))
    positions = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = positions[:, None] * inv_freq[None, :]
    # All three M-RoPE axes carry the same positions for a text-only prompt, so
    # the interleaved (24,20,20) recomposition is the identity on values and the
    # standard duplicated rotate-half table is equivalent.
    freq = torch.cat((freqs, freqs), dim=-1)
    return freq.cos().to(dtype)[None], freq.sin().to(dtype)[None]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--layers", type=int, default=50)
    parser.add_argument("--nvfp4", action="store_true")
    parser.add_argument("--out", default=str(ROOT / "logs" / "text_ref.json"))
    parser.add_argument("--save", default=str(ROOT / "ref" / "text_1024.pt"))
    parser.add_argument("--save-layers", default="", help="comma-separated layer indices to dump")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_grad_enabled(False)
    t_start = time.time()

    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    encoding = tokenizer.encode(PROMPT, add_special_tokens=False)
    ids = torch.tensor(encoding.ids, dtype=torch.long)
    weights = NativeWeights()
    weights.fake_quant = args.nvfp4

    emb_table = weights.raw("model.language_model.embed_tokens.weight").to(device=device, dtype=torch.bfloat16)
    hidden = F.embedding(ids.to(device), emb_table).unsqueeze(0)
    del emb_table
    cos, sin = rotary(ids.numel(), device, torch.bfloat16)
    causal = torch.ones(ids.numel(), ids.numel(), dtype=torch.bool, device=device).tril()
    save_layers = {int(value) for value in args.save_layers.split(",") if value.strip()}
    layer_outputs = {}

    for layer in range(args.layers):
        prefix = f"model.language_model.layers.{layer}"
        xn = rmsnorm(hidden, weights.raw(f"{prefix}.input_layernorm.weight").to(device=device, dtype=torch.bfloat16))
        q = F.linear(xn, weights.linear(f"{prefix}.self_attn.q_proj.weight").to(device))
        k = F.linear(xn, weights.linear(f"{prefix}.self_attn.k_proj.weight").to(device))
        v = F.linear(xn, weights.linear(f"{prefix}.self_attn.v_proj.weight").to(device))
        q = q.reshape(1, -1, HEADS, HEAD_DIM)
        k = k.reshape(1, -1, KV_HEADS, HEAD_DIM)
        v = v.reshape(1, -1, KV_HEADS, HEAD_DIM)
        q = qk_rmsnorm(q, weights.raw(f"{prefix}.self_attn.q_norm.weight").to(device=device, dtype=torch.bfloat16))
        k = qk_rmsnorm(k, weights.raw(f"{prefix}.self_attn.k_norm.weight").to(device=device, dtype=torch.bfloat16))
        q = (q * cos[:, :, None, :]) + (rotate_half(q) * sin[:, :, None, :])
        k = (k * cos[:, :, None, :]) + (rotate_half(k) * sin[:, :, None, :])
        q = q.transpose(1, 2)
        k = k.transpose(1, 2).repeat_interleave(HEADS // KV_HEADS, dim=1)
        v = v.transpose(1, 2).repeat_interleave(HEADS // KV_HEADS, dim=1)
        attn = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True, scale=HEAD_DIM**-0.5
        )
        attn = attn.transpose(1, 2).contiguous().reshape(1, ids.numel(), HEADS * HEAD_DIM)
        attn = F.linear(attn, weights.linear(f"{prefix}.self_attn.o_proj.weight").to(device))
        hidden = hidden + attn
        xn = rmsnorm(
            hidden, weights.raw(f"{prefix}.post_attention_layernorm.weight").to(device=device, dtype=torch.bfloat16)
        )
        gate = F.linear(xn, weights.linear(f"{prefix}.mlp.gate_proj.weight").to(device))
        up = F.linear(xn, weights.linear(f"{prefix}.mlp.up_proj.weight").to(device))
        mlp = F.linear(F.silu(gate) * up, weights.linear(f"{prefix}.mlp.down_proj.weight").to(device))
        hidden = hidden + mlp
        if layer in save_layers:
            layer_outputs[layer] = hidden[0].detach().cpu().to(torch.bfloat16)
        if layer % 5 == 0 or layer == args.layers - 1:
            print(
                f"[text-ref] layer {layer} {time.time() - t_start:.1f}s rms={hidden.float().square().mean().sqrt().item():.4f}",
                flush=True,
            )

    golden = torch.load("/data/junda/h3img/out/t2i_1024/golden.pt", map_location="cpu", weights_only=False)
    want = golden["prompt_embeds"].to(device=device, dtype=torch.bfloat16)
    result = {
        "mode": "nvfp4" if args.nvfp4 else "bf16",
        "device": str(device),
        "layers": args.layers,
        "tokens": int(ids.numel()),
        "input_ids": ids.tolist(),
        "prompt": PROMPT,
        "golden": stats(hidden, want),
        "seconds": time.time() - t_start,
        "weight_quant_seconds": weights.quant_seconds,
    }
    if weights.records:
        snrs = [row["snr_db"] for row in weights.records.values()]
        result["nvfp4_weight_snr_db"] = {
            "min": min(snrs), "mean": sum(snrs) / len(snrs), "max": max(snrs), "tensors": len(snrs)
        }
        result["nvfp4_records"] = weights.records
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    save = Path(args.save)
    save.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "prompt": PROMPT,
            "input_ids": ids,
            "position_ids": torch.arange(ids.numel()).repeat(3, 1),
            "hidden": hidden[0].detach().cpu().to(torch.bfloat16),
            "golden": golden["prompt_embeds"][0].to(torch.bfloat16),
            "mode": result["mode"],
            "layer_outputs": layer_outputs,
        },
        save,
    )
    print("RESULT", json.dumps({key: result[key] for key in ("mode", "tokens", "golden", "seconds")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
