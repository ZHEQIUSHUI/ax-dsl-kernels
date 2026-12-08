"""Run the MiniMax-H3-Image text tower on AX8860 (BRUN or CRUN).

Text-only path: tokenizer -> embedding -> decoder layers 0..49 -> the
un-normalized hidden state.  BRUN can consume layer files from a tar stream on
stdin, which keeps the 12 GB NVFP4 text weights off the board's small root
filesystem.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for path in (
    ROOT / "npu" / "axnn",
    ROOT / "npu" / "sgl-kernel-axera" / "python",
    ROOT / "npu" / "sglang_axera" / "python",
    ROOT / "sgl-kernel-axera" / "python",
    ROOT / "sglang_axera" / "python",
    HERE,
):
    if path.exists():
        sys.path.insert(0, str(path))

import torch


def restore_layer(blob: dict) -> dict:
    tensors = dict(blob["tensors"])
    for name in blob.get("fp4", []):
        tensors[name] = tensors[name].view(torch.float4_e2m1fn_x2)
    for name in blob.get("fp8", []):
        tensors[name] = tensors[name].view(torch.float8_e4m3fn)
    groups: dict[str, dict[str, torch.Tensor]] = {"attention": {}, "mlp": {}}
    for name, value in tensors.items():
        group, local = name.split(".", 1)
        groups[group][local] = value
    return groups


class TarLayerCheckpoint:
    """Layer-at-a-time checkpoint backed by a streaming tar on stdin."""

    def __init__(self, embed_path: str):
        self.embed_path = Path(embed_path)
        self.tar = tarfile.open(fileobj=sys.stdin.buffer, mode="r|")
        self._embed = None
        self._last = None

    def embed_table(self):
        if self._embed is None:
            from safetensors.torch import load_file

            self._embed = load_file(self.embed_path)["weight"].to(torch.bfloat16)
        return self._embed, None

    def layer_weights(self, index: int):
        expected = f"layer_{index:03d}.pt"
        while True:
            member = self.tar.next()
            if member is None:
                raise RuntimeError(f"layer stream ended before {expected}")
            if not member.isfile():
                continue
            name = Path(member.name).name
            extracted = self.tar.extractfile(member)
            if extracted is None:
                continue
            data = extracted.read()
            if name != expected:
                print(f"[text] skipping stream member {name}", flush=True)
                continue
            blob = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
            del data
            return restore_layer(blob)


class DirectoryCheckpoint:
    def __init__(self, embed_path: str, layers_dir: str):
        self.embed_path = Path(embed_path)
        self.layers_dir = Path(layers_dir)
        self._embed = None

    def embed_table(self):
        if self._embed is None:
            from safetensors.torch import load_file

            self._embed = load_file(self.embed_path)["weight"].to(torch.bfloat16)
        return self._embed, None

    def layer_weights(self, index: int):
        blob = torch.load(self.layers_dir / f"layer_{index:03d}.pt", map_location="cpu", weights_only=True)
        return restore_layer(blob)


def prompt_ids(args) -> torch.Tensor:
    if args.ids_pt:
        data = torch.load(args.ids_pt, map_location="cpu", weights_only=True)
        return data["input_ids"].reshape(-1).to(torch.int64)
    if args.ids_json:
        return torch.tensor(json.loads(Path(args.ids_json).read_text()), dtype=torch.int64)
    if args.tokenizer:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(args.tokenizer)
        encoding = tok.encode(args.prompt, add_special_tokens=False)
        return torch.tensor(encoding.ids, dtype=torch.int64)
    raise SystemExit("provide --ids-pt, --ids-json, or --tokenizer")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-mode", choices=("brun", "crun"), default=os.environ.get("RUN_MODE", "BRUN").lower())
    parser.add_argument("--cache", default=str(ROOT / "axmodels_text"))
    parser.add_argument("--embed", default="/root/h3img/text_payload/embed_bf16.safetensors")
    parser.add_argument("--layers-dir", default=None)
    parser.add_argument("--tar-stdin", action="store_true")
    parser.add_argument("--native-model", default="/data/junda/hf/MiniMax-H3-Image/text_encoder")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--ids-pt", default=None)
    parser.add_argument("--ids-json", default=None)
    parser.add_argument("--layers", type=int, default=50)
    parser.add_argument("--resident-layers", type=int, default=1)
    parser.add_argument("--core-num", type=int, default=4)
    parser.add_argument("--out", default=str(ROOT / "output" / "prompt_embeds.pt"))
    parser.add_argument("--metrics", default=None)
    args = parser.parse_args()
    os.environ["RUN_MODE"] = args.run_mode.upper()

    import axnn.dsl as ax

    ax.init(chip_num=1, core_num=args.core_num)
    from axnn.dsl.builder_ import KernelBuilder
    from h3_text_kernels.attention import flash_attn
    import importlib

    mlp_mod = importlib.import_module("h3_text_kernels.mlp")
    vocab_mod = importlib.import_module("h3_text_kernels.vocab_embedding")

    if args.run_mode == "brun":
        ax.init_session()
        cache = Path(args.cache)
        cache.mkdir(parents=True, exist_ok=True)
        for module in (flash_attn, mlp_mod, vocab_mod):
            for value in vars(module).values():
                if isinstance(value, KernelBuilder):
                    value.run_mode = ax.RunMode.BRUN
                    value.enable_cache = True
                    value.cache_path = cache

    ids = prompt_ids(args)
    if args.tar_stdin:
        checkpoint = TarLayerCheckpoint(args.embed)
    elif args.layers_dir:
        checkpoint = DirectoryCheckpoint(args.embed, args.layers_dir)
    else:
        from h3img_text.native_weights import NativeTextWeights

        checkpoint = NativeTextWeights(args.native_model)

    from h3img_text.h3_text_llm_axera import H3TextLLMAxera

    device = "axera" if args.run_mode == "brun" else "cpu"
    if os.environ.get("H3IMG_TEXT_KEY_DEBUG"):
        # Print every cache lookup the real BRUN path performs; keep executing.
        original_lookup = KernelBuilder._cache_model_path

        from key_debug import dump as dump_key

        def lookup_key(self, key):
            path = original_lookup(self, key)
            print(
                "KEY", self.func.__name__, key, "cache", self.cache_path,
                "exists", path.is_file(), flush=True,
            )
            dump_key(self)
            return path

        KernelBuilder._cache_model_path = lookup_key
    runner = H3TextLLMAxera(
        checkpoint,
        num_layers=args.layers,
        device=device,
        core_num=args.core_num,
        resident_layers=args.resident_layers,
    )
    layer_seconds = []
    original = runner._run_layer

    def timed_layer(layer_index, ctx, positions, cos, sin, addition=None):
        t0 = time.time()
        result = original(layer_index, ctx, positions, cos, sin, addition)
        layer_seconds.append(time.time() - t0)
        print(f"[text] layer {layer_index} {layer_seconds[-1]:.3f}s", flush=True)
        return result

    runner._run_layer = timed_layer
    t0 = time.time()
    with torch.no_grad():
        hidden = runner.encode(ids)
    elapsed = time.time() - t0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    hidden_cpu = hidden[0].detach().cpu().to(torch.bfloat16)
    torch.save(
        {
            "hidden": hidden_cpu,
            "input_ids": ids.cpu(),
            "position_ids": torch.arange(ids.numel()).repeat(3, 1),
        },
        out,
    )
    metrics = {
        "mode": args.run_mode,
        "tokens": int(ids.numel()),
        "padded": int(hidden.shape[1]),
        "layers": args.layers,
        "seconds": elapsed,
        "embedding_and_setup_seconds": elapsed - sum(layer_seconds),
        "layer_seconds": layer_seconds,
        "layer_mean_seconds": sum(layer_seconds) / max(len(layer_seconds), 1),
        "rms": hidden_cpu.float().square().mean().sqrt().item(),
        "input_ids": ids.tolist(),
        "out": str(out),
    }
    metrics_path = Path(args.metrics) if args.metrics else out.with_suffix(".json")
    metrics_path.write_text(json.dumps(metrics, indent=1))
    print("RESULT", json.dumps(metrics, indent=1), flush=True)
    if args.run_mode == "brun":
        ax.synchronize_stream()
        ax.finalize()


if __name__ == "__main__":
    main()
