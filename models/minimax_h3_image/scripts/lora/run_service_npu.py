"""Resident MiniMax-H3-Image service for AX8860 (.209).

Startup streams the 50 text-encoder layers once from stdin (tar), stages the
DiT blocks and the image VAE in CMM, then serves text -> image requests without
touching disk again.  The HTTP API is intentionally small:

  GET  /health
  POST /generate  {"prompt": str, "seed": 42, "size": 1024, "out": "x.png",
                   "steps": 6, "blocks": 50, "save_embeds": false}

The process is single-threaded: exactly one NPU request runs at a time.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import signal
import sys
import tarfile
import time
import traceback
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# run_text_npu inserts the h3img runner directory at sys.path[0] while it is
# imported.  That directory contains an older sgl_kernel_axera package, so bind
# our worktree kernel first and fail loudly if the LoRA ABI is not present.
import inspect

from sgl_kernel_axera.minimax_h3 import kernels as _lora_kernel_module

if "lora_a_qkv" not in inspect.signature(
    _lora_kernel_module.run_minimax_h3_dit_block
).parameters:
    raise RuntimeError(f"imported a DiT kernel without the LoRA ABI: {_lora_kernel_module.__file__}")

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

from run_t2i_npu import (  # noqa: E402
    PATCH_DIM,
    SIGMAS,
    TILE,
    TILE_OVERLAP,
    T2IRunner,
    padded_length,
    rope_cache,
    unpatchify,
)
from run_text_npu import DirectoryCheckpoint, TarLayerCheckpoint, restore_layer  # noqa: E402
from lora_runtime import build_binding  # noqa: E402
from payload_io import load_shared  # noqa: E402

MAX_TEXT_TOKENS = 256
ROPE_SPATIAL_SCALE = 32.0


def log(message: str, **fields) -> None:
    row = {"t": round(time.time(), 3), "msg": message}
    row.update(fields)
    print(json.dumps(row, ensure_ascii=False), flush=True)


def cmm_used_kb() -> int | None:
    try:
        text = Path("/proc/ax_proc/mem_cmm_info").read_text()
    except OSError:
        return None
    match = re.search(r"CMM_USE_INFO:.*?used=(\d+)KB", text, re.S)
    return int(match.group(1)) if match else None


def spatial_grid(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    """diffusers' aspect-normalized rotary axis, reproduced with numpy."""
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    grid = np.linspace(left, left + ratio, dim // patch, endpoint=False) * ROPE_SPATIAL_SCALE
    return torch.from_numpy(grid).to(torch.float64)


def packed_position_ids(text_rows: int, latent_height: int, latent_width: int) -> torch.Tensor:
    patch_h = patch_w = 2
    rows = (latent_height // patch_h) * (latent_width // patch_w)
    position_ids = torch.zeros((text_rows + rows, 3), dtype=torch.float64)
    position_ids[:text_rows, 0] = torch.arange(text_rows, dtype=torch.float64)
    sqrt_area = math.sqrt(latent_height * latent_width)
    height_grid = spatial_grid(latent_height, patch_h, sqrt_area)
    width_grid = spatial_grid(latent_width, patch_w, sqrt_area)
    frame = torch.stack(torch.meshgrid(height_grid, width_grid, indexing="ij"), dim=-1).reshape(-1, 2)
    position_ids[text_rows:, 0] = float(text_rows)
    position_ids[text_rows:, 1:] = frame
    return position_ids


def patchify_noise(noise: torch.Tensor) -> torch.Tensor:
    batch, channels, frames, height, width = noise.shape
    tokens = noise.reshape(batch, channels, frames, height // 2, 2, width // 2, 2)
    tokens = tokens.permute(0, 2, 3, 5, 1, 4, 6)
    return tokens.reshape(-1, channels * 4).contiguous()


class ResidentService:
    def __init__(self, args):
        self.args = args
        self.started = time.time()
        self.metrics = {"startup": {}, "requests": [], "cmm_kb": {}}
        self.request_index = 0
        self.out_dir = Path(args.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.lora_dir = Path(args.lora_dir)
        self.lora_capacity = int(args.lora_cache_size)
        self.lora_cache: OrderedDict = OrderedDict()
        self.lora_loads = []
        self.base_shared = load_shared(args.payload)
        self.base_shared_np = {
            key: value.view(torch.uint16).numpy() for key, value in self.base_shared.items()
        }

        log("imports_done")
        t0 = time.time()
        runner_args = argparse.Namespace(
            run_mode="brun",
            cache=args.cache,
            payload=args.payload,
            vae_weights=args.vae_weights,
            core_num=args.core_num,
            verbose=False,
            block_cache="device",
            pdd_head=-1,
            vae_max_tiles=0,
        )
        self.runner = T2IRunner(runner_args)
        self.metrics["startup"]["runner_init_seconds"] = time.time() - t0
        self.metrics["cmm_kb"]["after_runner_init"] = cmm_used_kb()
        log("runner_init", seconds=round(time.time() - t0, 3), cmm_kb=cmm_used_kb())

        t0 = time.time()
        self.runner.preload_blocks()
        self.metrics["startup"]["dit_blocks_seconds"] = time.time() - t0
        self.metrics["cmm_kb"]["after_dit_blocks"] = cmm_used_kb()
        log("dit_blocks_loaded", seconds=round(time.time() - t0, 3), cmm_kb=cmm_used_kb())

        t0 = time.time()
        self.runner.preload_vae()
        self.metrics["startup"]["vae_seconds"] = time.time() - t0
        self.metrics["cmm_kb"]["after_vae"] = cmm_used_kb()
        log("vae_loaded", seconds=round(time.time() - t0, 3), cmm_kb=cmm_used_kb())

        self._load_text_encoder()

        self.metrics["startup"]["total_seconds"] = time.time() - self.started
        self.metrics["cmm_kb"]["resident"] = cmm_used_kb()
        self.metrics["text_max_tokens"] = MAX_TEXT_TOKENS
        self.metrics["lora"] = {"capacity": self.lora_capacity, "loaded": []}
        log(
            "SERVICE_READY",
            total_seconds=round(self.metrics["startup"]["total_seconds"], 3),
            cmm_kb=cmm_used_kb(),
            startup=self.metrics["startup"],
        )
        (Path(args.log_dir) / "service_ready.json").write_text(json.dumps(self.metrics, indent=1))

    def _resolve_lora_spec(self, spec: dict) -> tuple[str, float]:
        path = spec.get("path") or spec.get("name")
        if not path:
            raise ValueError("each lora entry needs path or name")
        path = Path(path)
        if not path.is_absolute():
            path = self.lora_dir / path
        if not path.is_file():
            raise FileNotFoundError(f"LoRA not found: {path}")
        scale = float(spec.get("scale", spec.get("strength", 1.0)))
        if not math.isfinite(scale):
            raise ValueError(f"LoRA scale must be finite, got {scale}")
        return str(path.resolve()), scale

    def _binding_key(self, specs: list[tuple[str, float]]) -> tuple:
        rows = []
        for path, scale in specs:
            stat = Path(path).stat()
            rows.append((path, scale, stat.st_size, stat.st_mtime_ns))
        return tuple(rows)

    def lora_binding(self, specs: list[dict]) -> tuple[object, bool, float]:
        resolved = [self._resolve_lora_spec(spec) for spec in specs]
        key = self._binding_key(resolved)
        cached = self.lora_cache.get(key)
        if cached is not None:
            self.lora_cache.move_to_end(key)
            return cached, True, 0.0
        t0 = time.time()
        binding = build_binding(
            [path for path, _ in resolved],
            [scale for _, scale in resolved],
            self.base_shared_np,
            self.runner.device,
        )
        seconds = time.time() - t0
        self.lora_cache[key] = binding
        while len(self.lora_cache) > self.lora_capacity:
            self.lora_cache.popitem(last=False)
        self.lora_loads.append(
            {"key": key, "seconds": seconds, "bytes": binding.bytes, **binding.summary()}
        )
        self.metrics["lora"]["loaded"] = [
            item.summary() for item in self.lora_cache.values()
        ]
        log("lora_loaded", key=key, seconds=round(seconds, 4), bytes=binding.bytes)
        return binding, False, seconds

    def zero_binding(self):
        key = (("__zero__", 0.0),)
        cached = self.lora_cache.get(key)
        if cached is not None:
            self.lora_cache.move_to_end(key)
            return cached
        binding = build_binding([], [], self.base_shared_np, self.runner.device)
        self.lora_cache[key] = binding
        while len(self.lora_cache) > self.lora_capacity:
            self.lora_cache.popitem(last=False)
        return binding

    def _load_text_encoder(self):
        import importlib

        args = self.args
        import axnn.dsl as ax
        from axnn.dsl.builder_ import KernelBuilder
        from h3_text_kernels.attention import flash_attn
        from h3img_text.h3_text_llm_axera import H3TextLLMAxera

        # Import the modules, not the package's re-exported functions: the
        # builder objects live on the modules and need the board cache path.
        text_modules = (
            flash_attn,
            importlib.import_module("h3_text_kernels.mlp"),
            importlib.import_module("h3_text_kernels.vocab_embedding"),
        )
        for module in text_modules:
            for value in vars(module).values():
                if isinstance(value, KernelBuilder):
                    value.run_mode = ax.RunMode.BRUN
                    value.enable_cache = True
                    value.cache_path = Path(args.text_cache)

        if args.text_layers_dir:
            checkpoint = DirectoryCheckpoint(args.text_embed, args.text_layers_dir)
        else:
            checkpoint = TarLayerCheckpoint(args.text_embed)
        self.text_checkpoint = checkpoint
        self.text = H3TextLLMAxera(
            checkpoint,
            num_layers=50,
            device=self.runner.device,
            core_num=args.core_num,
            resident_layers=None,
        )
        t0 = time.time()
        self.text.embed_table()
        self.metrics["startup"]["text_embed_seconds"] = time.time() - t0
        log("text_embed_loaded", seconds=round(time.time() - t0, 3), cmm_kb=cmm_used_kb())

        t0 = time.time()
        layer_times = []
        last = {"t": time.time()}

        def progress(index):
            now = time.time()
            layer_times.append(now - last["t"])
            last["t"] = now
            if index % 5 == 0 or index == 49:
                log("text_layer_loaded", layer=index, seconds=round(layer_times[-1], 3), cmm_kb=cmm_used_kb())

        self.text.preload_layers(progress=progress)
        self.metrics["startup"]["text_layers_seconds"] = time.time() - t0
        self.metrics["startup"]["text_layer_seconds"] = layer_times
        self.metrics["cmm_kb"]["after_text"] = cmm_used_kb()
        log("text_loaded", seconds=round(time.time() - t0, 3), cmm_kb=cmm_used_kb())

    def generate(self, request: dict) -> dict:
        started = time.time()
        prompt = request.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        seed = int(request.get("seed", 42))
        size = int(request.get("size", 1024))
        if size not in (1024, 2048):
            raise ValueError("size must be 1024 or 2048")
        steps = int(request.get("steps", 6))
        blocks = int(request.get("blocks", 50))
        if not 1 <= steps <= 6 or not 1 <= blocks <= 50:
            raise ValueError("steps must be 1..6 and blocks 1..50")
        self.request_index += 1
        tag = request.get("tag") or f"req{self.request_index:03d}"
        out_name = request.get("out") or f"{tag}_{size}.png"
        out_path = self.out_dir / Path(out_name).name
        lora_specs = request.get("loras") or []
        if not isinstance(lora_specs, list):
            raise ValueError("loras must be a list of {path|name, scale} objects")
        lora_hit = None
        lora_build_seconds = 0.0
        if lora_specs:
            binding, lora_hit, lora_build_seconds = self.lora_binding(lora_specs)
        elif self.args.unified_lora:
            binding = self.zero_binding()
            lora_hit = True
        else:
            binding = None

        t0 = time.time()
        encoding = self.tokenizer.encode(prompt, add_special_tokens=False)
        ids = list(encoding.ids)
        truncated = len(ids) > MAX_TEXT_TOKENS
        if truncated:
            ids = ids[:MAX_TEXT_TOKENS]
        if not ids:
            raise ValueError("tokenizer returned no ids")
        text_rows = len(ids)
        tokenize_seconds = time.time() - t0

        t0 = time.time()
        ids_tensor = torch.tensor(ids, dtype=torch.int64)
        hidden = self.text.encode(ids_tensor)
        prompt_embeds = hidden[0].detach().cpu().to(torch.bfloat16).contiguous()
        del hidden
        text_seconds = time.time() - t0

        latent_side = size // 16
        latent_height = latent_width = latent_side
        image_tokens = (latent_side // 2) ** 2
        used = text_rows + image_tokens
        fast_path = text_rows == 51 and size == 1024
        if fast_path:
            # The existing AXModels were compiled with the golden host bound
            # tuple and are the fastest path for exactly 51 text rows.
            padded = padded_length(used)
            self.runner.bounds_override = (0, used, padded)
            refiner_rows = 64
            path = "golden_host_bounds"
        else:
            # Runtime cu_seqlens requires a 512-aligned physical tensor and the
            # valid prefix must end inside the final 512-row granule.
            base = padded_length(used)
            padded = base + (-base) % 512
            self.runner.bounds_override = None
            refiner_rows = self.args.refiner_rows
            path = "runtime_bounds"
        if used > padded:
            raise ValueError((used, padded))
        if binding is not None and not (size == 1024 and padded in (1280, 1536)):
            raise ValueError(
                f"LoRA is compiled for the 1024² S=1280/1536 tiers only; got size={size} padded={padded}"
            )
        if not fast_path and not (padded - 512 < used <= padded):
            raise ValueError(f"runtime mask window violated: used={used} padded={padded}")

        t0 = time.time()
        position_ids = packed_position_ids(text_rows, latent_height, latent_width)
        rope = rope_cache(position_ids, used, padded)
        rope = tuple(value.to(self.runner.device) for value in rope)
        token_tags = torch.cat(
            [torch.ones(text_rows, dtype=torch.int64), torch.zeros(image_tokens, dtype=torch.int64)]
        )
        combined = torch.zeros(padded, dtype=torch.int64)
        combined[:used] = token_tags
        combined = combined.to(self.runner.device)
        generator = torch.Generator().manual_seed(seed)
        noise = torch.randn((1, 24, 1, latent_height, latent_width), generator=generator, dtype=torch.float32)
        sample = patchify_noise(noise).float()
        input_seconds = time.time() - t0

        self.runner.text_rows = text_rows
        self.runner.host_projection = True
        self.runner.refiner_rows = refiner_rows
        if fast_path:
            refiner_bounds = (0, text_rows, refiner_rows)
        else:
            refiner_bounds = self.runner._runtime_bounds(text_rows, refiner_rows)
        t0 = time.time()
        refined_text, packed0 = self.runner.refine_text(
            prompt_embeds, sample, padded, bounds=refiner_bounds, lora=binding
        )
        refine_seconds = time.time() - t0

        step_records = []
        step_t0 = time.time()
        for step in range(steps):
            t0 = time.time()
            velocity, block_seconds = self.runner.dit_step(
                sample,
                refined_text,
                prompt_embeds,
                step,
                blocks,
                padded,
                combined,
                rope,
                packed=packed0 if step == 0 else None,
                lora=binding,
            )
            sample = sample + (SIGMAS[step] - SIGMAS[step + 1]) * velocity.cpu().float()
            step_records.append(
                {
                    "step": step,
                    "sigma": SIGMAS[step],
                    "seconds": round(time.time() - t0, 4),
                    "block_kernel_seconds": round(self.runner.last_step_metrics["block_kernel_seconds"], 4),
                    "embedding_seconds": round(self.runner.last_step_metrics["embedding_seconds"], 4),
                    "final_seconds": round(self.runner.last_step_metrics["final_seconds"], 4),
                    "nonblock_seconds": round(self.runner.last_step_metrics["nonblock_seconds"], 4),
                    "blocks": len(block_seconds),
                }
            )
        dit_seconds = time.time() - step_t0

        latents = unpatchify(sample, latent_height, latent_width)
        t0 = time.time()
        pixels = self.runner.decode_vae(latents)
        vae_seconds = time.time() - t0

        t0 = time.time()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        from PIL import Image

        with open(temp_path, "wb") as handle:
            Image.fromarray(
                (pixels.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            ).save(handle, format="PNG", compress_level=1)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, out_path)
        png_seconds = time.time() - t0

        embeds_path = None
        if request.get("save_embeds"):
            embeds_path = out_path.with_suffix(".embeds.pt")
            torch.save({"hidden": prompt_embeds, "input_ids": ids_tensor}, embeds_path)

        latents_path = None
        if request.get("save_latents"):
            latents_path = out_path.with_suffix(".latents.pt")
            torch.save({"latents": latents.cpu(), "rows": sample.cpu()}, latents_path)

        record = {
            "ok": True,
            "tag": tag,
            "prompt": prompt,
            "seed": seed,
            "size": size,
            "steps": steps,
            "blocks": blocks,
            "text_rows": text_rows,
            "used": used,
            "padded": padded,
            "path": path,
            "truncated": truncated,
            "input_ids": ids,
            "seconds": {
                "tokenize": round(tokenize_seconds, 4),
                "text_encoder": round(text_seconds, 4),
                "inputs": round(input_seconds, 4),
                "refiner": round(refine_seconds, 4),
                "dit": round(dit_seconds, 4),
                "vae": round(vae_seconds, 4),
                "png": round(png_seconds, 4),
                "total": round(time.time() - started, 4),
            },
            "steps_detail": step_records,
            "vae": self.runner.vae_metrics,
            "cmm_kb": cmm_used_kb(),
            "loras": [{"path": path, "scale": scale} for path, scale in zip(
                (binding.loras if binding is not None else ()),
                (binding.scales if binding is not None else ()),
            )],
            "lora": {
                "cache_hit": lora_hit,
                "build_seconds": round(lora_build_seconds, 4),
                "binding": None if binding is None else binding.summary(),
            },
            "out": str(out_path),
        }
        if embeds_path is not None:
            record["embeds"] = str(embeds_path)
        if latents_path is not None:
            record["latents"] = str(latents_path)
        self.metrics["requests"].append(record)
        metrics_path = out_path.with_suffix(".json")
        metrics_path.write_text(json.dumps(record, indent=1, ensure_ascii=False))
        record["metrics"] = str(metrics_path)
        log("request_done", tag=tag, seconds=record["seconds"], cmm_kb=record["cmm_kb"])
        return record

    def health(self) -> dict:
        return {
            "ok": True,
            "ready": True,
            "uptime_seconds": round(time.time() - self.started, 3),
            "requests": len(self.metrics["requests"]),
            "startup": self.metrics["startup"],
            "cmm_kb": cmm_used_kb(),
            "text_max_tokens": MAX_TEXT_TOKENS,
            "lora": {
                "capacity": self.lora_capacity,
                "loaded": [item.summary() for item in self.lora_cache.values()],
                "loads": self.lora_loads,
            },
        }

    def close(self):
        try:
            self.runner.ax.synchronize_stream()
            self.runner.ax.finalize()
        except Exception:
            pass


def make_handler(service: ResidentService):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, code: int, payload: dict):
            body = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            log("http", client=self.client_address[0], line=fmt % args)

        def do_GET(self):
            if self.path in ("/health", "/"):
                self._send(200, service.health())
            elif self.path == "/loras":
                self._send(
                    200,
                    {
                        "ok": True,
                        "capacity": service.lora_capacity,
                        "available": [
                            {
                                "name": path.name,
                                "path": str(path),
                                "bytes": path.stat().st_size,
                            }
                            for path in sorted(service.lora_dir.glob("*.safetensors"))
                        ],
                        "loras": [item.summary() for item in service.lora_cache.values()],
                    },
                )
            else:
                self._send(404, {"ok": False, "error": "not found"})

        def do_POST(self):
            if self.path == "/loras":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    request = json.loads(self.rfile.read(length) or b"{}")
                    specs = request.get("loras") or [request]
                    if not isinstance(specs, list):
                        raise ValueError("loras must be a list")
                    binding, hit, seconds = service.lora_binding(specs)
                    self._send(
                        200,
                        {
                            "ok": True,
                            "loras": [
                                {
                                    "cache_hit": hit,
                                    "build_seconds": seconds,
                                    **binding.summary(),
                                }
                            ],
                        },
                    )
                except Exception as exc:
                    self._send(400, {"ok": False, "error": repr(exc)})
                return
            if self.path != "/generate":
                self._send(404, {"ok": False, "error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                request = json.loads(self.rfile.read(length) or b"{}")
                record = service.generate(request)
                self._send(200, record)
            except Exception as exc:
                traceback.print_exc()
                self._send(500, {"ok": False, "error": repr(exc), "traceback": traceback.format_exc()})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=18500)
    parser.add_argument("--cache", default=str(ROOT / "axmodels_board_v3"))
    parser.add_argument("--text-cache", default=str(ROOT / "axmodels_text256"))
    parser.add_argument("--payload", default="/root/h3img/payload")
    parser.add_argument("--vae-weights", default="/root/h3img/payload/vae_bf16.safetensors")
    parser.add_argument("--text-embed", default="/root/h3img/text_payload/embed_bf16.safetensors")
    parser.add_argument("--text-layers-dir", default=None)
    parser.add_argument("--tokenizer", default="/root/h3img/text_payload/tokenizer.json")
    parser.add_argument("--out-dir", default=str(ROOT / "output"))
    parser.add_argument("--log-dir", default=str(ROOT / "logs"))
    parser.add_argument("--core-num", type=int, default=4)
    parser.add_argument("--refiner-rows", type=int, default=512)
    parser.add_argument("--lora-dir", default="/mnt/ssd/qiushui/h3lora/loras_src")
    parser.add_argument("--lora-cache-size", type=int, default=2)
    parser.add_argument("--unified-lora", action="store_true",
                        help="always use the LoRA-capable kernel with zero A/B for no-LoRA requests")
    args = parser.parse_args()
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)

    from tokenizers import Tokenizer

    try:
        service = ResidentService(args)
    except Exception:
        traceback.print_exc()
        log("SERVICE_FAILED", error=traceback.format_exc())
        raise
    service.tokenizer = Tokenizer.from_file(args.tokenizer)

    server = HTTPServer((args.host, args.port), make_handler(service))

    def stop(signum, frame):
        log("stopping", signal=signum)
        service.close()
        os._exit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    log("listening", host=args.host, port=args.port)
    try:
        server.serve_forever(poll_interval=1.0)
    finally:
        service.close()


if __name__ == "__main__":
    main()
