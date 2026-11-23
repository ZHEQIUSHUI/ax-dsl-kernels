"""Board-side BRUN smoke for every 1024x1024 kernel with real inputs."""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from payload_io import adaln_input, build_padded_rope, load_adaln, load_block, block_runtime_args
from run_t2i_npu import HIDDEN, TEXT_ROWS, T2IRunner, move, padded_length, rope_cache


class Args:
    run_mode = "brun"
    size = 1024
    steps = 1
    blocks = 1
    core_num = 4
    cache = str(Path(__file__).resolve().parent.parent / "axmodels_board")
    payload = "/root/h3img/payload"
    vae_weights = "/root/h3img/payload/vae_bf16.safetensors"
    pdd_head = -1
    vae_max_tiles = 0
    skip_vae = False
    save_latents = False
    verbose = False
    block_cache = "device"


def metrics(got: torch.Tensor, want: torch.Tensor) -> dict:
    got = got.detach().float().cpu()
    want = want.detach().float().cpu()
    return {
        "cos": F.cosine_similarity(got.flatten(), want.flatten(), dim=0).item(),
        "rel_l2": ((got - want).norm() / want.norm()).item(),
        "max_abs": (got - want).abs().max().item(),
        "shape": list(got.shape),
    }


def cmm_used_kb() -> int | None:
    try:
        text = Path("/proc/ax_proc/mem_cmm_info").read_text()
    except OSError:
        return None
    match = re.search(r"used=(\d+)KB", text)
    return int(match.group(1)) if match else None


class CMMSampler(threading.Thread):
    def __init__(self, interval=0.05):
        super().__init__(daemon=True)
        self.interval = interval
        self.peak = 0
        self.samples = 0
        self.stop_event = threading.Event()

    def run(self):
        while not self.stop_event.is_set():
            value = cmm_used_kb()
            if value is not None:
                self.peak = max(self.peak, value)
                self.samples += 1
            self.stop_event.wait(self.interval)

    def stop(self):
        self.stop_event.set()
        self.join(timeout=2)


def sync(ax) -> None:
    ax.synchronize_stream()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", default="/root/h3img/board_pkg/inputs/t2i_1024.pt")
    parser.add_argument("--ref-dir", default="/root/h3img/ref")
    parser.add_argument("--crun-dir", default="/root/h3img/crun_out")
    parser.add_argument("--out", default="/root/h3img/board_pkg/output/board_smoke.json")
    parser.add_argument("--skip-vae", action="store_true")
    args = parser.parse_args()

    runner_args = Args()
    runner_args.skip_vae = args.skip_vae
    runner = T2IRunner(runner_args)
    ax = runner.ax
    data = torch.load(args.inputs, map_location="cpu", weights_only=False)
    prompt_embeds = data["prompt_embeds"][0] if data["prompt_embeds"].ndim == 3 else data["prompt_embeds"]
    sample = data["initial_hidden"][0].float().cpu()
    used = TEXT_ROWS + sample.shape[0]
    padded = padded_length(used)

    refiner_ref = torch.load(Path(args.ref_dir) / "1024_refiner.pt", map_location="cpu", weights_only=True)
    block_ref = torch.load(Path(args.ref_dir) / "1024_block0.pt", map_location="cpu", weights_only=False)
    final_ref = torch.load(Path(args.ref_dir) / "1024_final.pt", map_location="cpu", weights_only=True)
    tile_ref = torch.load(Path(args.ref_dir) / "vae_tile_1024.pt", map_location="cpu", weights_only=False)
    crun = Path(args.crun_dir)

    results: dict[str, dict] = {}
    sampler = CMMSampler()
    sampler.start()

    t0 = time.time()
    projected = runner._embedding(sample, prompt_embeds, padded)
    sync(ax)
    results["embedding"] = {
        "seconds": time.time() - t0,
        "vs_crun": metrics(projected[:used], torch.load(crun / "embedding" / "output.pt", map_location="cpu", weights_only=True)[:used]),
    }
    print("STAGE embedding", json.dumps(results["embedding"]), flush=True)

    refiner_size = max((TEXT_ROWS + 63) // 64 * 64, 64)
    buffer = torch.zeros((refiner_size, HIDDEN), dtype=torch.bfloat16, device=runner.device)
    buffer[:TEXT_ROWS] = projected[:TEXT_ROWS]
    stack = [
        tuple(
            runner.shared[f"refiner.{index}.{name}"]
            for name in ("norm1", "norm2", "qkv", "q_norm", "k_norm", "out", "fc1", "fc2")
        )
        for index in range(2)
    ]
    t0 = time.time()
    refined = runner.K.run_minimax_h3_token_refiner_stack(
        buffer,
        stack,
        runner.shared["refiner.final_norm"],
        cu_seqlens=(0, TEXT_ROWS, refiner_size),
        core_num=runner_args.core_num,
    )
    sync(ax)
    expected_refiner = torch.load(crun / "token_refiner" / "output.pt", map_location="cpu", weights_only=True)
    results["token_refiner"] = {
        "seconds": time.time() - t0,
        "vs_crun_used": metrics(refined[:TEXT_ROWS], expected_refiner[:TEXT_ROWS]),
        "vs_gpu_ref": metrics(refined[:TEXT_ROWS], refiner_ref["output"]),
    }
    print("STAGE token_refiner", json.dumps(results["token_refiner"]), flush=True)

    block = block_runtime_args(load_block(0, runner_args.payload))
    block = move(block, runner.device)
    rope = move(build_padded_rope(block_ref, used, padded), runner.device)
    combined = torch.zeros(padded, dtype=torch.int64, device=runner.device)
    combined[:used] = block_ref["adaln_indices"].to(torch.int64).to(runner.device)
    x = torch.zeros((padded, HIDDEN), dtype=torch.bfloat16, device=runner.device)
    x[:used] = block_ref["x"][0].to(torch.bfloat16).to(runner.device)
    adaln = load_adaln(runner_args.payload)
    params = tuple(
        value.detach().to(device=runner.device, dtype=torch.bfloat16).contiguous()
        for value in adaln[0]["blocks"][0]
    )
    t0 = time.time()
    block_out = runner.K.run_minimax_h3_dit_block(
        x,
        adaln_input(adaln[0], device=runner.device),
        combined,
        block["norm1_weight"],
        block["norm2_weight"],
        block["qkv_weight"],
        block["q_norm_weight"],
        block["k_norm_weight"],
        block["out_weight"],
        block["fc1_weight"],
        block["fc2_weight"],
        qkv_scale=block["qkv_scale"],
        qkv_scale2=block["qkv_scale2"],
        out_scale=block["out_scale"],
        out_scale2=block["out_scale2"],
        fc1_scale=block["fc1_scale"],
        fc1_scale2=block["fc1_scale2"],
        fc2_scale=block["fc2_scale"],
        fc2_scale2=block["fc2_scale2"],
        cu_seqlens=(0, used, padded),
        rope_cache=rope,
        adaln_params=params,
        core_num=runner_args.core_num,
    )
    sync(ax)
    results["dit_block0"] = {
        "seconds": time.time() - t0,
        "vs_crun": metrics(block_out[:used], torch.load(crun / "dit_block0" / "output.pt", map_location="cpu", weights_only=True)[:used]),
        "vs_gpu_nvfp4": metrics(block_out[:used], torch.load(Path(args.ref_dir) / "1024_block0_nvfp4.pt", map_location="cpu", weights_only=True)["output"]),
    }
    print("STAGE dit_block0", json.dumps(results["dit_block0"]), flush=True)

    fx = torch.zeros((padded, HIDDEN), dtype=torch.bfloat16, device=runner.device)
    fx[:used] = final_ref["x"][0].to(torch.bfloat16).to(runner.device)
    inverse = torch.zeros(padded, dtype=torch.int64, device=runner.device)
    inverse[:used] = final_ref["timestep_indices"].to(torch.int64).to(runner.device)
    shift, scale = adaln[0]["final"]
    t0 = time.time()
    video = runner.KI.run_minimax_h3_image_final_layer(
        fx,
        inverse,
        runner.shared["final.norm"],
        runner.shared["pdd.0.weight"],
        runner.shared["pdd.0.bias"],
        adaln_input=adaln_input(adaln[0], device=runner.device),
        adaln_params=(shift.to(runner.device), scale.to(runner.device)),
        core_num=runner_args.core_num,
    )
    sync(ax)
    expected_final = torch.load(crun / "final_layer" / "output.pt", map_location="cpu", weights_only=True)["video"]
    results["final_layer"] = {
        "seconds": time.time() - t0,
        "vs_crun": metrics(video[:used], expected_final[:used]),
        "vs_gpu_rows": metrics(
            video.index_select(0, final_ref["image_indices"].to(runner.device)),
            final_ref["video_rows"],
        ),
    }
    print("STAGE final_layer", json.dumps(results["final_layer"]), flush=True)

    if not args.skip_vae:
        from safetensors.torch import load_file
        try:
            from axnn.dsl.kernels.minimax_h3_image_vae.runner import MiniMaxH3ImageVAERunner
        except ImportError:
            from h3img_image_vae.runner import MiniMaxH3ImageVAERunner

        runner_args.vae_max_tiles = 1
        latent_mean_cpu = torch.tensor(
            [0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
             -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
             -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
             -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
             -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
             -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264],
            dtype=torch.float32,
        ).view(1, -1, 1, 1)
        latent_std_cpu = torch.tensor(
            [1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
             1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
             0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
             0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
             2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
             3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523],
            dtype=torch.float32,
        ).view(1, -1, 1, 1)
        raw_tile = (tile_ref["latents"].float() - latent_mean_cpu) / latent_std_cpu
        t0 = time.time()
        pixels = runner.decode_vae(raw_tile.to(torch.bfloat16))
        sync(ax)
        expected_pixels = torch.load(crun / "vae_tile" / "pixels.pt", map_location="cpu", weights_only=True)
        pixel_mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(1, -1, 1, 1)
        pixel_std = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(1, -1, 1, 1)

        def normalized(raw):
            value = (raw.float() * pixel_std + pixel_mean).clamp(0, 1)
            return ((value * 255).clamp(0, 255).to(torch.uint8).float() / 255)[0]

        results["vae_tile"] = {
            "seconds": time.time() - t0,
            "vs_crun_raw_cos": metrics(pixels, normalized(expected_pixels)),
            "vs_gpu_ref_raw_cos": metrics(pixels, normalized(tile_ref["pixels"])),
        }

        vae = MiniMaxH3ImageVAERunner(load_file(runner_args.vae_weights)).to(runner.device)
        latent_mean = torch.tensor(
            [0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
             -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
             -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
             -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
             -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
             -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264],
            dtype=torch.float32,
            device=runner.device,
        ).view(1, -1, 1, 1)
        latent_std = torch.tensor(
            [1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
             1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
             0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
             0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
             2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
             3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523],
            dtype=torch.float32,
            device=runner.device,
        ).view(1, -1, 1, 1)
        z = tile_ref["latents"].to(runner.device).float()
        t0 = time.time()
        raw = vae.decode(z, core_count=runner_args.core_num)
        sync(ax)
        torch.save(raw.cpu().float(), Path(args.out).with_name("vae_tile_raw.pt"))
        torch.save(pixels, Path(args.out).with_name("vae_tile_normalized.pt"))
        results["vae_tile"]["raw_seconds"] = time.time() - t0
        results["vae_tile"]["raw_vs_crun"] = metrics(raw, expected_pixels)
        results["vae_tile"]["raw_vs_gpu_ref"] = metrics(raw, tile_ref["pixels"])
        print("STAGE vae_tile", json.dumps(results["vae_tile"]), flush=True)

    sampler.stop()
    result = {
        "used": used,
        "padded": padded,
        "stages": results,
        "cmm_peak_kb": sampler.peak,
        "cmm_samples": sampler.samples,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print("RESULT", json.dumps(result, indent=1), flush=True)
    ax.finalize()


if __name__ == "__main__":
    main()
