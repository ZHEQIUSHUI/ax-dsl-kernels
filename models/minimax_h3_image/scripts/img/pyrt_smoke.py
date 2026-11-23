"""Board smoke checks for the framework-free h3img runtime.

Every kernel is fed a real activation slice exported from the GPU reference.
Only ABI padding beyond the valid rows is zero.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pyrt"))

from h3img.bf16 import bf16_to_f32, f32_to_bf16  # noqa: E402
from h3img.dit import DitRunner, SIGMAS  # noqa: E402
from h3img.hostmath import patchify_noise, unpatchify  # noqa: E402
from h3img.pipeline import Pipeline  # noqa: E402
from h3img.release import Release  # noqa: E402
from h3img.text_encoder import TextEncoder  # noqa: E402
from h3img.vae import VaeDecoder  # noqa: E402
from h3img.weights import WeightStore  # noqa: E402


def metrics(got, want) -> dict:
    got = np.asarray(got, dtype=np.float64).reshape(-1)
    want = np.asarray(want, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(got) * np.linalg.norm(want))
    return {
        "cos": float(np.dot(got, want) / denom) if denom else 0.0,
        "rel_l2": float(np.linalg.norm(got - want) / np.linalg.norm(want)),
        "max_abs": float(np.max(np.abs(got - want))),
    }


def bf16_file(path: Path) -> np.ndarray:
    return np.load(path, mmap_mode="r")


def runtime_cmm() -> dict:
    from h3img.npu import Runtime

    free, total = Runtime.get().cmm()
    return {"free": free, "total": total, "used": total - free}


def timer() -> float:
    return time.perf_counter()


def close_all(*values) -> None:
    for value in values:
        if value is not None:
            value.close()


def dit_small(args, result: dict) -> None:
    release = Release.find(args.release)
    store = WeightStore(release).load(parts=("dit",))
    runner = None
    try:
        t0 = timer()
        runner = DitRunner(release, store)
        runner.preallocate()
        result["dit_handle_seconds"] = timer() - t0
        result["cmm_after_dit"] = runtime_cmm()

        prompt = bf16_file(args.ref / "golden1024" / "prompt_embeds_bf16.npy")
        latents = np.load(args.ref / "golden1024" / "initial_latents_f32.npy")
        result["prepare_seconds"] = runner.prepare(prompt, patchify_noise(latents[:, :, None]), 1024)

        if args.size == 1024:
            x_name = "block0_x_bf16.npy"
            want_name = "block0_nvfp4_output_bf16.npy"
            valid = 1075
        else:
            x_name = "block0_2048_x_bf16.npy"
            want_name = "block0_2048_nvfp4_output_bf16.npy"
            valid = 4147
        if args.size == 2048:
            prompt = bf16_file(args.ref / "golden2048" / "prompt_embeds_bf16.npy")
            latents = np.load(args.ref / "golden2048" / "initial_latents_f32.npy")
            runner.prepare(prompt, patchify_noise(latents[:, :, None]), 2048)

        t0 = timer()
        output = runner.run_block(0, 0, bf16_file(args.ref / "npy" / x_name))
        result["block_seconds"] = timer() - t0
        got = output.download(np.uint16, (runner.padded, 5376))[:valid]
        result["block0"] = metrics(bf16_to_f32(got), bf16_to_f32(bf16_file(args.ref / "npy" / want_name)))

        if args.size == 1024:
            t0 = timer()
            refined = runner.run_refiner_only(bf16_file(args.ref / "npy" / "refiner_input_bf16.npy"))
            result["refiner_seconds"] = timer() - t0
            got = refined.download(np.uint16, (64, 5376))[:51]
            result["refiner"] = metrics(
                bf16_to_f32(got), bf16_to_f32(bf16_file(args.ref / "npy" / "refiner_output_bf16.npy"))
            )

            t0 = timer()
            video = runner.run_final(0, bf16_file(args.ref / "npy" / "final_x_bf16.npy"))
            result["final_seconds"] = timer() - t0
            rows = video.download(np.uint16, (runner.padded, 96))[51:1075]
            result["final"] = metrics(
                bf16_to_f32(rows), np.load(args.ref / "npy" / "final_video_rows_f32.npy")
            )
            result["adaln_input_match"] = bool(
                np.array_equal(
                    runner.weights.adaln_input[0].download(np.uint16, (1, 2688)),
                    bf16_file(args.ref / "npy" / "final_adaln_input_bf16.npy")[None],
                )
            )
        result["cmm_after_checks"] = runtime_cmm()
    finally:
        close_all(runner, store)


def text_check(args, result: dict) -> None:
    release = Release.find(args.release)
    store = WeightStore(release).load(parts=("text",))
    encoder = None
    try:
        t0 = timer()
        encoder = TextEncoder(release, store)
        result["text_handle_seconds"] = timer() - t0
        ids = np.load(args.ref / "npy" / "text_input_ids.npy").astype(np.int64).tolist()
        t0 = timer()
        got = encoder.encode(ids)
        result["text_seconds"] = timer() - t0
        result["text_hidden"] = metrics(
            bf16_to_f32(got), bf16_to_f32(bf16_file(args.ref / "npy" / "text_hidden_bf16.npy"))
        )
        result["cmm_after_text"] = runtime_cmm()

        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(release.tokenizer))
        prompt = (args.ref / "npy" / "prompt.txt").read_text().strip()
        local_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        result["tokenizer_match"] = local_ids == ids
        result["token_count"] = len(local_ids)
    finally:
        close_all(encoder, store)


def vae_tile(args, result: dict) -> None:
    release = Release.find(args.release)
    store = WeightStore(release).load(parts=("vae",))
    decoder = None
    try:
        t0 = timer()
        decoder = VaeDecoder(release, store)
        decoder.preallocate()
        result["vae_handle_seconds"] = timer() - t0
        z = bf16_to_f32(bf16_file(args.ref / "npy" / "vae_tile_latents_bf16.npy"))
        tokens = f32_to_bf16(z[0].transpose(1, 2, 0).reshape(1, 256, 24))
        t0 = timer()
        pixels = decoder.decode_batch(tokens)
        result["vae_tile_seconds"] = timer() - t0
        np.save(args.out_dir / "pyrt_vae_tile_raw.npy", pixels)
        want = bf16_to_f32(bf16_file(args.ref / "npy" / "vae_tile_pixels_bf16.npy"))[0]
        result["vae_tile_raw"] = metrics(pixels[0], want)
        result["cmm_after_vae"] = runtime_cmm()
    finally:
        close_all(decoder, store)


def one_step(args, result: dict) -> None:
    release = Release.find(args.release)
    golden = args.ref / f"golden{args.size}"
    suffix = "" if args.size == 1024 else f"_{args.size}"
    pipeline = Pipeline(release, verbose=False)
    try:
        t0 = timer()
        pipeline.load(parts=("dit", "vae"), tokenizer=False)
        result["startup_seconds"] = timer() - t0
        result["cmm_resident"] = runtime_cmm()
        latency = np.load(golden / "initial_latents_f32.npy")
        velocity = np.load(golden / "step_velocity_f32.npy")
        t0 = timer()
        output = pipeline.generate(
            size=args.size,
            steps=1,
            blocks=50,
            out=args.out_dir / f"pyrt_one_step{suffix}.png",
            prompt_embeds=bf16_file(golden / "prompt_embeds_bf16.npy"),
            initial_latents=latency,
            golden_steps=velocity[:1],
        )
        result["one_step_seconds"] = timer() - t0
        result["velocity"] = output["seconds"]["steps_detail"][0]
        expected_hidden = patchify_noise(latency[:, :, None]) + (SIGMAS[0] - SIGMAS[1]) * velocity[0]
        latent_side = args.size // 16
        expected = unpatchify(expected_hidden, latent_side, latent_side)
        result["one_step_latents"] = metrics(output["latents"], expected)
        result["cmm_after_one_step"] = runtime_cmm()
    finally:
        pipeline.close()


def six_steps(args, result: dict) -> None:
    release = Release.find(args.release)
    golden = args.ref / f"golden{args.size}"
    suffix = "" if args.size == 1024 else f"_{args.size}"
    pipeline = Pipeline(release, verbose=False)
    try:
        t0 = timer()
        pipeline.load(parts=("dit", "text", "vae"))
        result["startup_seconds"] = timer() - t0
        result["cmm_resident"] = runtime_cmm()
        latency = np.load(golden / "initial_latents_f32.npy")
        velocity = np.load(golden / "step_velocity_f32.npy")
        t0 = timer()
        output = pipeline.generate(
            size=args.size,
            steps=6,
            blocks=50,
            out=args.out_dir / f"pyrt_six_steps{suffix}.png",
            prompt_embeds=bf16_file(golden / "prompt_embeds_bf16.npy"),
            initial_latents=latency,
            golden_steps=velocity,
            save_latents=args.out_dir / f"pyrt_six_latents{suffix}.npy",
        )
        result["six_step_seconds"] = timer() - t0
        result["seconds"] = output["seconds"]
        result["final_latents_vs_gpu"] = metrics(
            output["latents"], np.load(golden / "final_latents_f32.npy")
        )
        result["cmm_after_six"] = runtime_cmm()
    finally:
        pipeline.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", default=None)
    parser.add_argument("--ref", default=None, help="directory containing npy/ and golden1024/")
    parser.add_argument("--stage", required=True, choices=("dit-small", "text", "vae", "one-step", "six-steps"))
    parser.add_argument("--size", type=int, choices=(1024, 2048), default=1024)
    parser.add_argument("--out-dir", default="output")
    parser.add_argument("--metrics", default=None)
    args = parser.parse_args(argv)
    args.ref = Path(args.ref) if args.ref else ROOT / "ref"
    args.out_dir = Path(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dispatch = {
        "dit-small": dit_small,
        "text": text_check,
        "vae": vae_tile,
        "one-step": one_step,
        "six-steps": six_steps,
    }
    result = {"stage": args.stage, "size": args.size, "release": None}
    release = Release.find(args.release)
    result["release"] = str(release.root)
    t0 = timer()
    dispatch[args.stage](args, result)
    result["wall_seconds"] = timer() - t0
    from h3img.npu import Runtime

    if Runtime._instance is not None:
        Runtime.get().close()
    text = json.dumps(result, indent=1)
    print("RESULT", text, flush=True)
    if args.metrics:
        path = Path(args.metrics)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
