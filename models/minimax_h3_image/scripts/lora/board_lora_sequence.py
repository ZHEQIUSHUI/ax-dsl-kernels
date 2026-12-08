#!/usr/bin/env python3
"""Exercise dynamic LoRAs against one resident service process (stdlib only)."""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path


SHORT_PROMPT = (
    "A photograph of an orange tabby cat sitting on a wooden windowsill in soft "
    "afternoon light. Sunlight falls across its fur, and a green garden is visible "
    "through the window behind it. Shallow depth of field, natural colors, fine fur "
    "detail."
)
LONG_PROMPT_PATH = Path("/data/junda/work/qsmall/h3img/logs/service_c.json")


def request(base: str, path: str, payload: dict | None = None, timeout: float = 1800):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        base + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def case(
    tag: str,
    prompt: str,
    loras: list[dict],
    *,
    preload: bool = False,
    seed: int = 42,
    size: int = 1024,
):
    return {
        "tag": tag,
        "prompt": prompt,
        "loras": loras,
        "seed": seed,
        "size": size,
        "steps": 6,
        "blocks": 50,
        "preload": preload,
        "out": f"lora_{tag}.png",
        "save_latents": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://10.126.35.209:18501")
    parser.add_argument("--log-dir", default="logs")
    parser.add_argument("--output", default="logs/board_lora_sequence.json")
    parser.add_argument("--skip-long", action="store_true")
    args = parser.parse_args()
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    character = {
        "name": "h3_image_character_swap_diffusers_r16.safetensors",
        "scale": 1.0,
    }
    style = {
        "name": "minimax_h3_style_transfer_v1.0_r64.safetensors",
        "scale": 1.0,
    }
    mlp = {
        "name": "t8star_experimental_direct_mlp100_rank16.safetensors",
        "scale": 5.0,
    }
    long_prompt = json.loads(LONG_PROMPT_PATH.read_text())["prompt"]
    cases = [
        case("base_nolora", SHORT_PROMPT, []),
        case("character_r16_s1_first", SHORT_PROMPT, [character]),
        case("character_r16_s1_repeat", SHORT_PROMPT, [character]),
        case("character_r16_s05", SHORT_PROMPT, [{**character, "scale": 0.5}]),
        case("character_r16_s0", SHORT_PROMPT, [{**character, "scale": 0.0}]),
        case("style_r64_s1", SHORT_PROMPT, [style]),
        case(
            "character_plus_mlp5",
            SHORT_PROMPT,
            [character, mlp],
            preload=True,
        ),
        case("style_r64_s1_repeat", SHORT_PROMPT, [style]),
    ]
    if not args.skip_long:
        cases.append(case("character_r16_s1536", long_prompt, [character]))

    results = []
    started = time.time()
    for index, payload in enumerate(cases, 1):
        tag = payload["tag"]
        preload = payload.pop("preload", False)
        preload_row = None
        print(f"[{index}/{len(cases)}] {tag} start", flush=True)
        t0 = time.time()
        if preload:
            preload_t0 = time.time()
            preload_row = request(
                args.base,
                "/loras",
                {"loras": payload["loras"]},
            )
            preload_row["client_seconds"] = round(time.time() - preload_t0, 4)
            print(json.dumps({"preload": preload_row}, ensure_ascii=False), flush=True)
        record = request(args.base, "/generate", payload)
        record["client_seconds"] = round(time.time() - t0, 4)
        path = log_dir / f"req_lora_{tag}.json"
        path.write_text(json.dumps(record, indent=1, ensure_ascii=False))
        results.append(
            {
                "tag": tag,
                "client_seconds": record["client_seconds"],
                "seconds": record.get("seconds"),
                "cmm_kb": record.get("cmm_kb"),
                "preload": preload_row,
                "lora": record.get("lora"),
                "out": record.get("out"),
                "latents": record.get("latents"),
            }
        )
        print(
            json.dumps(results[-1], ensure_ascii=False),
            flush=True,
        )

    listing = request(args.base, "/loras")
    summary = {
        "started": started,
        "elapsed_seconds": round(time.time() - started, 3),
        "cases": results,
        "loras": listing,
    }
    Path(args.output).write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
