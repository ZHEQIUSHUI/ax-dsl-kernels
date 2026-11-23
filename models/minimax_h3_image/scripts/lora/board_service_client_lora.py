#!/usr/bin/env python3
"""Tiny client for the LoRA service on .209 port 18501 (stdlib only)."""

from __future__ import annotations

import argparse
import json
import urllib.request


BASE = "http://10.126.35.209:18501"


def request(path: str, payload: dict | None = None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        BASE + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )
    with urllib.request.urlopen(req, timeout=900) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("health")
    sub.add_parser("list")
    preload = sub.add_parser("preload")
    preload.add_argument("--name", required=True)
    preload.add_argument("--scale", type=float, default=1.0)
    generate = sub.add_parser("generate")
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--size", type=int, default=1024)
    generate.add_argument("--steps", type=int, default=6)
    generate.add_argument("--blocks", type=int, default=50)
    generate.add_argument("--tag", required=True)
    generate.add_argument("--out", required=True)
    generate.add_argument("--loras", default="[]", help="JSON list of {name|path, scale}")
    generate.add_argument("--save-latents", action="store_true")
    args = parser.parse_args()

    if args.command == "health":
        result = request("/health")
    elif args.command == "list":
        result = request("/loras")
    elif args.command == "preload":
        result = request("/loras", {"loras": [{"name": args.name, "scale": args.scale}]})
    else:
        result = request(
            "/generate",
            {
                "prompt": args.prompt,
                "seed": args.seed,
                "size": args.size,
                "steps": args.steps,
                "blocks": args.blocks,
                "tag": args.tag,
                "out": args.out,
                "loras": json.loads(args.loras),
                "save_latents": args.save_latents,
            },
        )
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
