"""Tiny HTTP client for the resident .209 image service."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request


def request(url: str, payload: dict | None = None, timeout: float = 900.0):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="10.126.35.209")
    parser.add_argument("--port", type=int, default=18500)
    parser.add_argument("command", choices=("health", "generate"))
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--out", default=None)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--blocks", type=int, default=50)
    parser.add_argument("--save-embeds", action="store_true")
    parser.add_argument("--save-latents", action="store_true")
    parser.add_argument("--timeout", type=float, default=1800.0)
    args = parser.parse_args()
    base = f"http://{args.host}:{args.port}"
    try:
        if args.command == "health":
            result = request(base + "/health", timeout=10)
        else:
            if not args.prompt:
                raise SystemExit("--prompt is required for generate")
            payload = {
                "prompt": args.prompt,
                "seed": args.seed,
                "size": args.size,
                "steps": args.steps,
                "blocks": args.blocks,
                "save_embeds": bool(args.save_embeds),
                "save_latents": bool(args.save_latents),
            }
            if args.out:
                payload["out"] = args.out
            if args.tag:
                payload["tag"] = args.tag
            result = request(base + "/generate", payload, timeout=args.timeout)
        print(json.dumps(result, ensure_ascii=False, indent=1))
    except urllib.error.URLError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
