"""Download a LoRA with parallel HTTP ranges and verify its byte length."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import time
from pathlib import Path

import requests


CHUNK = 4 << 20


def remote_size(url: str) -> int:
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    length = response.headers.get("content-length")
    if length is None:
        raise RuntimeError(f"{url}: server did not report a content length")
    response.close()
    return int(length)


def fetch_range(url: str, start: int, stop: int, attempts: int = 8) -> bytes:
    headers = {"Range": f"bytes={start}-{stop - 1}"}
    last_error = None
    for attempt in range(attempts):
        try:
            response = requests.get(url, headers=headers, timeout=120)
            response.raise_for_status()
            if response.status_code != 206:
                raise RuntimeError(f"expected 206, got {response.status_code}")
            data = response.content
            if len(data) != stop - start:
                raise RuntimeError(
                    f"range {start}-{stop - 1}: got {len(data)} bytes"
                )
            return data
        except Exception as error:  # noqa: BLE001 - retry transport failures
            last_error = error
            time.sleep(min(2**attempt, 20))
    raise RuntimeError(f"range {start}-{stop - 1} failed: {last_error}")


def download(url: str, output: Path, expected: int | None = None, resume: bool = False) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    total = remote_size(url)
    if expected is not None and total != expected:
        raise ValueError(f"remote size {total} != expected {expected}")
    start = output.stat().st_size if resume and output.exists() else 0
    if start > total:
        raise ValueError(f"{output}: existing size {start} exceeds remote size {total}")
    if start == total:
        print(f"[download] complete {output} {total} bytes")
        return
    mode = "r+b" if start else "wb"
    with output.open(mode) as handle:
        handle.seek(start)
        handle.truncate(start)
        ranges = [(offset, min(offset + CHUNK, total)) for offset in range(start, total, CHUNK)]
        done = start
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(fetch_range, url, begin, end) for begin, end in ranges]
            for future, (begin, end) in zip(futures, ranges):
                data = future.result()
                if handle.tell() != begin:
                    raise RuntimeError(f"write order mismatch at {begin}")
                handle.write(data)
                done += len(data)
                if done % (64 << 20) < CHUNK or done == total:
                    print(f"[download] {done}/{total} ({100 * done / total:.1f}%)", flush=True)
        handle.flush()
        os.fsync(handle.fileno())
    if output.stat().st_size != total:
        raise RuntimeError(f"{output}: final size {output.stat().st_size} != {total}")
    print(f"[download] complete {output} {total} bytes")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("output")
    parser.add_argument("--expected", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    download(args.url, Path(args.output), args.expected, args.resume)


if __name__ == "__main__":
    main()
