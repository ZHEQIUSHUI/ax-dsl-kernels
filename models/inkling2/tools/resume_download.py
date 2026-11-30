#!/usr/bin/env python3
"""Resume-capable chunked downloader for the Inkling-2-Mini safetensors.

Each attempt requests the remaining byte range and appends the response body to
the chunk file (curl -> stdout -> file opened in append mode), so a slow or
stalled connection never loses progress.  Finished chunks are reused.
"""
import concurrent.futures as cf, hashlib, os, subprocess, sys, time

URL = "https://hf-mirror.com/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors"
TOTAL = 19526019168
SHA = "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"
D = "/data/junda/work/qsmall/inkling/dl"
OUT = f"{D}/model-00001-of-00001.safetensors"
CHUNK = 128 * 1024 * 1024
WORKERS = int(os.environ.get("DL_WORKERS", "128"))

parts = [(i, i * CHUNK, min(TOTAL, (i + 1) * CHUNK) - 1) for i in range((TOTAL + CHUNK - 1) // CHUNK)]


def fetch_chunk(p, max_attempts=500):
    i, a, b = p
    want = b - a + 1
    path = f"{D}/chunks/{i:04d}"
    for attempt in range(1, max_attempts + 1):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have == want:
            return i, want, 0
        if have > want:
            with open(path, "r+b") as f:
                f.truncate(want)
            have = want
        start = a + have
        t0 = time.time()
        # --fail: reject non-2xx; -r: remaining byte range; body appended via stdout
        with open(path, "ab") as out:
            subprocess.run(
                ["curl", "-s", "-L", "--fail", "--connect-timeout", "20",
                 "--max-time", "900", "-r", f"{start}-{b}", URL],
                stdout=out, stderr=subprocess.DEVNULL,
            )
        got = os.path.getsize(path) if os.path.exists(path) else 0
        dt = max(time.time() - t0, 1e-6)
        rate = (got - have) / dt / 1024
        print(f"chunk {i:03d} a{attempt} {have}->{got}/{want} {rate:.0f}KB/s {dt:.0f}s", flush=True)
        if got == want:
            return i, want, attempt
        time.sleep(2)
    raise RuntimeError(f"chunk {i} failed after {max_attempts} attempts")


def main():
    t0 = time.time()
    def have(p):
        path = f"{D}/chunks/{p[0]:04d}"
        return os.path.getsize(path) if os.path.exists(path) else 0
    left = sum(1 for p in parts if have(p) != p[2] - p[1] + 1)
    print(f"chunks to fetch: {left}/{len(parts)}", flush=True)
    with cf.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(fetch_chunk, p) for p in parts]
        for f in cf.as_completed(futs):
            f.result()
    print(f"all chunks done in {time.time()-t0:.0f}s", flush=True)
    h = hashlib.sha256()
    with open(OUT, "wb") as f:
        for i, a, b in parts:
            with open(f"{D}/chunks/{i:04d}", "rb") as g:
                while True:
                    d = g.read(8 * 1024 * 1024)
                    if not d:
                        break
                    f.write(d)
                    h.update(d)
    got = h.hexdigest()
    print("sha256", got, "expected", SHA, flush=True)
    if got != SHA:
        print("SHA MISMATCH", flush=True)
        sys.exit(2)
    open(OUT + ".verified", "w").write(got + "\n")
    open("/data/junda/hf/Inkling-2-Mini/.done", "w").write(got + "\n")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
