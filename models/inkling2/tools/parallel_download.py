#!/usr/bin/env python3
import concurrent.futures as cf, hashlib, json, os, subprocess, sys, time
URL = "https://hf-mirror.com/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors"
TOTAL = 19526019168
SHA = "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"
OUT = "/data/junda/work/qsmall/inkling/dl/model-00001-of-00001.safetensors"
CHUNK = 128 * 1024 * 1024
WORKERS = 128
parts = [(i, i*CHUNK, min(TOTAL, (i+1)*CHUNK)-1) for i in range((TOTAL+CHUNK-1)//CHUNK)]
D = "/data/junda/work/qsmall/inkling/dl/chunks"

def one(p):
    i, a, b = p
    path = f"{D}/{i:04d}"
    want = b-a+1
    for attempt in range(1, 21):
        if os.path.exists(path) and os.path.getsize(path) == want:
            return i, want, attempt-1
        cmd = ["curl", "-L", "--fail", "--connect-timeout", "20", "--speed-time", "45", "--speed-limit", "512",
               "-r", f"{a}-{b}", "-o", path, URL]
        t0=time.time()
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2400)
        except subprocess.TimeoutExpired:
            pass
        got = os.path.getsize(path) if os.path.exists(path) else 0
        print(f"chunk {i} attempt {attempt} got {got}/{want} in {time.time()-t0:.0f}s", flush=True)
        if got == want:
            return i, want, attempt
        time.sleep(min(60, 2*attempt))
    raise RuntimeError(f"chunk {i} failed")

t0=time.time()
with cf.ThreadPoolExecutor(max_workers=WORKERS) as ex:
    for i,w,a in ex.map(one, parts):
        pass
print(f"all chunks done in {time.time()-t0:.0f}s", flush=True)
# assemble
h=hashlib.sha256()
with open(OUT, "wb") as f:
    for i,a,b in parts:
        p=f"{D}/{i:04d}"
        with open(p,"rb") as g:
            while True:
                d=g.read(8*1024*1024)
                if not d: break
                f.write(d); h.update(d)
got=h.hexdigest()
print("sha256", got, "expected", SHA, flush=True)
if got != SHA:
    print("SHA MISMATCH", flush=True); sys.exit(2)
open(OUT+".verified","w").write(got+"\n")
print("DONE", flush=True)
