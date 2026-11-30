"""Minimal AXModel with N runtime inputs, used to probe the runtime's per-task IO limit."""
import os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import axnn.dsl as ax
from sgl_kernel_axera.models.kernel import create_kernel

N = int(os.environ["PROBE_N"])
CORES = int(os.environ.get("PROBE_CORES", "1"))
OUT = os.path.abspath(os.environ.get("PROBE_OUT", "io_probe"))

def probe(out, **ins):
    y = ax.dsl.load(ins["w0"])
    for i in range(1, N):
        y = ax.dsl.add(y, ax.dsl.load(ins[f"w{i}"]), output_dtype=ax.fp32)
    ax.dsl.store(y, r=out)
    return out

def main():
    os.makedirs(OUT, exist_ok=True)
    w = {f"w{i}": __import__("torch").zeros((2304,), dtype=__import__("torch").float32) for i in range(N)}
    o = __import__("torch").zeros((2304,), dtype=__import__("torch").float32)
    ax.init(chip_num=1, core_num=1)
    k = create_kernel(probe, w, run_mode=ax.RunMode.CRUN, enable_cache=False,
                      dump_path=os.path.join(OUT, f"build{N}"))
    p = k[CORES].compile(o, **w)
    dst = os.path.join(OUT, f"probe_n{N}_c{CORES}.axmodel")
    import shutil; shutil.copy(p, dst)
    print("wrote", dst, os.path.getsize(dst), "inputs", k.io_info().pInputs[0].pName if False else N, flush=True)

if __name__ == "__main__":
    main()
