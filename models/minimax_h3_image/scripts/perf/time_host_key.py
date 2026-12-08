"""Time host-side BRUN launch preparation (process_io / gen_cache_key). No NPU."""

from __future__ import annotations

import argparse
import pickle
import time

import torch

from payload_io import ROOT, adaln_input, block_runtime_args, build_padded_rope, load_adaln, load_block

DEFAULT_USED = {1024: 1075, 2048: 4147}
DEFAULT_PADDED = {1024: 1280, 2048: 4608}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, choices=(1024, 2048), default=1024)
    p.add_argument("--core-num", type=int, default=4)
    p.add_argument("--repeat", type=int, default=20)
    args = p.parse_args()
    used = DEFAULT_USED[args.size]
    padded = DEFAULT_PADDED[args.size]

    import axnn.dsl as ax
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.ctx import ctx as dsl_ctx
    from sgl_kernel_axera.minimax_h3 import kernels as K

    ax.init(chip_num=1, core_num=args.core_num)
    builder = K.minimax_h3_dit_block_kernel
    builder.run_mode = ax.RunMode.BRUN
    builder.enable_cache = True

    acc = {"process_io": 0.0, "gen_key": 0.0, "calls": 0, "key": None}

    def noop(self, *launch_args, **launch_kwargs):
        t0 = time.perf_counter()
        self.process_io(*launch_args, **launch_kwargs)
        t1 = time.perf_counter()
        self._initialize_cache_metadata(using_compile_api=True)
        key = self.gen_cache_key()
        t2 = time.perf_counter()
        acc["process_io"] += t1 - t0
        acc["gen_key"] += t2 - t1
        acc["calls"] += 1
        acc["key"] = key
        return None

    KernelBuilder.infer_by_brun = noop

    ref = torch.load(ROOT / "ref" / f"{args.size}_block0.pt", map_location="cpu", weights_only=False)
    block = block_runtime_args(load_block(0))
    params = tuple(v.detach().cpu().to(torch.bfloat16).contiguous() for v in load_adaln()[0]["blocks"][0])
    x = torch.zeros((padded, 5376), dtype=torch.bfloat16)
    x[:used] = ref["x"][0].to(torch.bfloat16)
    combined = torch.zeros(padded, dtype=torch.int64)
    combined[:used] = ref["adaln_indices"]
    rope = build_padded_rope(ref, used, padded)
    temb = adaln_input(load_adaln()[0])

    def launch():
        return K.run_minimax_h3_dit_block(
            x, temb, combined,
            block["norm1_weight"], block["norm2_weight"], block["qkv_weight"],
            block["q_norm_weight"], block["k_norm_weight"], block["out_weight"],
            block["fc1_weight"], block["fc2_weight"],
            qkv_scale=block["qkv_scale"], qkv_scale2=block["qkv_scale2"],
            out_scale=block["out_scale"], out_scale2=block["out_scale2"],
            fc1_scale=block["fc1_scale"], fc1_scale2=block["fc1_scale2"],
            fc2_scale=block["fc2_scale"], fc2_scale2=block["fc2_scale2"],
            cu_seqlens=(0, used, padded), rope_cache=rope, adaln_params=params,
            core_num=args.core_num,
        )

    launch()
    print("BOARD_KEY", acc["key"])
    # Measure only the noop path (process_io + gen key) via repeated launches.
    acc["process_io"] = acc["gen_key"] = 0.0
    acc["calls"] = 0
    n = args.repeat
    t = time.perf_counter()
    for _ in range(n):
        launch()
    total = (time.perf_counter() - t) / n
    print(f"full_host_prep: {total*1e3:.3f} ms  (process_io {acc['process_io']/n*1e3:.3f} + gen_key {acc['gen_key']/n*1e3:.3f})")
    # Isolate the pickle/AST pieces.
    b = builder
    ast_bytes = sum(len(pickle.dumps(a, protocol=pickle.HIGHEST_PROTOCOL)) for a in b.cache_func_asts)
    print(f"kernel_asts={len(b.cache_func_asts)} total_ast_bytes={ast_bytes}")


if __name__ == "__main__":
    main()
