"""Isolate 2-D vs 3-D select_scatter indexing in a four-core program."""
import numpy as np
import torch
import axnn.dsl as ax


@ax.builder(run_mode=ax.RunMode("PYRUN"), enable_cache=False)
def probe(out3, out2):
    core = ax.program_id(0)
    heads = 8
    rows = ax.dsl.from_numpy(np.arange(core * heads, (core + 1) * heads, dtype=np.int32))
    state = ax.dsl.full((heads, 4, 4), ax.fp32, fill_value=1.0)
    state = ax.dsl.add(state, ax.dsl.cast(rows.reshape(heads, 1, 1), dtype=ax.fp32), output_dtype=ax.fp32)
    flat3 = out3.reshape(out3.shape[0] * out3.shape[1] * out3.shape[2], 4, 4)
    ax.dsl.select_scatter(state, rows, dim=0, r=flat3)
    flat2 = out2.reshape(out2.shape[0] * out2.shape[1] * out2.shape[2], 16)
    ax.dsl.select_scatter(state.reshape(heads, 16), rows, dim=0, r=flat2)
    return out3, out2


ax.init(chip_num=1, core_num=4)
out3 = torch.zeros(2, 2, 32, 4, 4, dtype=torch.float32)
out2 = torch.zeros(2, 2, 32, 16, dtype=torch.float32)
probe[4, 4](out3, out2)
expect = (torch.arange(32, dtype=torch.float32) + 1).reshape(32, 1, 1).expand(32, 4, 4)
print("3d max abs err", (out3.reshape(-1, 4, 4)[:32] - expect).abs().max().item())
print("2d max abs err", (out2.reshape(-1, 16)[:32] - expect.reshape(32, 16)).abs().max().item())
print("3d row0", out3[0, 0, 0, 0, :].tolist(), "row8", out3[0, 0, 8, 0, :].tolist())
