"""Compile the T=4 verify graph from an existing sgl35 bank pack."""
import gc, glob, json, os, shutil, sys
from pathlib import Path

import numpy as np
import torch
import axnn.dsl as ax
from axnn.dsl import builder_ as B
from sgl_kernel_axera.models.qwen36_35b_a3b.verify import prepare_verify, prepare_verify_fast

PACK, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
MAN = json.load(open(PACK / "manifest.json"))
DTYPE = {"torch.float32": torch.float32, "torch.bfloat16": torch.bfloat16,
         "torch.float8_e4m3fn": torch.float8_e4m3fn,
         "torch.float4_e2m1fn_x2": torch.float4_e2m1fn_x2, "torch.int32": torch.int32}

class Compiled(Exception):
    pass

for cls in [c for c in vars(B).values() if isinstance(c, type) and hasattr(c, "simulate_for_1_chip")]:
    setattr(cls, "simulate_for_1_chip", lambda self, *a, **k: (_ for _ in ()).throw(Compiled()))

def load(name):
    item = MAN[name]
    if item["state"]:
        return torch.zeros(item["shape"], dtype=DTYPE[item["dtype"]])
    raw = np.memmap(PACK / f"{name}.bin", dtype=np.uint8, mode="r")
    return torch.from_numpy(np.array(raw)).view(DTYPE[item["dtype"]]).reshape(item["shape"])

bank = {n: load(n) for n in MAN}
NB = MAN["b0_attn_input_norm_w"]["shape"][0]
state_names = ("state", "q_conv_state", "k_conv_state", "v_conv_state")
state_bank_names = {f"{n}_in" for n in state_names}
moe_names = sorted(n[len("b0_moe_"):] for n in MAN if n.startswith("b0_moe_"))
attn_names = sorted(n[len("b0_attn_"):] for n in MAN if n.startswith("b0_attn_"))
gqa_names = sorted(n[len("b3_attn_"):] for n in MAN if n.startswith("b3_attn_"))

def layer_weights(il):
    phase, blk = il % 4, il // 4
    p = f"b{phase}_attn_"
    att = {}
    for name in (gqa_names if phase == 3 else attn_names):
        if name in state_bank_names or name == "cos_sin_cache":
            continue
        att[name] = bank[p + name][blk]
    if phase < 3:
        ord_il = blk * 3 + phase
        for name in "qkvzabo":
            att[f"w_{name}_scale2"] = att[f"w_{name}_scale2"][:1]
        for name in state_names:
            value = bank["b0_attn_" + name + "_in"][ord_il]
            att[name + "_in"] = value
            att[name + "_out"] = value
        att["w_pre"] = None
    else:
        att["cos_sin_cache"] = bank["b3_attn_cos_sin_cache"][0]
        att["cos"] = None
        att["sin"] = None
        att["partial_rotary_factor"] = 0.25
        for name in ("q", "k", "v", "o"):
            att[f"w_scale2_{name}"] = att[f"w_scale2_{name}"][:1]
            att[f"w_zeropoint_{name}"] = att[f"w_zeropoint_{name}"][:1]
    pm = f"b{phase}_moe_"
    moe = {}
    for name in moe_names:
        moe[name] = bank[pm + name][blk]
    for name in ("gate", "up"):
        for prefix in ("w_", "w_scale_", "w_scale2_"):
            moe[prefix + name] = moe[prefix + "gate"]
    for name in ("route", "shared_expert_mlp_gate", "shared_expert_mlp_up", "shared_expert_mlp_down"):
        moe["w_scale2_" + name] = moe["w_scale2_" + name][:1]
    moe.update(top_k=8, num_experts=256, norm_topk_prob=True, fused_gate_up=True, add_residual=True)
    return None if phase < 3 else bank[f"b3_kv{blk}"], att, moe

NLAYERS = int(os.environ.get("NLAYERS", 4 * NB))
layers = [layer_weights(i % (4 * NB)) for i in range(NLAYERS)]
kvp = torch.stack([kv for kv, _, _ in layers if kv is not None])
j = 0
for i in range(len(layers)):
    if layers[i][0] is not None:
        layers[i] = (kvp[j], layers[i][1], layers[i][2])
        j += 1
ax.init(chip_num=1, core_num=4)
prepare = prepare_verify_fast if os.environ.get("VERIFY_FAST") else prepare_verify
kernel, weights = prepare(layers, mrope_section=(11, 11, 10), cache_path=OUT / "cache")
if os.environ.get("VERIFY_ROUTE"):
    weights["route_debug"] = torch.zeros((NLAYERS * 4, 8), dtype=torch.int32)
del layers, bank
gc.collect()

T = 4
x = torch.zeros(1, T, 2048, dtype=torch.bfloat16)
positions = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
position_ids = torch.stack([positions] * 3)
indptr = torch.tensor([0, 1], dtype=torch.int32)
indices = torch.arange(MAN["b3_kv0"]["shape"][0], dtype=torch.int32)
loc = torch.tensor([[0, 1], [0, 2], [0, 3], [0, 4]], dtype=torch.int32)
out = torch.zeros(1, T, 2048, dtype=torch.bfloat16)
# Per-row rank-1 deltas: u / k for every value head, g per head.  Two sets so
# the prologue can read the previous round while the current rows write.
du = torch.zeros(T, NB * 3, 32, 128, dtype=torch.float32)
dk = torch.zeros(T, NB * 3, 32, 128, dtype=torch.bfloat16)
dg = torch.zeros(T, NB * 3, 32, dtype=torch.float32)
pu = torch.zeros(T, NB * 3, 32, 128, dtype=torch.float32)
pk = torch.zeros(T, NB * 3, 32, 128, dtype=torch.bfloat16)
pg = torch.zeros(T, NB * 3, 32, dtype=torch.float32)
nprev = torch.tensor([0], dtype=torch.int32)
cq = torch.zeros(T, NB * 3, 3, 2048, dtype=torch.bfloat16)
ck = torch.zeros_like(cq)
cv = torch.zeros(T, NB * 3, 3, 4096, dtype=torch.bfloat16)
ntok = torch.tensor([T], dtype=torch.int32)
try:
    if os.environ.get("VERIFY_FAST"):
        kernel[4, 4](x, position_ids, positions, indptr, indices, loc, out,
                     du, dk, dg, cq, ck, cv, ntok, **weights)
    else:
        kernel[4, 4](x, position_ids, positions, indptr, indices, loc, out,
                     du, dk, dg, pu, pk, pg, nprev, cq, ck, cv, ntok, **weights)
except Compiled:
    pass
if os.environ.get("PRINT_DESC"):
    c = B.ctx.sub_ctxs[B.ctx.chip_id][-1]
    print("DESC IN", len(c.input_names))
    for name in c.input_names:
        t = c.tensors[name]
        print(" IN", name, t.nbytes, tuple(t.shape))
    print("DESC OUT", [(name, c.tensors[name].nbytes, tuple(c.tensors[name].shape)) for name in c.output_names])
files = glob.glob(str(OUT / "cache" / "**" / "*.compiled.axmodel"), recursive=True)
assert len(files) == 1, files
shutil.copy(files[0], OUT / "qwen35_verify_t4.axmodel")
print("compiled", files[0], os.path.getsize(files[0]))
