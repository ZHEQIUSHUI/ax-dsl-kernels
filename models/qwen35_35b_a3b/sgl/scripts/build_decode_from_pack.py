"""Compile the plain T=1 decode graph from an existing sgl35 bank pack."""
import gc, glob, json, os, shutil, sys
from pathlib import Path

import numpy as np
import torch
import axnn.dsl as ax
from axnn.dsl import builder_ as B
from sgl_kernel_axera.models.qwen36_35b_a3b.decode_split import prepare_split

import board_io

PACK, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
MAN = json.load(open(PACK / "manifest.json"))
# The three release decode buckets differ only in their KV page count.  KV and
# the RoPE cache are runtime state: their contents do not affect compilation, so
# a larger bucket allocates zeros of the release shape instead of reading the
# 64-page pack.
PAGES = int(os.environ.get("PAGES", "64"))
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
if PAGES != MAN["b3_kv0"]["shape"][0]:
    for n in list(bank):
        if n.startswith("b3_kv"):
            bank[n] = torch.zeros((PAGES, *MAN[n]["shape"][1:]), dtype=DTYPE[MAN[n]["dtype"]])
        elif n == "b3_attn_cos_sin_cache":
            bank[n] = torch.zeros((MAN[n]["shape"][0], PAGES * 256, MAN[n]["shape"][2]),
                                  dtype=DTYPE[MAN[n]["dtype"]])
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
prepare = prepare_split
kernel, weights = prepare(layers, mrope_section=(11, 11, 10), cache_path=OUT / "cache")
del layers, bank
gc.collect()

x = torch.zeros(1, 2048, dtype=torch.bfloat16)
attention = torch.zeros_like(x)
positions = torch.tensor([PAGES * 256 - 1], dtype=torch.int32)
position_ids = torch.stack([positions] * 3)
indptr = torch.tensor([0, 1], dtype=torch.int32)
indices = torch.arange(PAGES, dtype=torch.int32)
last_page_len = torch.tensor([256], dtype=torch.int32)
cache_location = torch.tensor([PAGES - 1, 255], dtype=torch.int32)
out = torch.zeros_like(x)
# The merged output head's weights are ordinary runtime inputs; the build only
# needs their shapes. The host binds the same quantized buffers as lm_head.
V = int(os.environ.get("HEAD_V", "248320"))
HK = 2048
MERGE_HEAD = os.environ.get("DEC35A_HEAD", "1") not in ("", "0")
head_on = torch.zeros(1, dtype=torch.int32)
norm_w = torch.zeros(HK, dtype=torch.float32)
w_lm = torch.zeros((V, HK // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
s_lm = torch.zeros((V, HK // 32), dtype=torch.uint8).view(torch.float8_e8m0fnu)
ids = torch.zeros(1, dtype=torch.int32)
top_logits = torch.zeros(1, dtype=torch.float32)
logits = torch.zeros((1, V), dtype=torch.float32)
head_args = dict(head_on=head_on, norm_w=norm_w, w_lm=w_lm, s_lm=s_lm, ids=ids, top_logits=top_logits,
                 logits=logits) if MERGE_HEAD else {}
try:
    kernel[4, 4](x, attention, position_ids, indptr, indices, last_page_len, cache_location, out,
                 **head_args, **weights)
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
dst = OUT / "qwen35_decode_t1.axmodel"
shutil.copy(files[0], dst)
print("fixed:", board_io.fix(str(dst)), flush=True)
print("compiled", files[0], os.path.getsize(files[0]))
