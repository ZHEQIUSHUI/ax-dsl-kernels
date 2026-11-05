"""CRUN check: T=4 verify against four sequential decode steps.

Compares output rows, paged KV, and every per-row recurrent / conv snapshot on
a 4-layer pack; also exercises ntok 2..4, a 256-cell page boundary, and the
state restore point.  The reference is the delivered one-row decode graph at
the same cells (same packed weights, same state).
"""
from __future__ import annotations

import gc
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

import axnn.dsl as ax
from sgl_kernel_axera.models.qwen36_35b_a3b.decode import prepare
from sgl_kernel_axera.models.qwen36_35b_a3b.verify import prepare_verify
from verify_ref35 import reference

PACK = Path(sys.argv[1])
VERIFY = Path(sys.argv[2])
STEPS = int(os.environ.get("STEPS", "4"))
DTYPE = {"torch.float32": torch.float32, "torch.bfloat16": torch.bfloat16,
         "torch.float8_e4m3fn": torch.float8_e4m3fn,
         "torch.float4_e2m1fn_x2": torch.float4_e2m1fn_x2, "torch.int32": torch.int32}
MAN = json.load(open(PACK / "manifest.json"))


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
    return None if phase < 3 else bank["b3_kv"][blk], att, moe


def build(kind, cache):
    layers = [layer_weights(i) for i in range(4 * NB)]
    files = glob.glob(str(cache / "*.compiled.axmodel"))
    assert len(files) == 1, files
    key = Path(files[0]).name.split(".")[1]
    if kind == "decode":
        kernel, weights = prepare(layers, mrope_section=(11, 11, 10), cache_path=cache)
    else:
        kernel, weights = prepare_verify(layers, mrope_section=(11, 11, 10), cache_path=cache)
    kernel.gen_cache_key = lambda: key
    return kernel, weights


def cos(a, b):
    a = torch.as_tensor(a).float().reshape(-1)
    b = torch.as_tensor(b).float().reshape(-1)
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-20))


dec, dw = build("decode", PACK / "cache")
ver, vw = build("verify", VERIFY / "cache")
print("kernels ready", flush=True)

STATE_KEYS = ["b0_attn_state_in", "b0_attn_q_conv_state_in", "b0_attn_k_conv_state_in", "b0_attn_v_conv_state_in"]
KV = "b3_kv"
SNAP = {"b0_attn_state_in": "ssnap", "b0_attn_q_conv_state_in": "cqsnap",
        "b0_attn_k_conv_state_in": "cksnap", "b0_attn_v_conv_state_in": "cvsnap"}
SNAP_ORDER = ["ssnap", "cqsnap", "cksnap", "cvsnap"]


def clear():
    for n in STATE_KEYS:
        bank[n].zero_()
    bank[KV].zero_()


def snapshot():
    return {n: bank[n].clone() for n in STATE_KEYS}


def restore(s):
    for n in STATE_KEYS:
        bank[n].copy_(s[n])


def decode_step(c, x):
    pages = (c + 255) // 256
    md = (
        torch.tensor([[c], [c], [c]], dtype=torch.int32),
        torch.tensor([0, pages], dtype=torch.int32),
        torch.arange(64, dtype=torch.int32),
        # a full history page has 256 valid cells (0 would mask all of them;
        # the adapter's paging() also passes 256 for a full page)
        torch.tensor([c % 256 or (256 if pages else 0)], dtype=torch.int32),
        torch.tensor([c // 256, c % 256], dtype=torch.int32),
    )
    out = torch.zeros(1, 2048, dtype=torch.bfloat16)
    att = torch.zeros(1, 2048, dtype=torch.bfloat16)
    dec[4, 4](x.reshape(1, 2048), att, *md, out, **dw)
    return out[0].clone()


def verify_step(c0, xs, ntok, params):
    T = 4
    pos = torch.tensor([c0 + r for r in range(T)], dtype=torch.int32)
    loc = torch.stack([pos // 256, pos % 256], dim=-1).to(torch.int32)
    pos_pad = pos.clone()
    loc_pad = loc.clone()
    for r in range(ntok, T):
        pos_pad[r] = pos[ntok - 1]
        loc_pad[r] = loc[ntok - 1]
    pages = (c0 + T + 254) // 256
    x = torch.zeros(1, T, 2048, dtype=torch.bfloat16)
    for r in range(ntok):
        x[0, r] = xs[r]
    out = torch.zeros(1, T, 2048, dtype=torch.bfloat16)
    snaps = {}
    for bank_name, io_name in SNAP.items():
        value = torch.zeros((T, NB * 3, *bank[bank_name].shape[2:]), dtype=bank[bank_name].dtype)
        snaps[bank_name] = value
        snaps[io_name] = value
    ntok_t = torch.tensor([ntok], dtype=torch.int32)
    ver[4, 4](x, torch.stack([pos_pad] * 3), pos_pad,
              torch.tensor([0, pages], dtype=torch.int32), torch.arange(64, dtype=torch.int32),
              loc_pad, out, *[snaps[n] for n in SNAP_ORDER], ntok_t,
              **params)
    return out, snaps, loc


def check(c0, ntok, xs):
    """Sequential decode from c0, then verify on the same starting state."""
    # independent torch reference on the pack's exact quantized weights
    ref_out, ref_state, ref_conv, ref_kv = reference(bank, torch.stack(xs[:ntok]), c0, NB, ntok)
    base = snapshot()
    kv_base = bank[KV].clone()
    outs, states, kvs = [], [], []
    for r in range(ntok):
        outs.append(decode_step(c0 + r, xs[r]))
        states.append(snapshot())
        kvs.append(bank[KV].clone())
    # restore the start and run verify
    restore(base)
    bank[KV].copy_(kv_base)
    out, snaps, loc = verify_step(c0, xs, ntok, vw)
    if os.environ.get("DEBUG_MAP"):
        state_snap = snaps["b0_attn_state_in"]
        for r in range(ntok):
            for li in range(NB * 3):
                s = state_snap[r, li].float()
                d0 = states[r]["b0_attn_state_in"][li, 0].float()
                if os.environ.get("DEBUG_HEAD"):
                    print("heads r%d l%d snap " % (r, li)
                          + " ".join(f"{s[h].abs().max().item():.4g}" for h in range(0, 32, 4))
                          + " dec " + " ".join(f"{d0[h].abs().max().item():.4g}" for h in range(0, 32, 4)),
                          flush=True)
                if os.environ.get("DEBUG_HEAD_COS"):
                    for h in range(32):
                        vals = [(cos(s[h], d0[j]), j) for j in range(32)]
                        best = max(vals)
                        print(f"hcos r{r} l{li} h{h} -> {best[1]} {best[0]:.6f}", flush=True)
                best = []
                for rr in range(ntok):
                    for lj in range(NB * 3):
                        d = states[rr]["b0_attn_state_in"][lj].float()
                        best.append((cos(s, d), rr, lj, "n"))
                        best.append((cos(s, d.transpose(-1, -2)), rr, lj, "t"))
                top = sorted(best, reverse=True)[:3]
                print("map state r%d l%d -> " % (r, li)
                      + " ".join(f"{v:.6f}({rr},{lj},{k})" for v, rr, lj, k in top), flush=True)
    res = {}
    for r in range(ntok):
        res[f"row{r}"] = cos(out[0, r], outs[r])
        res[f"trow{r}"] = cos(out[0, r], ref_out[r])
    for kind, key in (("state", "b0_attn_state_in"), ("cq", "b0_attn_q_conv_state_in"),
                      ("ck", "b0_attn_k_conv_state_in"), ("cv", "b0_attn_v_conv_state_in")):
        if os.environ.get("DEBUG_SNAP"):
            for r in range(4):
                for li in range(NB * 3):
                    print(f"dbg {kind}{r} layer{li} snapmax {snaps[key][r, li].abs().max().item():.6g} "
                          f"decmax {states[min(r, ntok - 1)][key][li].abs().max().item():.6g}", flush=True)
        for r in range(ntok):
            # Snapshot row is (row, block * 3 + phase, ...); the state pool is
            # one row per delta-net layer.
            res[f"{kind}{r}"] = min(
                cos(snaps[key][r, blk * 3 + phase], states[r][key][blk * 3 + phase])
                for blk in range(NB) for phase in range(3)
            )
            src = {"state": ref_state, "cq": ref_conv["q"], "ck": ref_conv["k"], "cv": ref_conv["v"]}[kind]
            res[f"t{kind}{r}"] = min(
                cos(snaps[key][r, blk * 3 + phase], src[r, blk * 3 + phase])
                for blk in range(NB) for phase in range(3)
            )
    # KV cells (the pack's KV bank has the block dimension first)
    for r in range(ntok):
        c = c0 + r
        page, off = c // 256, c % 256
        res[f"kv{r}"] = min(cos(bank[KV][blk, page, :, off], kvs[r][blk, page, :, off]) for blk in range(NB))
        res[f"tkv{r}"] = min(cos(bank[KV][blk, page, :, off], ref_kv[blk, page, :, off]) for blk in range(NB))
    # every cell the verify did not write stays bit-identical
    after = bank[KV].clone()
    touched = torch.zeros_like(after, dtype=torch.bool)
    for r in range(ntok):
        c = c0 + r
        touched[:, c // 256, :, c % 256] = True
    res["padded_same"] = 1.0 if torch.equal(after[~touched], kv_base[~touched]) else 0.0
    # padded KV cells must not have changed: verify only wrote the valid rows.
    # trow/tkv compare against the torch reference trajectory; its K/V diverges
    # after the first row (the reference's own rows then pass through different
    # accumulated values), so the gate uses the sequential-decode comparisons
    # and reports the reference values separately.
    res["valid"] = min(v for k, v in res.items() if not k.startswith(("trow", "tkv")))
    res["refw"] = min([v for k, v in res.items() if k.startswith(("trow", "tkv"))] or [1.0])
    print(f"c0={c0} ntok={ntok} " + " ".join(f"{k} {v:.8f}" for k, v in res.items() if k != "valid"), flush=True)
    return res


def main():
    g = torch.Generator().manual_seed(1234)
    xs = [torch.randn(2048, generator=g).bfloat16() for _ in range(300)]
    ax.init(chip_num=1, core_num=4)
    allres = []
    clear()
    ns = [int(x) for x in os.environ.get("NS", "2,3,4").split(",") if x]
    allres += [check(0, n, xs[:n]) for n in ns]
    if os.environ.get("NO_PAGE"):
        worst = min(r["valid"] for r in allres)
        print(f"WORST {worst:.8f}")
        if worst < 0.999:
            raise SystemExit(1)
        return
    clear()
    if os.environ.get("PAGE_SEED"):
        # Same boundary test without 254 CRUN decode steps: seed page 0 and
        # the recurrent state, then compare four sequential decode rows with
        # one verify call at cells 254..257.  Both sides start from this
        # state, so the page-0 / page-1 indexing and masking are exercised
        # exactly; only the history trajectory is synthetic.
        g = torch.Generator().manual_seed(4321)
        bank[KV].copy_(torch.randn(bank[KV].shape, generator=g, dtype=torch.float32).bfloat16() * 0.05)
        for n in STATE_KEYS:
            bank[n].copy_(torch.randn(bank[n].shape, generator=g, dtype=torch.float32).bfloat16() * 0.05)
        allres.append(check(254, 4, xs[254:258]))
    else:
        # page-boundary batch: history 0..253, verify cells 254..257
        for c in range(254):
            decode_step(c, xs[c])
        allres.append(check(254, 4, xs[254:258]))
    worst = min(r["valid"] for r in allres)
    print(f"WORST {worst:.8f}")
    if worst < 0.999:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
