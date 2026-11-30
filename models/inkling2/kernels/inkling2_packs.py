"""Inkling-2-Mini weight packs: one runtime IO for many layer banks.

The AX8860 runtime accepts at most ~512 inputs per task and the merged 48-slot
graphs need 936 separate layer tensors.  This module concatenates them into a
small number of flat banks (dense code/scale banks per matrix kind, expert
codes/scales one layer per pack, one f32 misc bank per model, one bf16 router
bank, and the head/global tensors).  The kernel slices a bank before
``ax.dsl.load``; the host fills the same layout from the GGUF tensors.

`members` is the pack layout in manifest form: for every per-layer tensor the
pack it lives in, the byte offset, its size and its kernel shape.  The host
assembles packs from its existing per-weight conversions, so the numerics are
identical to the unpacked bank build.
"""
from __future__ import annotations

from collections import OrderedDict

import torch

DENSE = ("wq", "wk", "wv", "wo", "attn_gate")
EXPERTS = ("wup", "wdn")
BF16_MISC = ("rel_linear", "rel_proj", "sink_proj", "msg_down", "msg_forget", "msg_gain")
# Expert banks: one layer per pack.  A pack member's offset is kept in bits; once it passes 2**32 bits (512 MiB)
# a dynamically indexed gather from that member reads a wrapped address (AX8860 CModel assert final_addr >= 0;
# board: NaN from the third layer of a four-layer group on).  Offset-0 members are safe.
import os as _os
GROUP = int(_os.environ.get("INK_PACK_GROUP", "1"))
# misc / misc_bf16 members start on ALIGN-byte boundaries (bring-up: unaligned f32 members are a suspect)
ALIGN = int(_os.environ.get("INK_PACK_ALIGN", "64"))
LAYERS = 24

# filled by build_packs: {layer: {key: (pack, offset_elems, numel, shape)}}
LAYOUT = {}
# manifest-ready member list and pack sizes, also filled by build_packs
MEMBERS = []
PACK_BYTES = OrderedDict()


def _flat(t):
    return t.reshape(-1)


def _add_member(members, packs, pack, name, t, offset, layer):
    n = int(t.numel() * t.element_size())
    members.append({"name": name, "pack": pack, "param": name, "kind": "",
                    "layer": int(layer), "offset": int(offset), "bytes": n,
                    "shape": [int(x) for x in t.shape]})
    return n


def build_packs(g):
    """Return OrderedDict(name -> stacked torch bank) and fill LAYOUT/MEMBERS."""
    from crun_inkling2_full_decode import build_weights

    global LAYOUT, MEMBERS, PACK_BYTES
    per = [build_weights(g, u) for u in range(LAYERS)]
    packs = OrderedDict()
    members = []
    layout = {u: {} for u in range(LAYERS)}

    def add_stack(pack_name, key, us, ts):
        """Stack equal-shaped per-layer tensors on a new leading axis."""
        assert all(tuple(t.shape) == tuple(ts[0].shape) for t in ts), (pack_name, [t.shape for t in ts])
        # a one-member pack is the tensor itself (the kernel gets it as its own IO, no slice/reshape view:
        # dynamic gathers through a sliced+reshaped pack view compute wrong DDR addresses)
        packs[pack_name] = ts[0].contiguous() if len(ts) == 1 else torch.stack([t.contiguous() for t in ts], dim=0)
        per_bytes = int(ts[0].numel() * ts[0].element_size())
        for i, (u, t) in enumerate(zip(us, ts)):
            _add_member(members, packs, pack_name, f"l{u}_{key}", t, i * per_bytes, u)
            layout[u][key] = (pack_name, None if len(ts) == 1 else i, tuple(t.shape), t.dtype == torch.float4_e2m1fn_x2)

    # dense code/scale banks: all 24 layers in one bank per matrix kind
    for key in DENSE:
        for suffix in ("", "_s"):
            k = key + suffix
            add_stack(k, k, list(range(LAYERS)), [per[u][k] for u in range(LAYERS)])

    # expert code/scale banks, GROUP layers per pack (see GROUP)
    for key in EXPERTS:
        for suffix in ("", "_s"):
            k = key + suffix
            for grp in range((LAYERS + GROUP - 1) // GROUP):
                us = list(range(grp * GROUP, min(LAYERS, (grp + 1) * GROUP)))
                add_stack(f"{k}{grp}", k, us, [per[u][k] for u in us])

    # bf16 router bank (one tensor per layer)
    add_stack("router_w", "router_w", list(range(LAYERS)), [per[u]["router_w"] for u in range(LAYERS)])

    # Large F32 tensors that the kernel immediately casts to BF16 at a _bf_linear boundary are
    # stored in their consumed dtype.  This is value-identical to the old runtime cast and halves
    # their per-token stream (262 MB/token less for the 48-application decode loop).
    taken = set(DENSE) | {k + "_s" for k in DENSE} | set(EXPERTS) | {k + "_s" for k in EXPERTS} | {"router_w"}
    parts, off = [], 0
    bf16_parts, bf16_off = [], 0
    for u in range(LAYERS):
        for key, t in per[u].items():
            if key in taken:
                continue
            assert t.dtype == torch.float32, (u, key, t.dtype)
            if key in BF16_MISC:
                flat = t.bfloat16().contiguous().reshape(-1)
                pad = (-bf16_off) % ALIGN
                if pad:
                    bf16_parts.append(torch.zeros(pad // 2, dtype=torch.bfloat16))
                    bf16_off += pad
                bf16_parts.append(flat)
                layout[u][key] = ("misc_bf16", bf16_off // 2, tuple(t.shape), False)
                _add_member(members, packs, "misc_bf16", f"l{u}_{key}", flat, bf16_off, u)
                bf16_off += int(flat.numel() * flat.element_size())
                continue
            flat = t.reshape(-1)
            pad = (-off) % ALIGN
            if pad:
                parts.append(torch.zeros(pad // 4, dtype=torch.float32))
                off += pad
            parts.append(flat)
            layout[u][key] = ("misc", off // 4, tuple(t.shape), False)
            _add_member(members, packs, "misc", f"l{u}_{key}", t, off, u)
            off += int(t.numel() * t.element_size())
    packs["misc"] = torch.cat(parts) if parts else torch.zeros(0, dtype=torch.float32)
    packs["misc_bf16"] = torch.cat(bf16_parts) if bf16_parts else torch.zeros(0, dtype=torch.bfloat16)
    del parts
    del bf16_parts

    # global tensors, one pack each (the head stays separate from the layer banks)
    globals_ = OrderedDict()
    globals_["message_input_q"] = g.dense("message_input_q.weight").float().contiguous()
    globals_["attn_res_final_q"] = g.dense("attn_res_final_q.weight").float().contiguous()
    globals_["output_norm"] = g.dense("output_norm.weight").float().contiguous()
    hw, hs, hs2 = g.quantized("output.weight")
    globals_["head_w"], globals_["head_s"], globals_["head_s2"] = hw, hs, hs2
    for name, t in globals_.items():
        packs[name] = t.contiguous()
        _add_member(members, packs, name, name, t, 0, -1)

    # hand the layout to the kernel's bank() through a module global
    LAYOUT = layout
    MEMBERS = members
    PACK_BYTES = OrderedDict((k, int(v.numel() * v.element_size())) for k, v in packs.items())
    del per
    return packs


def bank_from_packs(packs, u):
    """Per-layer weight dict, sliced from the flat packs (slices stay views)."""
    lay = LAYOUT.get(u)
    if not lay:
        raise RuntimeError("inkling2 packs: layout missing for layer %d" % u)
    out = {}
    for key, (pack, off, shape, packed) in lay.items():
        t = packs[pack]
        if pack in ("misc", "misc_bf16"):
            n = 1
            for d in shape:
                n *= d
            out[key] = t[off:off + n].reshape(*shape)
        else:
            # DSL tensors of a packed 4-bit dtype carry the logical K (2 codes per stored element)
            logical = list(shape)
            if packed:
                logical[-1] *= 2
            out[key] = t if off is None else t[off:off + 1].reshape(*logical)
    return out


def has_packs(weights):
    return "misc" in weights and "wq" in weights
