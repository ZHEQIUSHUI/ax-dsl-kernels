"""Six-application probe of the merged decode graph."""
from __future__ import annotations
import axnn.dsl as ax
from inkling2_layer import H, HD, _decode_layer_core, _hist_from_tensor
from inkling2_decode_model import MODULES, SLOTS, LOCAL_SLOTS, GLOBAL_SLOTS, LOCAL_INDEX, GLOBAL_INDEX, FULL

def inkling2_decode_probe6(
    hidden, pos, rel_idx_l, mask_l, keys_l, values_l, keys_g, values_g,
    kconv, vconv, paconv, pmconv, apps_out, app0_out,
    **weights,
):
    x = ax.dsl.load(hidden); p = ax.dsl.load(pos).reshape(1)
    rb_l = ax.dsl.load(rel_idx_l); mk_l = ax.dsl.load(mask_l)
    klb, vlb = ax.dsl.load(keys_l), ax.dsl.load(values_l)
    kgb, vgb = ax.dsl.load(keys_g), ax.dsl.load(values_g)
    kcb, vcb = ax.dsl.load(kconv), ax.dsl.load(vconv)
    pcb, pmcb = ax.dsl.load(paconv), ax.dsl.load(pmconv)
    def bank(u):
        pre = f"l{u}_"
        return {k[len(pre):]: v for k, v in weights.items() if k.startswith(pre)}
    banks = {u: bank(u) for u in range(6)}
    zero_msg = ax.dsl.zeros((1, 4, H), ax.bf16)
    dummy_blocks = ax.dsl.zeros((1, H), ax.bf16)
    blocks, nblocks = dummy_blocks, 0
    for i in range(6):
        u, slot, full = MODULES[i], SLOTS[i], MODULES[i] in FULL
        if full:
            gi = GLOBAL_INDEX[slot]
            kh = kgb[gi:gi + 1].reshape(kgb.shape[1], kgb.shape[2], HD)
            vh = vgb[gi:gi + 1].reshape(vgb.shape[1], vgb.shape[2], HD)
        else:
            li = LOCAL_INDEX[slot]
            kh = klb[li:li + 1].reshape(klb.shape[1], klb.shape[2], HD)
            vh = vlb[li:li + 1].reshape(vlb.shape[1], vlb.shape[2], HD)
        y, blocks, kc_new, vc_new, pc_new, pm_new, d = _decode_layer_core(
            x, p, blocks, _hist_from_tensor(kh), _hist_from_tensor(vh), kh.shape[1], rb_l,
            kcb[slot:slot + 1].reshape(4, 1024),
            vcb[slot:slot + 1].reshape(4, 1024),
            pcb[slot:slot + 1].reshape(4, H),
            pmcb[slot:slot + 1].reshape(4, H), zero_msg,
            banks[u]["attn_input_q"], banks[u]["mlp_input_q"],
            has_attn_input=(u != 0), full_layer=full,
            boundary=(u % 6 == 0), num_blocks_in=nblocks,
            use_messages=False, weights=banks[u], mask=mk_l)
        ax.dsl.store(y, r=apps_out[i:i + 1])
        if i == 0:
            ax.dsl.store(y, r=app0_out)
        x = y
        nblocks = blocks.shape[0]
    return (apps_out, app0_out)
