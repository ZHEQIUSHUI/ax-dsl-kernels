"""Board-side discriminator for token-major KV history loads and batched scores."""
from __future__ import annotations

import axnn.dsl as ax

from inkling2_layer import H, NQ, NKV, HD

SLOTS = 48
C = 2048


def inkling2_diag(
    x, pos, rel_idx_l, rel_idx_g, mask_l, mask_g,
    keys_l, values_l, keys_g, values_g,
    kconv, vconv, paconv, pmconv,
    apps_out, logits, token_id, final_hidden,
    new_keys_l, new_values_l, new_keys_g, new_values_g,
    new_kconv, new_vconv, new_paconv, new_pmconv,
    dbg_x, dbg_s0, dbg_s1, dbg_s2, dbg_s3, dbg_s4, dbg_s5,
    **weights,
):
    xv = ax.dsl.load(x).reshape(6, 3, HD)
    q = ax.dsl.concat(xv, xv[0:2], dim=0)                 # [8,3,128], deterministic real x values
    kh = ax.dsl.load(keys_l[0:1, 0:256]).reshape(256, NKV, HD)
    kt = ax.dsl.transpose(kh, perm=(1, 0, 2))             # [8,256,128]

    s0 = ax.dsl.matmul(q, kt, transposed=True, output_dtype=ax.fp32)

    parts = []
    for hk in range(NKV):
        qi = q[hk:hk + 1].reshape(3, HD)
        ki = kt[hk:hk + 1].reshape(256, HD)
        parts.append(ax.dsl.matmul(qi, ki, transposed=True, output_dtype=ax.fp32).reshape(1, 3, 256))
    s1 = ax.dsl.concat(*parts, dim=0)

    parts = []
    for hk in range(NKV):
        ki = ax.dsl.transpose(
            ax.dsl.load(keys_l[0:1, 0:256]).reshape(256, NKV, HD), perm=(1, 0, 2)
        )[hk:hk + 1].reshape(256, HD)
        qi = q[hk:hk + 1].reshape(3, HD)
        parts.append(ax.dsl.matmul(qi, ki, transposed=True, output_dtype=ax.fp32).reshape(1, 3, 256))
    s2 = ax.dsl.concat(*parts, dim=0)

    parts = []
    for hk in range(NKV):
        ki = kh[:, hk:hk + 1, :].reshape(256, HD)
        qi = q[hk:hk + 1].reshape(3, HD)
        parts.append(ax.dsl.matmul(qi, ki, transposed=True, output_dtype=ax.fp32).reshape(1, 3, 256))
    s3 = ax.dsl.concat(*parts, dim=0)

    # s4: the production assembler (concat of every 256-row history chunk + the current token).
    def kchunk(off, n):
        x = ax.dsl.load(keys_l[0:1, off:off + n]).reshape(n, NKV, HD)
        return ax.dsl.transpose(x, perm=(1, 0, 2))

    parts = []
    for off in range(0, C, 256):
        parts.append(ax.dsl.matmul(q, kchunk(off, 256), transposed=True, output_dtype=ax.fp32))
    parts.append(ax.dsl.matmul(q, q[:, 0:1, :], transposed=True, output_dtype=ax.fp32))
    s4 = ax.dsl.concat(*parts, dim=-1)

    # s5: per-head destination slices into one flattened [24, C+1] score buffer.
    sc = ax.dsl.create_tensor((NKV * 3, C + 1), ax.fp32, ax.MemoryType.OCM)
    q2 = q.reshape(NKV * 3, HD)
    for off in range(0, C, 256):
        for hk in range(NKV):
            k2 = kchunk(off, 256)[hk:hk + 1].reshape(256, HD)
            ax.dsl.matmul(q2[hk * 3:(hk + 1) * 3], k2, transposed=True, output_dtype=ax.fp32,
                          r=sc[hk * 3:(hk + 1) * 3, off:off + 256])
    for hk in range(NKV):
        ax.dsl.matmul(q2[hk * 3:(hk + 1) * 3], q[hk:hk + 1, 0:1, :].reshape(1, HD), transposed=True, output_dtype=ax.fp32,
                      r=sc[hk * 3:(hk + 1) * 3, C:C + 1])
    s5 = sc.reshape(NKV, 3, C + 1)

    ax.dsl.store(xv.reshape(1, H), r=dbg_x)
    ax.dsl.store(s0, r=dbg_s0)
    ax.dsl.store(s1, r=dbg_s1)
    ax.dsl.store(s2, r=dbg_s2)
    ax.dsl.store(s3, r=dbg_s3)
    ax.dsl.store(s4, r=dbg_s4)
    ax.dsl.store(s5, r=dbg_s5)
    ax.dsl.store(ax.dsl.zeros((SLOTS, H), ax.bf16), r=apps_out)
    ax.dsl.store(ax.dsl.zeros((1, 200058), ax.fp32), r=logits)
    ax.dsl.store(ax.dsl.zeros((1,), ax.int32), r=token_id)
    ax.dsl.store(ax.dsl.zeros((1, H), ax.bf16), r=final_hidden)
    ax.dsl.store(ax.dsl.concat(q[:, 0:1, :].reshape(1, 1, NKV, HD),
                               ax.dsl.zeros((39, 1, NKV, HD), ax.bf16), dim=0), r=new_keys_l)
    ax.dsl.store(ax.dsl.concat(q[:, 1:2, :].reshape(1, 1, NKV, HD),
                               ax.dsl.zeros((39, 1, NKV, HD), ax.bf16), dim=0), r=new_values_l)
    ax.dsl.store(ax.dsl.zeros((8, 1, NKV, HD), ax.bf16), r=new_keys_g)
    ax.dsl.store(ax.dsl.zeros((8, 1, NKV, HD), ax.bf16), r=new_values_g)
    ax.dsl.store(ax.dsl.zeros((SLOTS, 4, 1024), ax.fp32), r=new_kconv)
    ax.dsl.store(ax.dsl.zeros((SLOTS, 4, 1024), ax.fp32), r=new_vconv)
    ax.dsl.store(ax.dsl.zeros((SLOTS, 4, H), ax.fp32), r=new_paconv)
    ax.dsl.store(ax.dsl.zeros((SLOTS, 4, H), ax.fp32), r=new_pmconv)
    return (apps_out, logits, token_id, final_hidden,
            new_keys_l, new_values_l, new_keys_g, new_values_g,
            new_kconv, new_vconv, new_paconv, new_pmconv,
            dbg_x, dbg_s0, dbg_s1, dbg_s2, dbg_s3, dbg_s4, dbg_s5)
