#!/usr/bin/env python3
"""Board bisect probes for the Inkling prefill MoE hang (4 cores, no weights, constant indices only).

A: topk -> scatter routing maps -> nonzero
B: A + constant-128 Range whose body does the MoE lane/index arithmetic, gathers and index_add (no pub/sub)
C: constant-128 Range with the parity select_scatter + pub/sub + index_select handoff (no nonzero)
usage: probe_moe_ops.py A|B|C outdir
"""
import os, sys, shutil
import numpy as np
import torch
ROOT = '/data/junda/work/qsmall/inkling'
sys.path[:0] = [ROOT + '/tools', ROOT + '/kernels']
import axnn.dsl as ax
from axnn.dsl import parallel as axd
from sgl_kernel_axera.models.kernel import create_kernel

T, H, E, K, HC, IC, INTER = 64, 2304, 128, 8, 576, 288, 1152


def routing(x):
    lg = ax.dsl.cast(x[:, 0:E], dtype=ax.fp32)
    _, ids = ax.dsl.topk(lg, k=K, dim=-1)
    route = ax.dsl.cast(ax.dsl.gather(ax.dsl.sigmoid(lg, output_dtype=ax.fp32), ids, dim=-1), dtype=ax.bf16)
    token_map = ax.dsl.create_tensor((E, T), ax.uint8, ax.MemoryType.OCM)
    ax.dsl.move(ax.dsl.full(shape=token_map.shape, dtype=ax.uint8, fill_value=0), r=token_map)
    weight_map = ax.dsl.create_tensor((E, T), ax.bf16, ax.MemoryType.OCM)
    ax.dsl.move(ax.dsl.full(shape=weight_map.shape, dtype=ax.bf16, fill_value=0.0), r=weight_map)
    ids_t = ax.dsl.transpose(ids, perm=(1, 0))
    ax.dsl.scatter(ax.dsl.full(shape=(K, T), dtype=ax.uint8, fill_value=1), ids_t, dim=0, r=token_map)
    ax.dsl.scatter(ax.dsl.transpose(route, perm=(1, 0)), ids_t, dim=0, r=weight_map)
    token_indices, token_counts = ax.dsl.nonzero(token_map)
    return token_indices, token_counts, weight_map


def probe_A(x_in, out, **weights):
    c = ax.program_id(0)
    x = ax.dsl.load(x_in)
    _, counts, _ = routing(x)
    if c == 0:
        ax.dsl.store(ax.dsl.cast(counts.reshape(1, E), dtype=ax.int32), r=out)
    return out


def probe_B(x_in, out, **weights):
    c = ax.program_id(0)
    hc = slice(c * HC, (c + 1) * HC)
    x = ax.dsl.load(x_in)
    token_indices, token_counts, weight_map = routing(x)
    zero = ax.dsl.zeros((1,), ax.int32); one = ax.dsl.full((1,), ax.int32, fill_value=1)
    stop = ax.dsl.full((1,), ax.int32, fill_value=E)
    positions = ax.dsl.from_numpy(np.arange(T, dtype=np.int32))
    last = ax.dsl.full((1,), ax.int32, fill_value=T - 1)
    sentinel = ax.dsl.full((1,), ax.int32, fill_value=T)
    xsrc = ax.dsl.create_tensor((T, H), ax.bf16, ax.MemoryType.OCM)
    ax.dsl.move(x, r=xsrc)
    counts_l = ax.dsl.create_tensor(token_counts.shape, token_counts.dtype, ax.MemoryType.OCM)
    ax.dsl.move(token_counts, r=counts_l)
    acc = ax.dsl.create_tensor((T + 1, HC), ax.fp32, ax.MemoryType.OCM)
    ax.dsl.move(ax.dsl.full((T + 1, HC), ax.fp32, fill_value=0.0), r=acc)

    def body(e, total):
        expert = e.reshape(1)
        tok = ax.dsl.index_select(token_indices, expert, dim=0).reshape(T)
        cnt = ax.dsl.index_select(counts_l, expert, dim=0).reshape(1)
        wrow = ax.dsl.index_select(weight_map, expert, dim=0).reshape(T)
        raw = ax.dsl.gather(tok, ax.dsl.minimum(positions, last), dim=0)
        raw = ax.dsl.minimum(ax.dsl.maximum(raw, zero), sentinel)
        live = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.sub(cnt, positions, output_dtype=ax.int32), zero), one)
        sel = ax.dsl.add(ax.dsl.mul(raw, live, output_dtype=ax.int32),
                         ax.dsl.mul(sentinel, ax.dsl.sub(one, live, output_dtype=ax.int32), output_dtype=ax.int32),
                         output_dtype=ax.int32)
        wi = ax.dsl.mul(ax.dsl.gather(wrow, ax.dsl.minimum(raw, last), dim=0), live, output_dtype=ax.bf16)
        xbuf = ax.dsl.index_select(xsrc, ax.dsl.minimum(sel, last), dim=0)
        part = ax.dsl.mul(ax.dsl.cast(xbuf[:, hc], dtype=ax.fp32), wi.reshape(T, 1), output_dtype=ax.fp32)
        ax.dsl.index_add(part, sel, dim=0, r=total)
        return (total,)

    acc = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, stop, one, body, acc, unroll_factor=1)[0]
    ax.dsl.store(acc[:T, :], r=out[:, hc])
    return out


def probe_C(x_in, out, **weights):
    c = ax.program_id(0)
    hc = slice(c * HC, (c + 1) * HC)
    x = ax.dsl.load(x_in)
    zero = ax.dsl.zeros((1,), ax.int32); one = ax.dsl.full((1,), ax.int32, fill_value=1)
    two = ax.dsl.full((1,), ax.int32, fill_value=2); tt = ax.dsl.full((1,), ax.int32, fill_value=T)
    stop = ax.dsl.full((1,), ax.int32, fill_value=E)
    positions = ax.dsl.from_numpy(np.arange(T, dtype=np.int32))
    xs = ax.dsl.create_tensor((T, IC), ax.bf16, ax.MemoryType.OCM)
    ax.dsl.move(x[:, c * IC:(c + 1) * IC], r=xs)
    act_sh = ax.dsl.create_tensor((2 * T, INTER), ax.bf16, ax.MemoryType.SHARED_OCM)
    acc = ax.dsl.create_tensor((T, HC), ax.fp32, ax.MemoryType.OCM)
    ax.dsl.move(ax.dsl.full((T, HC), ax.fp32, fill_value=0.0), r=acc)

    def body(e, total):
        par = ax.dsl.sub(e, ax.dsl.mul(ax.dsl.div(e, two, output_dtype=ax.int32), two, output_dtype=ax.int32),
                         output_dtype=ax.int32)
        arows = par * tt + positions
        ax.dsl.select_scatter(xs, arows, dim=0, r=act_sh[:, c * IC:(c + 1) * IC])
        axd.pub(act_sh)
        axd.sub(act_sh)
        full = ax.dsl.index_select(act_sh, arows, dim=0)
        ax.dsl.add(total, ax.dsl.cast(full[:, 0:HC], dtype=ax.fp32), output_dtype=ax.fp32, r=total)
        return (total,)

    acc = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, stop, one, body, acc, unroll_factor=1)[0]
    ax.dsl.store(acc, r=out[:, hc])
    return out


def probe_A1(x_in, out, **weights):
    """topk on [T,128] only (decode only ever ran it on one row)."""
    c = ax.program_id(0)
    x = ax.dsl.load(x_in)
    lg = ax.dsl.cast(x[:, 0:E], dtype=ax.fp32)
    _, ids = ax.dsl.topk(lg, k=K, dim=-1)
    if c == 0:
        ax.dsl.store(ids, r=out)
    return out


def route_weights_dense(ids, route, e):
    """[T] routing weight of expert e per token, from [T,K] ids/route, integer compare only."""
    d = ax.dsl.sub(ids, e, output_dtype=ax.int32)
    ad = ax.dsl.maximum(d, ax.dsl.sub(ax.dsl.zeros((1,), ax.int32), d, output_dtype=ax.int32))
    ind = ax.dsl.sub(ax.dsl.full((1,), ax.int32, fill_value=1),
                     ax.dsl.minimum(ad, ax.dsl.full((1,), ax.int32, fill_value=1)), output_dtype=ax.int32)
    wk = ax.dsl.mul(ax.dsl.cast(ind, dtype=ax.fp32), route, output_dtype=ax.fp32)      # [T,K]
    return ax.dsl.sum(wk, dim=-1, keepdim=True, output_dtype=ax.fp32)                 # [T,1]


def probe_D(x_in, out, **weights):
    """topk + dense per-expert routing weights in a constant-128 Range with the pub/sub handoff."""
    c = ax.program_id(0)
    hc = slice(c * HC, (c + 1) * HC)
    x = ax.dsl.load(x_in)
    lg = ax.dsl.cast(x[:, 0:E], dtype=ax.fp32)
    _, ids = ax.dsl.topk(lg, k=K, dim=-1)
    route = ax.dsl.gather(ax.dsl.sigmoid(lg, output_dtype=ax.fp32), ids, dim=-1)        # [T,K]
    ids_l = ax.dsl.create_tensor(ids.shape, ids.dtype, ax.MemoryType.OCM); ax.dsl.move(ids, r=ids_l)
    route_l = ax.dsl.create_tensor(route.shape, ax.fp32, ax.MemoryType.OCM); ax.dsl.move(route, r=route_l)
    zero = ax.dsl.zeros((1,), ax.int32); one = ax.dsl.full((1,), ax.int32, fill_value=1)
    two = ax.dsl.full((1,), ax.int32, fill_value=2); tt = ax.dsl.full((1,), ax.int32, fill_value=T)
    stop = ax.dsl.full((1,), ax.int32, fill_value=E)
    positions = ax.dsl.from_numpy(np.arange(T, dtype=np.int32))
    xs = ax.dsl.create_tensor((T, IC), ax.bf16, ax.MemoryType.OCM)
    ax.dsl.move(x[:, c * IC:(c + 1) * IC], r=xs)
    act_sh = ax.dsl.create_tensor((2 * T, INTER), ax.bf16, ax.MemoryType.SHARED_OCM)
    acc = ax.dsl.create_tensor((T, HC), ax.fp32, ax.MemoryType.OCM)
    ax.dsl.move(ax.dsl.full((T, HC), ax.fp32, fill_value=0.0), r=acc)

    def body(e, total):
        we = route_weights_dense(ids_l, route_l, e)
        par = ax.dsl.sub(e, ax.dsl.mul(ax.dsl.div(e, two, output_dtype=ax.int32), two, output_dtype=ax.int32),
                         output_dtype=ax.int32)
        arows = par * tt + positions
        ax.dsl.select_scatter(xs, arows, dim=0, r=act_sh[:, c * IC:(c + 1) * IC])
        axd.pub(act_sh)
        axd.sub(act_sh)
        full = ax.dsl.index_select(act_sh, arows, dim=0)
        contrib = ax.dsl.mul(ax.dsl.cast(full[:, 0:HC], dtype=ax.fp32), we, output_dtype=ax.fp32)
        ax.dsl.add(total, contrib, output_dtype=ax.fp32, r=total)
        return (total,)

    acc = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, stop, one, body, acc, unroll_factor=1)[0]
    ax.dsl.store(acc, r=out[:, hc])
    return out


def upstream_routing_tasks(c, ids, route, t, cores=4, chunk=32):
    """Upstream (m_qwen3 sparse prefill) routing: flat scatter into aligned [E,stride] maps, per-core
    interleaved experts, nonzero compaction and a (expert, chunk offset) task list."""
    epc = E // cores
    token_rows = ax.dsl.from_numpy(np.repeat(np.arange(t, dtype=np.int32), K))
    w_align = 16
    w_stride = (t + w_align) // w_align * w_align
    w_store = ax.dsl.zeros((E * w_stride,), ax.bf16)
    w_sparse = w_store.reshape(E, w_stride)[:, : t + 1]
    w_loc = ax.dsl.create_tensor((t * K,), ax.int32)
    ax.dsl.mul(ids, ax.dsl.full((1,), ax.int32, w_stride), r=w_loc.reshape(t, K))
    ax.dsl.add(w_loc, token_rows, r=w_loc)
    rw = ax.dsl.create_tensor((t * K,), ax.bf16)
    ax.dsl.cast(route, dtype=ax.bf16, r=rw.reshape(t, K))
    ax.dsl.scatter(rw, w_loc, dim=0, r=w_store)
    m_stride = (t + 31) // 32 * 32
    m_store = ax.dsl.zeros((E * m_stride,), ax.uint8)
    emap = m_store.reshape(E, m_stride)[:, :t]
    m_loc = ax.dsl.create_tensor((t * K,), ax.int32)
    ax.dsl.mul(ids, ax.dsl.full((1,), ax.int32, m_stride), r=m_loc.reshape(t, K))
    ax.dsl.add(m_loc, token_rows, r=m_loc)
    ax.dsl.scatter(ax.dsl.full((t * K,), ax.uint8, fill_value=1), m_loc, dim=0, r=m_store)
    real = np.arange(c, E, cores, dtype=np.int32)
    real_t = ax.dsl.from_numpy(real)
    lmap = ax.dsl.zeros((epc, t), ax.uint8)
    ax.dsl.index_select(emap, real_t, dim=0, r=lmap)
    lw = ax.dsl.zeros((epc, t + 1), ax.bf16)
    ax.dsl.index_select(w_sparse, real_t, dim=0, r=lw)
    tok_idx, tok_cnt = ax.dsl.nonzero(lmap)
    offsets = np.arange(0, t, chunk, dtype=np.int32)
    remaining = ax.dsl.sub(tok_cnt.reshape(epc, 1), ax.dsl.from_numpy(offsets.reshape(1, -1)), output_dtype=ax.int32)
    active = ax.dsl.minimum(ax.dsl.maximum(remaining, ax.dsl.zeros((1,), ax.int32)), ax.dsl.full((1,), ax.int32, fill_value=1))
    task_ids, task_count = ax.dsl.nonzero(active.reshape(-1))
    coords = ax.dsl.from_numpy(np.stack((np.repeat(np.arange(epc, dtype=np.int32), offsets.size),
                                         np.tile(offsets, epc)), axis=1))
    return dict(tok_idx=tok_idx, tok_cnt=tok_cnt, lw=lw, task_ids=task_ids, task_count=task_count,
                coords=coords, real=real_t)


def lanes(tok_idx_row, cnt, offset, t, chunk):
    pos = ax.dsl.from_numpy(np.arange(chunk, dtype=np.int32))
    slots = ax.dsl.add(offset, pos, output_dtype=ax.int32)
    gs = ax.dsl.minimum(slots, ax.dsl.full((1,), ax.int32, fill_value=t - 1))
    raw = ax.dsl.index_select(tok_idx_row, gs, dim=0)
    raw = ax.dsl.minimum(raw, ax.dsl.full(shape=raw.shape, dtype=raw.dtype, fill_value=t))
    am = ax.dsl.sub(cnt, slots, output_dtype=ax.int32)
    am = ax.dsl.minimum(am, ax.dsl.full(shape=am.shape, dtype=am.dtype, fill_value=1))
    au = ax.dsl.maximum(am, ax.dsl.zeros((1,), ax.int32), output_dtype=ax.uint32)
    iu = ax.dsl.sub(ax.dsl.full(shape=au.shape, dtype=au.dtype, fill_value=1), au, output_dtype=ax.uint32)
    return ax.dsl.add(ax.dsl.mul(raw, au, output_dtype=ax.uint32),
                      ax.dsl.mul(iu, ax.dsl.full(shape=iu.shape, dtype=iu.dtype, fill_value=t), output_dtype=ax.uint32),
                      output_dtype=ax.uint32)


def probe_E(x_in, out, **weights):
    """Upstream routing + dynamic task Range (identity 'expert') + upstream 4-step SHOCM reduction, T=256."""
    t, chunk, cores = 256, 32, 4
    c = ax.program_id(0)
    xin = ax.dsl.load(x_in)                                                         # [256,2304]
    lg = ax.dsl.cast(xin[:, 0:E], dtype=ax.fp32)
    vals, ids = ax.dsl.topk(lg, k=K, dim=-1)
    route = ax.dsl.sigmoid(vals, output_dtype=ax.fp32)
    rt = upstream_routing_tasks(c, ids, route, t, cores, chunk)
    x_collect = ax.dsl.zeros((t + 1, H), ax.bf16)
    ax.dsl.move(r=x_collect[:t, :], x=xin)
    mlp_out = ax.dsl.zeros((t + 1, H), ax.bf16)

    def body(ti, total):
        tid = ax.dsl.index_select(rt["task_ids"], ti, dim=0)
        task = ax.dsl.index_select(rt["coords"], tid, dim=0)
        ei, off = task[:, :1].reshape(1), task[:, 1:].reshape(1)
        row = ax.dsl.index_select(rt["tok_idx"], ei, dim=0).reshape(t)
        cnt = ax.dsl.index_select(rt["tok_cnt"], ei, dim=0).reshape(1)
        wrow = ax.dsl.index_select(rt["lw"], ei, dim=0).reshape(t + 1)
        w_idx = lanes(row, cnt, off, t, chunk)
        tb = ax.dsl.create_tensor((chunk, H), ax.bf16)
        ax.dsl.index_select(x_collect, w_idx, dim=0, r=tb)
        ew = ax.dsl.index_select(wrow, w_idx, dim=0).reshape(-1, 1)
        ax.dsl.index_add(x=ax.dsl.mul(tb, ew, output_dtype=ax.bf16), indices=w_idx, r=total, dim=0)
        return (total,)

    mlp_out = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), ax.dsl.zeros((1,), ax.int32),
                           ax.dsl.cast(rt["task_count"], dtype=ax.int32), ax.dsl.full((1,), ax.int32, 1),
                           body, mlp_out, unroll_factor=1)[-1]
    fin = ax.dsl.zeros((1,), ax.bf16)
    hpb = H // cores
    for b in range(cores):
        o = ((b + c) % cores) * hpb
        sl = slice(o, o + hpb)
        r_sum = ax.dsl.create_tensor((t, H), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"r_sum_{c}_{b}")
        ax.dsl.add(x=mlp_out[0:t, sl], y=fin if b == 0 else fin[:, sl], r=r_sum[:, sl])
        axd.pub(r_sum)
        axd.sub(r_sum)
        fin = r_sum
    own = slice(c * hpb, (c + 1) * hpb)
    ax.dsl.store(ax.dsl.cast(fin[:, own], dtype=ax.fp32), r=out[:, own])
    return out


def probe_F(x_in, out, **weights):
    """Upstream routing + dynamic task Range (identity 'expert') + upstream 4-step SHOCM reduction, T=256."""
    t, chunk, cores = 256, 32, 4
    c = ax.program_id(0)
    xin = ax.dsl.load(x_in)                                                         # [256,2304]
    lg = ax.dsl.cast(xin[:, 0:E], dtype=ax.fp32)
    vals, ids = ax.dsl.topk(lg, k=K, dim=-1)
    route = ax.dsl.sigmoid(vals, output_dtype=ax.fp32)
    rt = upstream_routing_tasks(c, ids, route, t, cores, chunk)
    x_collect = ax.dsl.zeros((t + 1, H), ax.bf16)
    ax.dsl.move(r=x_collect[:t, :], x=xin)
    mlp_out = ax.dsl.zeros((t + 1, H), ax.fp32)

    def body(ti, total):
        tid = ax.dsl.index_select(rt["task_ids"], ti, dim=0)
        task = ax.dsl.index_select(rt["coords"], tid, dim=0)
        ei, off = task[:, :1].reshape(1), task[:, 1:].reshape(1)
        row = ax.dsl.index_select(rt["tok_idx"], ei, dim=0).reshape(t)
        cnt = ax.dsl.index_select(rt["tok_cnt"], ei, dim=0).reshape(1)
        wrow = ax.dsl.index_select(rt["lw"], ei, dim=0).reshape(t + 1)
        w_idx = lanes(row, cnt, off, t, chunk)
        tb = ax.dsl.create_tensor((chunk, H), ax.bf16)
        ax.dsl.index_select(x_collect, w_idx, dim=0, r=tb)
        ew = ax.dsl.index_select(wrow, w_idx, dim=0).reshape(-1, 1)
        ax.dsl.index_add(x=ax.dsl.mul(ax.dsl.cast(tb, dtype=ax.fp32), ax.dsl.cast(ew, dtype=ax.fp32), output_dtype=ax.fp32), indices=w_idx, r=total, dim=0)
        return (total,)

    mlp_out = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), ax.dsl.zeros((1,), ax.int32),
                           ax.dsl.cast(rt["task_count"], dtype=ax.int32), ax.dsl.full((1,), ax.int32, 1),
                           body, mlp_out, unroll_factor=1)[-1]
    fin = ax.dsl.zeros((1,), ax.fp32)
    hpb = H // cores
    for b in range(cores):
        o = ((b + c) % cores) * hpb
        sl = slice(o, o + hpb)
        r_sum = ax.dsl.create_tensor((t, H), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"r_sum_{c}_{b}")
        ax.dsl.add(x=mlp_out[0:t, sl], y=fin if b == 0 else fin[:, sl], output_dtype=ax.fp32, r=r_sum[:, sl])
        axd.pub(r_sum)
        axd.sub(r_sum)
        fin = r_sum
    own = slice(c * hpb, (c + 1) * hpb)
    ax.dsl.store(fin[:, own], r=out[:, own])
    return out


def probe_G(x_in, out, **weights):
    """Per-core DDR scratch: store [T,H] tiles to a private DDR region, reload them later (T=64)."""
    c = ax.program_id(0)
    scratch = weights['scratch']
    x = ax.dsl.load(x_in)                                  # [64,2304]
    saved = []
    cur = x
    for k in range(6):
        dst = scratch[c * 8 + k:c * 8 + k + 1].reshape(T, H)
        ax.dsl.store(cur, r=dst)
        saved.append(dst)
        cur = ax.dsl.cast(ax.dsl.mul(ax.dsl.cast(cur, dtype=ax.fp32), ax.dsl.full((1,), ax.fp32, fill_value=0.5),
                                     output_dtype=ax.fp32), dtype=ax.bf16)
    acc = ax.dsl.cast(cur, dtype=ax.fp32)
    for d in saved:
        acc = ax.dsl.add(acc, ax.dsl.cast(ax.dsl.load(d), dtype=ax.fp32), output_dtype=ax.fp32)
    hc = slice(c * HC, (c + 1) * HC)
    ax.dsl.store(acc[:, hc], r=out[:, hc])
    return out


if __name__ == '__main__':
    which, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    fn = {'A': probe_A, 'B': probe_B, 'C': probe_C, 'A1': probe_A1, 'D': probe_D, 'E': probe_E, 'F': probe_F, 'G': probe_G}[which]
    ax.init(chip_num=1, core_num=4)
    x = (torch.randn(256 if which in ('E', 'F') else T, H) * 0.5).bfloat16()
    out = (torch.zeros((1, E), dtype=torch.int32) if which == 'A' else torch.zeros((T, K), dtype=torch.int32) if which == 'A1'
           else torch.zeros((256 if which in ('E', 'F') else T, H), dtype=torch.float32))
    mode = os.environ.get('PROBE_MODE', 'compile')
    wts = {'scratch': torch.zeros((32, T, H), dtype=torch.bfloat16)} if which == 'G' else {}
    k = create_kernel(fn, wts, run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=outdir + '/build')
    if mode == 'crun':
        k[4](x, out, **wts)
        print('CRUN ok', out.reshape(-1)[:8].tolist(), float(out.float().abs().sum()), flush=True)
    else:
        p = k[4].compile(x, out, **wts)
        shutil.copy(p, f'{outdir}/probe_{which}.axmodel')
        print('compiled', f'{outdir}/probe_{which}.axmodel', os.path.getsize(p), flush=True)
