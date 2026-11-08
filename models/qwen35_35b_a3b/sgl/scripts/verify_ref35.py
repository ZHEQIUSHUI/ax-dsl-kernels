"""Independent torch reference for the Qwen3.5-35B-A3B verify pack.

Every projection is dequantized from the same NVFP4 codes / E4M3 scales /
scale2 that the kernel consumes (routed experts are MXFP4 E8M0 in the MTP
pack), then the GDN recurrence, GQA attention and MoE arithmetic run on the
host.  The function walks the rows one at a time, matching the verify kernel's
per-row state snapshots; it also returns the paged KV after the batch.

The reference is deliberately close to the kernel's BF16 boundaries:
RMSNorm / projections / Conv1D / probabilities are rounded to BF16 where the
DSL writes BF16, while the persistent GDN state stays FP32.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

H, D, FF, E, TOPK = 2048, 256, 512, 256, 8
PAGE, PAGES = 256, 64
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
EPS = 1e-6
ROT = 64
KV_FP8_SCALE = 8.0


def kv_is_fp8(kv):
    return kv.dtype == torch.float8_e4m3fn


def kv_store(kv, page, plane, off, value):
    """Write one KV row using the paged ABI (E4M3 pages hold e4m3(x * 8))."""
    kv[page, plane, off] = value * KV_FP8_SCALE if kv_is_fp8(kv) else value


def kv_load(kv, page, plane, off):
    value = kv[page, plane, off].float()
    return value / KV_FP8_SCALE if kv_is_fp8(kv) else value


def deq_nv(q, s, s2, parts=1):
    """Packed E2M1 + E4M3 group-16 scales + per-part global scale -> FP32 [N,K]."""
    if s2.ndim == 0:
        s2 = s2.reshape(1)
    u = q.view(torch.uint8)
    code = torch.stack([u & 15, u >> 4], -1).reshape(u.shape[0], -1).long()
    mag = E2M1[code & 7] * torch.where(code >= 8, -1.0, 1.0)
    out, k = mag.shape
    step = out // parts
    cols = []
    for i in range(parts):
        sc = s[i * step:(i + 1) * step].float() * float(s2[i])
        cols.append(mag[i * step:(i + 1) * step] * sc.repeat_interleave(16, dim=-1))
    return torch.cat(cols, 0)


def deq_mx4(q, s):
    u = q.view(torch.uint8)
    code = torch.stack([u & 15, u >> 4], -1).reshape(u.shape[0], -1).long()
    mag = E2M1[code & 7] * torch.where(code >= 8, -1.0, 1.0)
    return (mag.reshape(mag.shape[0], -1, 32) *
            torch.exp2(s.view(torch.uint8).float() - 127.0).unsqueeze(-1)).reshape(mag.shape)


def rms(x, w=None, eps=EPS):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if w is not None:
        y = y * w.float()
    return y.bfloat16()


def mat(x, q, s, s2, parts=1):
    return (x.float() @ deq_nv(q, s, s2, parts).T).bfloat16()


def proj_normed(x_scaled, rstd, q, s, s2, parts=1):
    raw = (x_scaled.float() @ deq_nv(q, s, s2, parts).T).bfloat16()
    return (raw.float() * rstd).bfloat16()


def l2norm(x):
    xf = x.float()
    return (xf / torch.sqrt(xf.pow(2).sum(-1, keepdim=True) + EPS)).bfloat16()


def rope(x, pos, cache):
    y = x.float().clone()
    cs = cache[pos].float()
    c, s = cs[:ROT // 2], cs[ROT // 2:]
    x1, x2 = y[..., :ROT // 2], y[..., ROT // 2:ROT]
    y[..., :ROT // 2] = x1 * c - x2 * s
    y[..., ROT // 2:ROT] = x2 * c + x1 * s
    return y.bfloat16()


def conv_step(conv, projected, weight):
    """One token through the depthwise causal Conv1D (state is [K-1, C])."""
    inp = torch.cat([conv, projected], dim=0)  # [4, C]
    y = F.conv1d(inp.T.unsqueeze(0), weight.unsqueeze(1), groups=weight.shape[0]).squeeze(0).squeeze(-1)
    y = y.bfloat16()
    return F.silu(y.float()).bfloat16(), inp[1:]


class Layer:
    def __init__(self, bank, blk, phase, nb):
        self.phase, self.blk, self.nb = phase, blk, nb
        self.gdn = phase < 3
        p = f"b{phase}_attn_"
        b = lambda n: bank[p + n][blk]
        if self.gdn:
            self.ord = blk * 3 + phase
            self.norm = b("input_norm_w")
            self.w = {n: (b(f"w_{n}"), b(f"w_{n}_scale"), b(f"w_{n}_scale2")) for n in "qkvzabo"}
            self.conv = {n: b(f"w_{n}_conv")[:, 0, :].contiguous() for n in "qkv"}
            self.a_log = b("a_log").float()
            self.dt_bias = b("dt_bias").float()
            self.o_norm = b("o_norm_w")
            self.w_o = self.w["o"]
        else:
            self.ord = None
            self.norm = b("w_norm_attn")
            self.q_norm = b("w_norm_q")
            self.k_norm = b("w_norm_k")
            self.cache = b("cos_sin_cache")
            self.w = {n: (b(f"w_{n}"), b(f"w_scale_{n}"), b(f"w_scale2_{n}")) for n in "qkvo"}
            self.w_o = self.w["o"]
        pm = f"b{phase}_moe_"
        m = lambda n: bank[pm + n][blk]
        self.m_norm = m("input_norm_w")
        self.route = m("w_route").float()
        self.sgate = m("shared_expert_gate")[:, 0].float()
        self.sh = {n: (m(f"w_shared_expert_mlp_{n}"), m(f"w_scale_shared_expert_mlp_{n}"),
                       m(f"w_scale2_shared_expert_mlp_{n}")) for n in ("gate", "up", "down")}
        self.wg = m("w_gate")
        self.sg = m("w_scale_gate")
        self.s2g = m("w_scale2_gate")
        self.wd = m("w_down")
        self.sd = m("w_scale_down")
        self.s2d = m("w_scale2_down")

    def moe(self, x):
        x2 = rms(x, self.m_norm)
        prob = torch.softmax(x2.float() @ self.route.T, -1)
        tw, ti = torch.topk(prob, TOPK, dim=-1)
        tw = tw / tw.sum(-1, keepdim=True)
        xr = x2[0].float()
        out = torch.zeros(H, dtype=torch.float32)
        for slot, eid in enumerate(ti[0].tolist()):
            wg = deq_nv(self.wg[eid], self.sg[eid], self.s2g[eid], parts=2)
            wd = deq_nv(self.wd[eid], self.sd[eid], self.s2d[eid], parts=1)
            gate = (xr @ wg[:FF].T).bfloat16()
            up = (xr @ wg[FF:].T).bfloat16()
            a = (F.silu(gate.float()).bfloat16().float() * up.float()).bfloat16()
            down = (a.float() @ wd.T).bfloat16()  # scale2 == 1; kernel rounds before routing
            out += float(tw[0, slot]) * down.float()
        sg = torch.sigmoid((x2[0].float() @ self.sgate).bfloat16().float()).bfloat16()
        write = lambda n: deq_nv(*self.sh[n], parts=1)
        sgate = (x2[0].float() @ write("gate").T).bfloat16()
        sup = (x2[0].float() @ write("up").T).bfloat16()
        sa = (F.silu(sgate.float()).bfloat16().float() * sup.float()).bfloat16()
        sdown = (sa.float() @ write("down").T).bfloat16()
        shared = (sdown.float() * sg.float()).bfloat16()
        out = out + shared.float()
        return (x.float() + out).bfloat16()

    def __call__(self, x, cell, kv, state, conv):
        """x [1,H] bf16; returns next hidden, updated kv/state/conv (GDN only)."""
        if self.gdn:
            x_scaled = (x.float() * self.norm.float()).bfloat16()
            rstd = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + EPS)
            q = proj_normed(x_scaled, rstd, *self.w["q"])[0]
            k = proj_normed(x_scaled, rstd, *self.w["k"])[0]
            v = proj_normed(x_scaled, rstd, *self.w["v"])[0]
            z = proj_normed(x_scaled, rstd, *self.w["z"])[0].reshape(32, 128)
            a = proj_normed(x_scaled, rstd, *self.w["a"])[0].float()
            b = proj_normed(x_scaled, rstd, *self.w["b"])[0].float()
            q, cq = conv_step(conv["q"], q.reshape(1, H), self.conv["q"])
            k, ck = conv_step(conv["k"], k.reshape(1, H), self.conv["k"])
            v, cv = conv_step(conv["v"], v.reshape(1, 4096), self.conv["v"])
            q = q.reshape(16, 128)
            k = k.reshape(16, 128)
            v = v.reshape(32, 128)
            q = (l2norm(q).float() * 128 ** -0.5).bfloat16()
            k = l2norm(k)
            q = q.reshape(16, 1, 128).expand(16, 2, 128).reshape(32, 128)
            k = k.reshape(16, 1, 128).expand(16, 2, 128).reshape(32, 128)
            g = (-self.a_log.exp() * F.softplus(a + self.dt_bias)).float()
            beta = torch.sigmoid(b).bfloat16()
            st = torch.exp(g).reshape(32, 1, 1) * state
            pred = (k.float().unsqueeze(1) @ st.bfloat16().float()).squeeze(1).bfloat16()
            err = (v.float() - pred.float()) * beta.float().unsqueeze(1)
            st = st + k.float().unsqueeze(2) * err.unsqueeze(1)
            y = (q.float().unsqueeze(2) * st.bfloat16().float()).sum(1).bfloat16()
            y = rms(y, self.o_norm)
            y = (y.float() * F.silu(z.float())).bfloat16()
            y = (x.float() + mat(y.reshape(1, 4096), *self.w_o).float()).bfloat16()
            y = self.moe(y)
            return y, kv, st, {"q": cq, "k": ck, "v": cv}
        else:
            h = rms(x, self.norm)
            qg = mat(h, *self.w["q"])[0].reshape(16, 512)
            q = rms(qg[:, :D], self.q_norm)
            gate = qg[:, D:]
            k = rms(mat(h, *self.w["k"])[0].reshape(2, D), self.k_norm)
            v = mat(h, *self.w["v"])[0].reshape(2, D)
            q = rope(q, cell, self.cache)
            k = rope(k, cell, self.cache)
            pg, off = divmod(cell, PAGE)
            kv_store(kv, pg, 0, off, k)
            kv_store(kv, pg, 1, off, v)
            kb = torch.stack([kv_load(kv, cell // PAGE, 0, cell % PAGE) for cell in range(cell + 1)])
            vb = torch.stack([kv_load(kv, cell // PAGE, 1, cell % PAGE) for cell in range(cell + 1)])
            heads = []
            for hidx in range(16):
                kh = hidx // 8
                scores = q[hidx].float() @ kb[:, kh].T
                heads.append((torch.softmax(scores, -1) @ vb[:, kh]).bfloat16())
            attn = (torch.stack(heads) * torch.sigmoid(gate.float()).bfloat16()).bfloat16()
            y = (x.float() + mat(attn.reshape(1, 4096), *self.w_o).float()).bfloat16()
            y = self.moe(y)
            return y, kv, state, conv


def reference(bank, xs, start, nb, ntok=None):
    """xs [T,H] bf16; start is the absolute cell of row 0.

    Returns out [T,H] bf16, states [T,S,32,128,128] f32, convs {name: [T,S,3,C]},
    and the paged KV [PAGES,2,PAGE,2,D] after the rows.
    """
    T = xs.shape[0]
    ntok = T if ntok is None else ntok
    layers = [Layer(bank, blk, phase, nb) for blk in range(nb) for phase in range(4)]
    gdn = [layer for layer in layers if layer.gdn]
    S = len(gdn)
    state = [bank["b0_attn_state_in"][layer.ord, 0].clone() for layer in gdn]
    conv = {name: [bank[f"b0_attn_{name}_conv_state_in"][layer.ord, 0].clone() for layer in gdn]
            for name in ("q", "k", "v")}
    kv = [bank[f"b3_kv{blk}"].clone() if f"b3_kv{blk}" in bank else bank["b3_kv"][blk].clone()
          for blk in range(nb)]
    outs = [None] * ntok
    snaps = [None] * ntok
    csnaps = {name: [None] * ntok for name in ("q", "k", "v")}
    for t in range(ntok):
        x = xs[t:t + 1].bfloat16()
        for layer in layers:
            if layer.gdn:
                i = gdn.index(layer)
                cv = {name: conv[name][i] for name in conv}
                x, kv, state[i], cv = layer(x, start + t, kv, state[i], cv)
                for name in conv:
                    conv[name][i] = cv[name]
            else:
                x, kv[layer.blk], _, _ = layer(x, start + t, kv[layer.blk], None, None)
        outs[t] = x[0].clone()
        snaps[t] = torch.stack([s.clone() for s in state])
        for name in conv:
            csnaps[name][t] = torch.stack([c.clone() for c in conv[name]])
    return (torch.stack(outs), torch.stack(snaps), {k: torch.stack(v) for k, v in csnaps.items()},
            torch.stack(kv))
