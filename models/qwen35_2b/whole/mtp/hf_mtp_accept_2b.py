#!/usr/bin/env python3
"""Independent Qwen3.5-2B MTP acceptance check.

Runs the HF target on a board-produced token sequence, then replays speculative
rounds with the MTP head using the same MXFP4 weight rounding and MXFP8 draft
head as the AX kernels.
"""
from __future__ import annotations
import argparse, json, os, time
import torch
from safetensors import safe_open

H, F, HQ, HKV, D = 2048, 6144, 8, 2, 256
ROT, THETA, EPS, GROUP, BC = 64, 1e7, 1e-6, 32, 256
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def quant_mxfp4(w):
    n, k = w.shape
    g = w.float().reshape(n, k // GROUP, GROUP)
    amax = g.abs().amax(-1, keepdim=True)
    e = torch.where(amax > 0, torch.floor(torch.log2(amax.clamp_min(1e-30))) - 2,
                    torch.zeros_like(amax))
    x = (g / torch.exp2(e)).reshape(n, k)
    code = ((x.abs().unsqueeze(-1) - E2M1.to(x.device)).abs().argmin(-1)
            | ((x < 0).long() << 3)).to(torch.uint8)
    return (code[:, 0::2] | (code[:, 1::2] << 4)).contiguous(), \
        (e.squeeze(-1) + 127).to(torch.uint8).contiguous()


def dequant_mxfp4(pk, scale):
    u = pk.view(torch.uint8)
    code = torch.stack([u & 15, u >> 4], -1).reshape(u.shape[0], -1).long()
    v = E2M1.to(code.device)[code & 7] * torch.where(code >= 8, -1.0, 1.0)
    return (v.reshape(v.shape[0], -1, GROUP) *
            torch.exp2(scale.float() - 127).unsqueeze(-1)).reshape(v.shape[0], -1)


def quant_mxfp8(w, chunk=8192):
    w = w.detach().cpu().float().contiguous()
    n, k = w.shape
    q = torch.empty((n, k), dtype=torch.uint8)
    s = torch.empty((n, k // GROUP), dtype=torch.uint8)
    for r0 in range(0, n, chunk):
        g = w[r0:r0 + chunk].reshape(-1, k // GROUP, GROUP)
        amax = g.abs().amax(-1, keepdim=True).clamp_min(2.0 ** -126)
        e = torch.ceil(torch.log2(amax / 448.0)).clamp(-127, 127)
        q[r0:r0 + chunk] = (g / torch.exp2(e)).to(
            torch.float8_e4m3fn).reshape(-1, k).view(torch.uint8)
        s[r0:r0 + chunk] = (e.squeeze(-1) + 127).to(torch.uint8).reshape(-1, k // GROUP)
    return q.contiguous().view(torch.float8_e4m3fn), s.contiguous()


def dequant_mxfp8(codes, scale, chunk=8192):
    q = codes.detach().cpu().contiguous()
    s = scale.detach().cpu().contiguous().view(torch.uint8)
    n, k = q.shape
    out = torch.empty((n, k), dtype=torch.float32)
    for r0 in range(0, n, chunk):
        factor = torch.exp2(s[r0:r0 + chunk].float() - 127.0).repeat_interleave(
            GROUP, dim=-1)
        out[r0:r0 + chunk] = q[r0:r0 + chunk].float() * factor
    return out


def rmsnorm(x, w):
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * w.float()


def rope(x, pos):
    half = ROT // 2
    inv = 1.0 / (THETA ** (torch.arange(0, ROT, 2, dtype=torch.float64) / ROT))
    ang = torch.tensor(float(pos), dtype=torch.float64) * inv
    c, s = ang.cos().float().to(x.device), ang.sin().float().to(x.device)
    y = x.clone()
    x1, x2 = x[..., :half], x[..., half:ROT]
    y[..., :half] = x1 * c - x2 * s
    y[..., half:ROT] = x2 * c + x1 * s
    return y


def mtp_step(e, h, pos, kv, a):
    en = rmsnorm(e.reshape(H), a['ln_e'])
    hn = rmsnorm(h.reshape(H), a['ln_h'])
    z = torch.cat([en, hn]).reshape(1, 2 * H) @ a['w_fc'].T
    x = rmsnorm(z, a['ln1']).reshape(H)
    qg = (x.reshape(1, H) @ a['w_q'].T).reshape(HQ, 2 * D)
    q = rmsnorm(qg[:, :D], a['q_norm'])
    gate = qg[:, D:]
    k = rmsnorm((x.reshape(1, H) @ a['w_k'].T).reshape(HKV, D), a['k_norm'])
    v = (x.reshape(1, H) @ a['w_v'].T).reshape(HKV, D)
    q, k = rope(q, pos), rope(k, pos)
    page, cell = divmod(pos, BC)
    kv[page, 0, cell] = k.reshape(HKV * D).bfloat16()
    kv[page, 1, cell] = v.reshape(HKV * D).bfloat16()
    kb = kv[page, 0, :cell + 1].float().reshape(-1, HKV, D)
    vb = kv[page, 1, :cell + 1].float().reshape(-1, HKV, D)
    if cell + 1 < pos + 1:
        pn = pos // BC
        kb = torch.cat([kv[:pn, 0].float().reshape(-1, HKV, D), kb], 0)
        vb = torch.cat([kv[:pn, 1].float().reshape(-1, HKV, D), vb], 0)
    g = HQ // HKV
    qh = q.reshape(HKV, g, D)
    scores = torch.einsum('hgd,phd->ghp', qh.float(), kb.float()) * (D ** -0.5)
    probs = torch.softmax(scores, dim=-1)
    attn = torch.einsum('ghp,phd->hgd', probs, vb.float()).reshape(HQ * D)
    attn = attn * torch.sigmoid(gate.float().reshape(HQ * D))
    x1 = z.reshape(H) + attn.reshape(1, HQ * D) @ a['w_o'].T
    h2 = rmsnorm(x1, a['ln2'])
    act = torch.nn.functional.silu(h2.reshape(1, H) @ a['w_gate'].T) * \
        (h2.reshape(1, H) @ a['w_up'].T)
    y = (x1 + act @ a['w_down'].T).reshape(H)
    return rmsnorm(y, a['head_norm']), y


def load_mtp(model_dir, dev):
    idx = json.load(open(f'{model_dir}/model.safetensors.index.json'))['weight_map']
    files = {}

    def W(name):
        f = idx[name]
        if f not in files:
            files[f] = safe_open(f'{model_dir}/{f}', 'pt')
        return files[f].get_tensor(name)

    p = 'mtp.layers.0.'

    def plus(n):
        return (1.0 + W(n).float().to(dev)).contiguous()

    a = {
        'ln_e': plus('mtp.pre_fc_norm_embedding.weight'),
        'ln_h': plus('mtp.pre_fc_norm_hidden.weight'),
        'w_fc': W('mtp.fc.weight').float().to(dev),
        'ln1': plus(p + 'input_layernorm.weight'),
        'w_q': W(p + 'self_attn.q_proj.weight').float().to(dev),
        'w_k': W(p + 'self_attn.k_proj.weight').float().to(dev),
        'w_v': W(p + 'self_attn.v_proj.weight').float().to(dev),
        'q_norm': plus(p + 'self_attn.q_norm.weight'),
        'k_norm': plus(p + 'self_attn.k_norm.weight'),
        'w_o': W(p + 'self_attn.o_proj.weight').float().to(dev),
        'ln2': plus(p + 'post_attention_layernorm.weight'),
        'w_gate': W(p + 'mlp.gate_proj.weight').float().to(dev),
        'w_up': W(p + 'mlp.up_proj.weight').float().to(dev),
        'w_down': W(p + 'mlp.down_proj.weight').float().to(dev),
        'head_norm': plus('mtp.norm.weight'),
    }
    for n in ('w_fc', 'w_q', 'w_k', 'w_v', 'w_o', 'w_gate', 'w_up', 'w_down'):
        pk, sc = quant_mxfp4(a[n])
        a[n] = dequant_mxfp4(pk, sc).to(dev)
    return a


@torch.inference_mode()
def replay(seq, hs, es, a, dev, prompt_len, pair='prev', prompt_pair=None, maxdraft=3):
    N = len(seq)
    pages = max(1, (N + BC - 1) // BC + 1)
    kv = torch.zeros((pages, 2, BC, HKV * D), dtype=torch.bfloat16, device=dev)
    prompt_pair = prompt_pair or pair
    h0 = torch.zeros(H, dtype=torch.bfloat16, device=dev)
    for i in range(0, prompt_len):
        mtp_step(es[i], h0 if i == 0 else hs[i if prompt_pair == 'same' else i - 1], i, kv, a)
    ngen = [0] * maxdraft
    nacc = [0] * maxdraft
    rounds = 0
    accepts = []
    p = prompt_len
    while p + 1 < N:
        snap = kv.clone()
        rounds += 1
        drafts = []
        hprev_target = hs[p if pair == 'same' else p - 1]
        hn, raw = mtp_step(es[p], hprev_target, p, kv, a)
        logits = hn.float() @ a['lm_head'].T
        drafts.append(int(logits.argmax()))
        k = 1
        while len(drafts) < maxdraft and p + len(drafts) < N:
            d = drafts[-1]
            if d != seq[p + len(drafts)]:
                break
            k += 1
            nxt = p + len(drafts)
            hn, raw = mtp_step(es[nxt], hn, nxt, kv, a)
            logits = hn.float() @ a['lm_head'].T
            drafts.append(int(logits.argmax()))
        ng = min(maxdraft, N - (p + 1))
        accepted = 0
        for j in range(ng):
            ngen[j] += 1
            if drafts[j] == seq[p + 1 + j]:
                nacc[j] += 1
                accepted += 1
            else:
                break
        accepts.append(accepted)
        kv.copy_(snap)
        for i in range(p, min(p + accepted + 1, N)):
            mtp_step(es[i], h0 if i == 0 else hs[i if pair == 'same' else i - 1], i, kv, a)
        p += accepted + 1
    return {
        'rounds': rounds, 'ngen': ngen, 'nacc': nacc,
        'rates': [nacc[i] / rounds if rounds else None for i in range(maxdraft)],
        'rates_generated': [nacc[i] / ngen[i] if ngen[i] else None for i in range(maxdraft)],
        'accepted_total': sum(nacc), 'generated_total': sum(ngen),
        'accepts': accepts,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trace')
    ap.add_argument('--out', default=None)
    ap.add_argument('--model', default='/data/junda/hf/Qwen3.5-2B')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--pair', choices=['prev', 'same'], default='prev')
    ap.add_argument('--prompt-pair', choices=['prev', 'same'], default=None)
    ap.add_argument('--quant-head', action='store_true',
                    help='apply the board draft head MXFP8 rounding to lm_head')
    args = ap.parse_args()
    out = args.out or os.path.join(args.trace, 'hf_mtp.json')
    pt = json.load(open(os.path.join(args.trace, 'prompt_tokens.json')))['tokens']
    ct = json.load(open(os.path.join(args.trace, 'completion.json')))['tokens']
    seq = pt + ct
    print('sequence', len(seq), 'prompt', len(pt), 'gen', len(ct), flush=True)
    from transformers import Qwen3_5ForConditionalGeneration
    t = time.time()
    m = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map='auto', low_cpu_mem_usage=True)
    print('model loaded', time.time() - t, flush=True)
    ids = torch.tensor([seq], dtype=torch.long, device=m.device)
    with torch.inference_mode():
        o = m.model.language_model(input_ids=ids, use_cache=False)
        hs = o.last_hidden_state[0].contiguous()
        emb = m.model.language_model.embed_tokens.weight
        es = emb[torch.tensor(seq, device=emb.device)].contiguous()
        lm = m.lm_head.weight.detach()
    print('target forward done', time.time() - t, hs.shape, flush=True)
    dev = torch.device(args.device)
    hs_cpu = hs.cpu(); es_cpu = es.cpu(); lm_cpu = lm.cpu()
    del m, o, hs, es, lm
    torch.cuda.empty_cache()
    if args.quant_head:
        lm_cpu = dequant_mxfp8(*quant_mxfp8(lm_cpu))
        print('lm_head quantized to MXFP8', flush=True)
    a = load_mtp(args.model, dev)
    a['lm_head'] = lm_cpu.to(dev)
    hs = hs_cpu.to(dev); es = es_cpu.to(dev)
    print('mtp weights ready', time.time() - t, flush=True)
    res = replay(seq, hs, es, a, dev, len(pt), args.pair, args.prompt_pair)
    res['pair'] = args.pair
    res['prompt_pair'] = args.prompt_pair or args.pair
    res['seq_len'] = len(seq); res['prompt_len'] = len(pt)
    res['quant_head'] = args.quant_head
    json.dump(res, open(out, 'w'), indent=1)
    print(json.dumps({k: res[k] for k in (
        'rounds', 'rates', 'rates_generated', 'accepted_total',
        'generated_total', 'pair', 'prompt_pair')}, indent=1), flush=True)


if __name__ == '__main__':
    main()
