#!/usr/bin/env python3
"""Official-transformers reference for Inkling-2-Mini (text path).

The checkpoint ships mixed NVFP4/MXFP8 experts. transformers 5.24.1 has the
official `inkling2_loop_text` conversion mapping (including
Inkling2LoopDequantizeExperts), but its AutoHfQuantizer rejects the
`quant_method: modelopt` metadata. We therefore load the official model code
with the quantization metadata stripped; the conversion mapping still
dequantizes the experts exactly as the official loader does.

Usage:
  python tools/gpu_ref.py run   --out ref/run1 [--prompt ...] [--max-new 0]
  python tools/gpu_ref.py ppl   --out ref/ppl1 --file ... --chunks 3 --ctx 512
"""
import argparse, json, os, sys, time
import torch

MODEL = "/data/junda/hf/Inkling-2-Mini"


def load_text_model(gpu="cuda:0", max_gpu_gib=22, cpu_gib=400, eager=True, use_quant_loader=False):
    from transformers import AutoConfig
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM
    cfg = AutoConfig.from_pretrained(MODEL)
    tc = cfg.text_config
    # strip the unsupported quant metadata (experts are dequantized by the
    # official conversion mapping registered for inkling2_loop_text)
    tc.quantization_config = None
    cfg.quantization_config = None
    if eager:
        tc._attn_implementation = "eager"
    torch_dtype = torch.bfloat16
    gpu_index = int(gpu.split(":", 1)[1]) if gpu.startswith("cuda:") else 0
    max_memory = {gpu_index: f"{max_gpu_gib}GiB", "cpu": f"{cpu_gib}GiB"}
    if gpu == "cpu":
        device_map = "cpu"
        max_memory = {"cpu": f"{cpu_gib}GiB"}
    else:
        device_map = "auto"  # let accelerate offload when the bf16 experts exceed VRAM
    t0 = time.time()
    model = Inkling2LoopForCausalLM.from_pretrained(
        MODEL, config=tc, dtype=torch_dtype, device_map=device_map,
        max_memory=max_memory, low_cpu_mem_usage=True,
    )
    model.eval()
    print(f"loaded in {time.time()-t0:.1f}s", flush=True)
    return model, tc


def get_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)


def encode_chat(tok, messages, add_generation_prompt=True):
    enc = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=add_generation_prompt,
                                  return_dict=True, return_tensors="pt")
    return enc["input_ids"]


@torch.no_grad()
def capture_forward(model, ids):
    """Run one teacher-forced forward and capture every intermediate state.

    The official `Inkling2LoopTextModel` does not populate `output_hidden_states`
    (its custom forward returns only the last hidden state), so we hook the
    decoder layers. The 12 loop layers (6..17) are called 3x each; hook order is
    exactly the application order: pre-loop 0..5, pass1 6..17, pass2 6..17,
    pass3 6..17, post-loop 18..23 => 48 applications.

    Returns a dict with:
      embed   [1,T,H]     normed embedding (= input of app 0)
      apps    [48,1,T,H]  output after each layer application
      final   [1,T,H]     normed output after final_input (lm_head input)
      logits  [1,T,V]     fp32 logits
    """
    text = model.model
    apps = []
    final_holder = {}

    def app_hook(module, inp, out):
        apps.append(out.detach())

    def norm_hook(module, inp, out):
        final_holder["h"] = out.detach()

    handles = [layer.register_forward_hook(app_hook) for layer in text.layers]
    handles.append(text.norm.register_forward_hook(norm_hook))
    try:
        out = model(input_ids=ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    embed = text.embed_tokens(ids).detach()
    if len(apps) != 48:
        raise RuntimeError(f"expected 48 layer applications, got {len(apps)}")
    return {
        "embed": embed,
        "apps": torch.stack(apps, dim=0),
        "final": final_holder["h"],
        "logits": out.logits.float(),
    }


def cmd_run(args):
    tok = get_tokenizer()
    model, tc = load_text_model(args.gpu, args.max_gpu_gib, args.cpu_gib)
    if args.prompt is not None:
        messages = [{"role": "user", "content": args.prompt}]
        ids = encode_chat(tok, messages, add_generation_prompt=True).to(model.device)
    else:
        ids = torch.tensor([[200000, 200001, 200002, 200003]], dtype=torch.long, device=model.device)
    print("input ids", ids.shape, ids[0, :16].tolist(), flush=True)
    t0 = time.time()
    cap = capture_forward(model, ids)
    dt = time.time() - t0
    logits = cap["logits"]
    os.makedirs(args.out, exist_ok=True)
    # HF-convention 49-entry list: [embed, app0 .. app47]; final norm saved apart.
    states = torch.cat([cap["embed"].unsqueeze(0), cap["apps"]], dim=0)  # [49,1,T,H]
    torch.save({"input_ids": ids.cpu(), "logits": logits.cpu(),
                "states": states.cpu(), "final": cap["final"].cpu()},
               os.path.join(args.out, "forward.pt"))
    # MTP target_layer_ids in the HF hidden-states convention (state 48 == final).
    for i in (5, 23, 41):
        torch.save(states[i].cpu(), os.path.join(args.out, f"mtp_hs_{i}.pt"))
    torch.save(cap["final"].cpu(), os.path.join(args.out, "mtp_hs_48.pt"))
    nxt = int(logits[0, -1].argmax())
    print(f"forward {dt:.1f}s logits={tuple(logits.shape)} next_token={nxt} "
          f"text={tok.decode([nxt])!r}", flush=True)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"input_len": int(ids.shape[1]), "seconds": dt,
                   "next_token": nxt, "next_text": tok.decode([nxt]),
                   "applications": int(cap["apps"].shape[0]),
                   "mtp_capture": [5, 23, 41, 48]}, f, ensure_ascii=False, indent=1)


def cmd_ppl(args):
    tok = get_tokenizer()
    model, tc = load_text_model(args.gpu, args.max_gpu_gib, args.cpu_gib)
    text = open(args.file, encoding="utf-8").read()
    ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    ctx = args.ctx
    total_nll, total_tok = 0.0, 0
    per_chunk = []
    for c in range(args.chunks):
        chunk = ids[:, c * ctx:(c + 1) * ctx]
        if chunk.shape[1] < 2:
            break
        chunk = chunk.to(model.device)
        with torch.no_grad():
            out = model(input_ids=chunk, use_cache=False)
        logits = out.logits.float()
        # next-token loss
        shift_logits = logits[:, :-1, :]
        shift_labels = chunk[:, 1:]
        nll = torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            shift_labels.reshape(-1), reduction="sum")
        n = shift_labels.numel()
        total_nll += float(nll)
        total_tok += n
        ppl = float(torch.exp(nll / n))
        per_chunk.append({"chunk": c, "tokens": n, "nll": float(nll), "ppl": ppl})
        print(f"chunk {c}: tokens={n} nll={float(nll):.4f} ppl={ppl:.5f}", flush=True)
    res = {"file": args.file, "ctx": ctx, "chunks": len(per_chunk),
           "tokens": total_tok, "ppl": float(torch.exp(torch.tensor(total_nll / total_tok))),
           "per_chunk": per_chunk}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "ppl.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


def cmd_all(args):
    """Load the model once: capture teacher-forced states/logits, then PPL."""
    tok = get_tokenizer()
    model, tc = load_text_model(args.gpu, args.max_gpu_gib, args.cpu_gib)
    os.makedirs(args.out, exist_ok=True)

    messages = [{"role": "user", "content": args.prompt}]
    ids = encode_chat(tok, messages, add_generation_prompt=True).to(model.device)
    print("input ids", ids.shape, ids[0, :16].tolist(), flush=True)
    t0 = time.time()
    cap = capture_forward(model, ids)
    dt = time.time() - t0
    logits = cap["logits"]
    states = torch.cat([cap["embed"].unsqueeze(0), cap["apps"]], dim=0)
    torch.save({"input_ids": ids.cpu(), "logits": logits.cpu(),
                "states": states.cpu(), "final": cap["final"].cpu()},
               os.path.join(args.out, "forward.pt"))
    for i in (5, 23, 41):
        torch.save(states[i].cpu(), os.path.join(args.out, f"mtp_hs_{i}.pt"))
    torch.save(cap["final"].cpu(), os.path.join(args.out, "mtp_hs_48.pt"))
    nxt = int(logits[0, -1].argmax())
    print(f"forward {dt:.1f}s logits={tuple(logits.shape)} next_token={nxt} "
          f"text={tok.decode([nxt])!r}", flush=True)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"input_len": int(ids.shape[1]), "seconds": dt,
                   "next_token": nxt, "next_text": tok.decode([nxt]),
                   "applications": int(cap["apps"].shape[0]),
                   "mtp_capture": [5, 23, 41, 48]}, f, ensure_ascii=False, indent=1)

    text = open(args.file, encoding="utf-8").read()
    tids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    total_nll, total_tok, per_chunk = 0.0, 0, []
    for c in range(args.chunks):
        chunk = tids[:, c * args.ctx:(c + 1) * args.ctx]
        if chunk.shape[1] < 2:
            break
        chunk = chunk.to(model.device)
        with torch.no_grad():
            out = model(input_ids=chunk, use_cache=False)
        lg = out.logits.float()
        nll = torch.nn.functional.cross_entropy(
            lg[:, :-1, :].reshape(-1, lg.shape[-1]),
            chunk[:, 1:].reshape(-1), reduction="sum")
        n = chunk[:, 1:].numel()
        total_nll += float(nll); total_tok += n
        ppl = float(torch.exp(nll / n))
        per_chunk.append({"chunk": c, "tokens": n, "nll": float(nll), "ppl": ppl})
        print(f"ppl chunk {c}: tokens={n} nll={float(nll):.4f} ppl={ppl:.5f}", flush=True)
        del out, lg
    res = {"file": args.file, "ctx": args.ctx, "tokens": total_tok,
           "ppl": float(torch.exp(torch.tensor(total_nll / max(total_tok, 1)))), "per_chunk": per_chunk}
    with open(os.path.join(args.out, "ppl.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "ppl", "all"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--gpu", default="cuda:0")
        p.add_argument("--max-gpu-gib", type=int, default=22)
        p.add_argument("--cpu-gib", type=int, default=400)
        if name in ("run", "all"):
            p.add_argument("--prompt", default="用三句话解释为什么天空是蓝色的。")
        if name in ("ppl", "all"):
            p.add_argument("--file", default="/data/junda/work/vocab/ppl_zh.txt")
            p.add_argument("--chunks", type=int, default=3)
            p.add_argument("--ctx", type=int, default=512)
    args = ap.parse_args()
    if args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "ppl":
        cmd_ppl(args)
    else:
        cmd_all(args)


if __name__ == "__main__":
    main()
