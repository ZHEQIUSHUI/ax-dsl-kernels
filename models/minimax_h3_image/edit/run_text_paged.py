"""CRUN the paged text encoder against the GPU golden.

Cases:
  text_long3   600-token pure text, 3 pages, vs hidden_states[50]
  e1_one_ref   1040 tokens incl. one 1024-token vision block
  e2_two_refs  2080 tokens incl. two vision blocks
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/sglang_axera/python")
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/sgl-kernel-axera/python")
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/axnn")
# Local patched copy must win over sgl-kernel-axera/python/h3_text_kernels.
sys.path.insert(0, str(HERE))

RELEASE = Path("/data/junda/work/qsmall/h3img/release/MiniMax-H3-Image-AX8860/text_encoder")


def stats(got, want):
    got, want = got.double().flatten(), want.double().flatten()
    norm_got = got.square().sum().sqrt()
    norm_want = want.square().sum().sqrt()
    return {
        "cos": ((got * want).sum() / (norm_got * norm_want)).item(),
        "rel_l2": ((got - want).norm() / norm_want).item(),
        "max_abs": (got - want).abs().max().item(),
        "rms_got": got.square().mean().sqrt().item(),
        "rms_want": want.square().mean().sqrt().item(),
    }


def load_case(name: str):
    if name == "text_long3":
        d = ROOT / "golden" / "out" / "text_long3"
        ids = torch.load(d / "input_ids.pt", weights_only=True).reshape(-1)
        gold = torch.load(d / "hidden_states_50.pt", weights_only=True)[0]
        pos = torch.zeros((ids.numel(), 3), dtype=torch.int64)
        pos[:, 0] = torch.arange(ids.numel())
        pos[:, 1] = pos[:, 0]
        pos[:, 2] = pos[:, 0]
        return d, ids, pos, gold, None, None
    d = ROOT / "golden" / "out" / name
    ids = torch.load(d / "input_ids.pt", weights_only=True).reshape(-1)
    pos = torch.load(d / "text_mrope_positions.pt", weights_only=True)
    gold = torch.load(d / "prompt_embeds.pt", weights_only=True)[0]
    mm = torch.load(d / "mm_token_type_ids.pt", weights_only=True).reshape(-1)
    vrows = torch.nonzero(mm == 1, as_tuple=False).reshape(-1)
    merger = torch.load(d / "vision_merger.pt", weights_only=True)
    ds = [torch.load(d / f"vision_deepstack_{i}.pt", weights_only=True) for i in range(3)]
    return d, ids, pos, gold, vrows, (merger, ds)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="text_long3")
    ap.add_argument("--layers", type=int, default=50)
    ap.add_argument("--core-num", type=int, default=4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--weights", choices=("release", "native"), default="release")
    ap.add_argument("--axmodels", default=str(ROOT / "build" / "text_axmodels_v2"))
    ap.add_argument("--max-pages", type=int, default=0,
                    help="run only this many leading pages; compare that causal prefix")
    ap.add_argument("--start-layer", type=int, default=0)
    ap.add_argument("--end-layer", type=int, default=None)
    ap.add_argument("--init-hidden", default=None,
                    help="saved [S,5120] hidden state to use as the start-layer input")
    ap.add_argument("--save-snapshots", default=None,
                    help="save all per-layer outputs through --end-layer to this .pt")
    ap.add_argument("--checkpoint", default=None,
                    help="atomically save {hidden,next_layer} after every completed layer")
    ap.add_argument("--resume", action="store_true",
                    help="resume --checkpoint from its next_layer with its saved hidden state")
    args = ap.parse_args()

    os.environ.setdefault("RUN_MODE", "CRUN")
    import axnn.dsl as ax
    ax.init(chip_num=1, core_num=args.core_num)

    from h3_text_paged import H3TextPagedRunner, ReleaseTextWeights

    d, ids, pos, gold, vrows, vision = load_case(args.case)
    layer_gold = d / f"hidden_states_{args.layers}.pt"
    metric_layer = args.layers
    if layer_gold.exists():
        gold = torch.load(layer_gold, weights_only=True)[0]
    else:
        # Smoke runs at an intermediate depth still target the saved layer-50
        # oracle; name the metric so that this is not mistaken for layer N.
        metric_layer = 50
    full_tokens = int(ids.numel())
    prefix_rows = full_tokens
    resume_state = None
    if args.resume:
        if not args.checkpoint:
            raise SystemExit("--resume requires --checkpoint")
        resume_state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if int(resume_state.get("full_tokens", -1)) != full_tokens:
            raise SystemExit("checkpoint token count does not match this case")
        if args.max_pages:
            raise SystemExit("--resume is supported only for full-sequence runs")
        args.start_layer = int(resume_state["next_layer"])
        if args.start_layer >= args.layers:
            raise SystemExit(f"checkpoint is already complete through layer {args.start_layer}")
        print(f"[resume] layer {args.start_layer} from {args.checkpoint}", flush=True)
    if args.max_pages:
        prefix_rows = min(full_tokens, args.max_pages * 256)
        ids = ids[:prefix_rows]
        pos = pos[:prefix_rows]
        gold = gold[:prefix_rows]
        if vrows is not None:
            keep = vrows < prefix_rows
            vrows = vrows[keep]
            merger, ds = vision
            merger = merger[: int(keep.sum())]
            ds = [value[: int(keep.sum())] for value in ds]
            vision = (merger, ds)
    if args.weights == "native":
        from h3img_text.native_weights import NativeTextWeights
        weights = NativeTextWeights("/data/junda/hf/MiniMax-H3-Image/text_encoder")
    else:
        weights = ReleaseTextWeights(RELEASE)
    runner = H3TextPagedRunner(weights, num_layers=args.layers,
                               core_num=args.core_num, device="cpu",
                               axmodel_dir=args.axmodels)
    end_layer = args.layers if args.end_layer is None else args.end_layer
    init_hidden = None
    if resume_state is not None:
        init_hidden = resume_state["hidden"]
        if tuple(init_hidden.shape) != (full_tokens, 5120):
            raise SystemExit(f"bad checkpoint hidden shape {tuple(init_hidden.shape)}")
    elif args.init_hidden:
        init_hidden = torch.load(args.init_hidden, weights_only=True)
        if isinstance(init_hidden, dict):
            init_hidden = init_hidden["hidden"]
        init_hidden = init_hidden[:prefix_rows]

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else None
    def save_checkpoint(next_layer, hidden):
        if checkpoint_path is None:
            return
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
        torch.save({"hidden": hidden.to(torch.bfloat16), "next_layer": int(next_layer),
                    "full_tokens": full_tokens, "case": args.case}, tmp)
        tmp.replace(checkpoint_path)
        print(f"[checkpoint] layer {next_layer}/{args.layers} -> {checkpoint_path}", flush=True)
    snapshot_layers = set(range(args.start_layer, end_layer))
    t0 = time.time()
    if vision is not None:
        merger, ds = vision
    else:
        merger = ds = None
    hidden = runner.encode(ids, pos, vision_rows=vrows, vision_features=merger,
                           deepstack_features=ds, rope_rows=8192,
                           start_layer=args.start_layer, end_layer=end_layer,
                           initial_hidden=init_hidden,
                           snapshot_layers=snapshot_layers,
                           layer_callback=save_checkpoint)
    seconds = time.time() - t0
    got = hidden.float()
    want = gold.float()
    result = {
        "case": args.case,
        "layers": args.layers,
        "layer_start": args.start_layer,
        "layer_end": end_layer,
        "tokens": int(ids.numel()),
        "full_tokens": full_tokens,
        "prefix_rows": prefix_rows,
        "pages": (int(ids.numel()) + 255) // 256,
        "rope_rows": 8192,
        "axmodels": str(Path(args.axmodels)),
        "seconds": seconds,
        (f"vs_gpu_hidden{metric_layer}" if metric_layer == args.layers
         else f"vs_gpu_hidden{metric_layer}_after_{args.layers}_layers"): stats(got, want),
    }
    out = Path(args.out) if args.out else ROOT / "logs" / f"crun_text_{args.case}_{args.layers}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    torch.save({"hidden": hidden.to(torch.bfloat16), "ids": ids,
                "layer_start": args.start_layer, "layer_end": end_layer},
               out.with_suffix(".pt"))
    if args.save_snapshots:
        snap = {key: value.to(torch.bfloat16) for key, value in runner.last_snapshots.items()}
        torch.save(snap, args.save_snapshots)
    print("RESULT", json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
