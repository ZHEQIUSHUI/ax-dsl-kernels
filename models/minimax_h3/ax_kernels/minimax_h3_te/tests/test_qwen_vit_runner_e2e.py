# SPDX-License-Identifier: Apache-2.0
"""End-to-end PYRUN test: the Qwen3VLDSLVisionRunner against the reference tower.

Runs the whole 27-block tower through the DSL runner (PYRUN emulation on the
host) and compares the merger + three deepstack outputs + final hidden stream
against ``axmodels_hub/minimax_h3_text_encoder/h3_vision_model.py`` — the
deployment reference. This exercises everything the kernel-level PYRUN tests
do not: the vendored bilinear pos-embed interpolation, the vision RoPE
tables, the checkpoint-format weight extraction, and the block/tap/merger
orchestration (deepstack after blocks 8/16/24, main merger
``postshuffle_norm=False`` vs deepstack ``True``).

The grid is shrunk to ``(1, 16, 24)`` = 384 patches so the emulated tower
finishes in minutes while still covering multiple query tiles.
"""

from pathlib import Path

import torch

import axnn.dsl as ax

from ax_kernels.minimax_h3_te import qwen_vit_kernels as K
from ax_kernels.minimax_h3_te.runner import Qwen3VLDSLVisionRunner
from ax_kernels.minimax_h3_te.workload import HIDDEN
from ax_kernels.minimax_h3_te.workload import OUT_HIDDEN
from ax_kernels.minimax_h3_te.workload import PATCH_PIXELS

_REF_DIR = Path(__file__).resolve().parents[7] / "axmodels_hub" / "minimax_h3_text_encoder"


def _rel(got, ref):
    got, ref = got.float(), ref.float()
    return ((got - ref).norm() / ref.norm()).item()


def _tower_state_dict(tower, pos_w):
    """Flatten a reference ``H3VisionTower`` into checkpoint name layout."""
    sd = {
        "patch_embed.proj.weight": tower.patch_embed.weight.data.reshape(HIDDEN, PATCH_PIXELS),
        "patch_embed.proj.bias": tower.patch_embed.bias.data,
        "pos_embed.weight": pos_w,  # raw learned table; the runner interpolates
    }
    for i, blk in enumerate(tower.blocks):
        pre = f"blocks.{i}"
        sd[f"{pre}.attn.qkv.weight"] = blk.attn.qkv.weight.data
        sd[f"{pre}.attn.qkv.bias"] = blk.attn.qkv.bias.data
        sd[f"{pre}.attn.proj.weight"] = blk.attn.proj.weight.data
        sd[f"{pre}.attn.proj.bias"] = blk.attn.proj.bias.data
        sd[f"{pre}.norm1.weight"] = blk.norm1.weight.data
        sd[f"{pre}.norm1.bias"] = blk.norm1.bias.data
        sd[f"{pre}.norm2.weight"] = blk.norm2.weight.data
        sd[f"{pre}.norm2.bias"] = blk.norm2.bias.data
        sd[f"{pre}.mlp.linear_fc1.weight"] = blk.mlp.linear_fc1.weight.data
        sd[f"{pre}.mlp.linear_fc1.bias"] = blk.mlp.linear_fc1.bias.data
        sd[f"{pre}.mlp.linear_fc2.weight"] = blk.mlp.linear_fc2.weight.data
        sd[f"{pre}.mlp.linear_fc2.bias"] = blk.mlp.linear_fc2.bias.data
    for tag, merger in (("merger", tower.merger),) + tuple(
        (f"deepstack_merger_list.{i}", m) for i, m in enumerate(tower.deepstack_merger_list)
    ):
        sd[f"{tag}.norm.weight"] = merger.norm.weight.data
        sd[f"{tag}.norm.bias"] = merger.norm.bias.data
        sd[f"{tag}.linear_fc1.weight"] = merger.linear_fc1.weight.data
        sd[f"{tag}.linear_fc1.bias"] = merger.linear_fc1.bias.data
        sd[f"{tag}.linear_fc2.weight"] = merger.linear_fc2.weight.data
        sd[f"{tag}.linear_fc2.bias"] = merger.linear_fc2.bias.data
    return sd


def test_runner_end_to_end_pyrun():
    import sys

    sys.path.insert(0, str(_REF_DIR))
    from h3_vision_model import H3VisionTower

    torch.manual_seed(7)
    ax.init(chip_num=1, core_num=4)
    for name in (
        "minimax_h3_qwen_vit_embed",
        "minimax_h3_qwen_vit_attn_proj",
        "minimax_h3_qwen_vit_attn_out",
        "minimax_h3_qwen_vit_mlp",
        "minimax_h3_qwen_vit_merger",
    ):
        getattr(K, name).run_mode = ax.RunMode.PYRUN

    grid = (1, 16, 24)
    pos_w = (torch.randn(2304, HIDDEN) * 0.02).to(torch.bfloat16)
    tower = H3VisionTower(pos_w, grid).to(torch.bfloat16)
    # Scale projections down like the kernel-level tests: default Linear init
    # drives large attention logits whose bf16 rounding swamps the comparison.
    for mod in tower.modules():
        if isinstance(mod, (torch.nn.Linear, torch.nn.Conv3d)):
            mod.weight.data.mul_(0.02)
            if mod.bias is not None:
                mod.bias.data.mul_(0.02)

    pixel = (torch.randn(384, PATCH_PIXELS) * 0.5).to(torch.bfloat16)
    with torch.no_grad():
        ref_cat = tower(pixel)  # [96, 5120*4] merger then 3 deepstack
    ref_merger = ref_cat[:, :OUT_HIDDEN]
    ref_deep = [ref_cat[:, OUT_HIDDEN * (i + 1) : OUT_HIDDEN * (i + 2)] for i in range(3)]
    ref_hidden = None
    # final hidden stream: replay the tower blocks manually (block output)
    x = pixel.view(-1, 3, 2, 16, 16)
    x = tower.patch_embed(x).view(-1, HIDDEN)
    x = x + tower.pos_embeds
    for layer_num, blk in enumerate(tower.blocks):
        x = blk(x, tower.rotary_cos, tower.rotary_sin)
        if layer_num == 26:
            ref_hidden = x.clone()

    runner = Qwen3VLDSLVisionRunner(_tower_state_dict(tower, pos_w), grid_thw=grid, core_num=4)
    with torch.no_grad():
        got_merger, got_deep = runner.encode(pixel[None].contiguous())
    got_hidden = runner.hidden_a[0]

    rel_m = _rel(got_merger[0], ref_merger)
    rel_h = _rel(got_hidden, ref_hidden)
    rels_d = [_rel(got_deep[i][0], ref_deep[i]) for i in range(3)]
    print("e2e rel: merger %.2e hidden %.2e deep %s" % (rel_m, rel_h, ["%.2e" % r for r in rels_d]))
    assert rel_m < 3e-2, ("merger", rel_m)
    assert rel_h < 3e-2, ("hidden", rel_h)
    for i, rel in enumerate(rels_d):
        assert rel < 3e-2, (f"deepstack{i}", rel)
    print("e2e rel: merger %.2e hidden %.2e deep %s" % (rel_m, rel_h, ["%.2e" % r for r in rels_d]))
