from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from prepare_dit_adaln import adaln_plan_name, prepare
from minimax_h3_axera_fp8block import step_adaln


@pytest.mark.parametrize("final_layer", ["stream", "host"])
def test_precompute_matches_runtime_and_rejects_unknown_schedule(tmp_path, monkeypatch, final_layer):
    monkeypatch.setenv("SGLANG_AXERA_DIT_FINAL_LAYER", final_layer)
    generator = torch.Generator().manual_seed(9)

    def weight(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.bfloat16)

    layers = []
    (tmp_path / "blocks").mkdir()
    for index in range(50):
        matrix, bias = weight(72, 8), weight(72)
        save_file({"adaln_w": matrix, "adaln_b": bias}, tmp_path / f"blocks/block{index}.pt")
        layers.append(SimpleNamespace(axera_fp8_adaln_w=matrix.float(), axera_fp8_adaln_b=bias.float()))
    table, final, bias = weight(1025, 8).float(), weight(8, 8), weight(8)
    save_file({"adaln_t_table": table, "final.adaln_w": final, "final.adaln_b": bias}, tmp_path / "shared.pt")
    root = tmp_path / "adaln-5s"
    prepare(tmp_path, root)
    assert len(list(root.glob("*.st"))) == 8
    assert (root / "READY").read_text().strip() == "2"
    for slots in (torch.tensor([0, 0.999, 0.999]), torch.zeros(3), torch.tensor([0.07692307233810425, 0.25, 0.999])):
        assert (root / adaln_plan_name(slots)).is_file()
        live = SimpleNamespace(
            axera_fp8_plan_dir=None,
            axera_fp8_t_table=table,
            axera_fp8_final_adaln_w=final.float(),
            axera_fp8_final_adaln_b=bias.float(),
            blocks=layers,
        )
        emb, blocks, shift, scale = step_adaln(live, slots, "cpu")
        other, packed, actual_shift, actual_scale = step_adaln(SimpleNamespace(axera_fp8_plan_dir=root), slots, "cpu")
        expected_dtype = torch.float32 if final_layer == "host" else torch.bfloat16
        assert actual_shift.dtype == actual_scale.dtype == expected_dtype
        assert (
            torch.equal(emb, other)
            and torch.equal(shift.to(expected_dtype), actual_shift)
            and torch.equal(scale.to(expected_dtype), actual_scale)
        )
        for expected, actual in zip(blocks, packed, strict=True):
            assert all(torch.equal(left, right) for left, right in zip(expected, actual, strict=True))
    with pytest.raises(ValueError, match="No precompiled"):
        step_adaln(SimpleNamespace(axera_fp8_plan_dir=root), torch.tensor([0.1, 0.2, 0.3]), "cpu")
