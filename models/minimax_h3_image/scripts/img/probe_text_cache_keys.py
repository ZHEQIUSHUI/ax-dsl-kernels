"""Compute board-side BRUN cache keys for the three text kernels."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embed", default="/root/h3img/text_payload/embed_bf16.safetensors")
    parser.add_argument("--out", default=str(HERE.parent / "output" / "board_text_cache_keys.json"))
    args = parser.parse_args()
    os.environ["RUN_MODE"] = "BRUN"

    import axnn.dsl as ax
    from axnn.dsl.builder_ import KernelBuilder

    ax.init(chip_num=1, core_num=4)
    ax.init_session()
    records = []

    def probe(self, *launch_args, **launch_kwargs):
        self.process_io(*launch_args, **launch_kwargs)
        key = self.gen_cache_key()
        from axnn.dsl.ctx import ctx as dsl_ctx

        chip_ctx = dsl_ctx.sub_ctxs[dsl_ctx.chip_id][-1]
        signature = {
            "inputs": [
                [list(chip_ctx.inputs[name].shape), str(chip_ctx.inputs[name].dtype)]
                for name in chip_ctx.input_names
            ],
            "outputs": [
                [list(chip_ctx.outputs[name].shape), str(chip_ctx.outputs[name].dtype)]
                for name in chip_ctx.output_names
            ],
        }
        from key_debug import describe, dump

        dump(self)
        records.append(
            {
                "kernel": self.func.__name__,
                "key": key,
                "signature": signature,
                "components": describe(self),
            }
        )

    KernelBuilder.infer_by_brun = probe
    from run_text_npu import TarLayerCheckpoint
    from h3img_text.h3_text_llm_axera import H3TextLLMAxera

    ids = torch.tensor(json.loads(os.environ["H3IMG_TEXT_IDS"]), dtype=torch.int64)
    checkpoint = TarLayerCheckpoint(args.embed)
    runner = H3TextLLMAxera(checkpoint, num_layers=1, device="axera", core_num=4, resident_layers=1)
    runner.encode(ids)
    unique = {}
    for row in records:
        unique[(row["kernel"], json.dumps(row["signature"], sort_keys=True))] = row
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"models": list(unique.values())}, indent=1) + "\n")
    print("CACHE_KEYS", json.dumps(list(unique.values()), indent=1), flush=True)
    ax.finalize()


if __name__ == "__main__":
    main()
