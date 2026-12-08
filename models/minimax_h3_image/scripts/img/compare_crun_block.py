"""Re-score a saved DiT-block CRUN output against the exact-payload GPU block."""

from __future__ import annotations

import json

import torch
import torch.nn.functional as F

from payload_io import ROOT


def main() -> None:
    dump = ROOT / "crun_out" / "dit_block0"
    got = torch.load(dump / "output.pt", map_location="cpu", weights_only=True)[:1075].float()
    expected = torch.load(ROOT / "ref" / "1024_block0_nvfp4.pt", map_location="cpu", weights_only=True)["output"]
    want = expected.float()
    result = {
        "block": 0,
        "cos": F.cosine_similarity(got.flatten(), want.flatten(), dim=0).item(),
        "rel_l2": ((got - want).norm() / want.norm()).item(),
        "image_only_cos": F.cosine_similarity(got[51:].flatten(), want[51:].flatten(), dim=0).item(),
        "image_only_rel_l2": ((got[51:] - want[51:]).norm() / want[51:].norm()).item(),
    }
    prior_path = ROOT / "logs" / "crun_dit_block0.json"
    prior = json.loads(prior_path.read_text()) if prior_path.exists() else {}
    result["seconds"] = prior.get("seconds")
    result["simulator_cycles"] = prior.get("simulator_cycles")
    result["graph_info"] = prior.get("graph_info")
    prior_path.write_text(json.dumps(result, indent=1))
    print("RESULT", json.dumps({key: result[key] for key in result if key != "graph_info"}, indent=1))


if __name__ == "__main__":
    main()
