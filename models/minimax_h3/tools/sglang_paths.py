"""Locate H3 serving sources in a checkout or an installed SGLang wheel."""

from importlib.util import find_spec
from pathlib import Path


def text_encoder_directory() -> Path:
    package = Path(__file__).resolve().parents[2] / "sglang_axera/python/sglang"
    if not package.is_dir():
        # Inspect the top-level package without importing SGLang's serving
        # dependencies into the standalone compilation tools.
        spec = find_spec("sglang")
        if spec is None or not spec.submodule_search_locations:
            raise ModuleNotFoundError("Install the matching sglang_axera wheel to use the H3 tools")
        package = Path(next(iter(spec.submodule_search_locations)))
    return package / "multimodal_gen/runtime/models/encoders/minimax_h3_qwen3vl_axera"
