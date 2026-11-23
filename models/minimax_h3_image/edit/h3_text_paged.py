"""Paged 256-token runner for the MiniMax-H3-Image Qwen3-VL text encoder.

Layer-major, page-minor execution:

    for layer in 0..49:
        for page in 0..P-1:
            attention(page; history pages 0..page-1, current page)
            mlp(page)

Layer-major order lets every layer reuse one 32-page KV cache: layer l
rewrites every page before reading it, and layer l+1 then overwrites the same
pages.  50 per-layer caches are unnecessary and would multiply DDR by 50.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch

BF16 = torch.bfloat16
PAGE = 256
KV_HEADS = 8
HEAD_DIM = 128
CAPACITY_PAGES = 32
HIDDEN = 5120
MROPE_SECTION = (24, 20, 20)
ROPE_THETA = 5_000_000.0


def _u8_fp4(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.float4_e2m1fn_x2)


def _u8_fp8(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.float8_e4m3fn)


class ReleaseTextWeights:
    """Read the released NVFP4 layer safetensors without requantizing."""

    def __init__(self, root: str | Path):
        from safetensors.torch import load_file
        self.root = Path(root)
        self._embed = None
        self._layers: dict[int, dict] = {}
        self.records = json.loads((self.root / "layer_manifest.json").read_text())

    def embed_table(self):
        from safetensors.torch import load_file
        if self._embed is None:
            sd = load_file(str(self.root / "embed_bf16.safetensors"))
            weight = sd.get("embed_tokens.weight", sd.get("model.language_model.embed_tokens.weight", sd.get("weight")))
            if weight is None:
                key = next(k for k in sd if k.endswith("embed_tokens.weight"))
                weight = sd[key]
            self._embed = (weight.to(torch.bfloat16).contiguous().clone(), None)
        return self._embed

    def layer_weights(self, index: int) -> dict[str, dict[str, torch.Tensor]]:
        from safetensors.torch import load_file
        if index not in self._layers:
            sd = load_file(str(self.root / "layers" / f"layer_{index:03d}.safetensors"))
            attention, mlp = {}, {}
            for key, value in sd.items():
                group, name = key.split(".", 1)
                # safetensors tensors share one shard allocation and can start
                # at non-NVFP4-aligned offsets.  AXNN requires standalone
                # aligned storage for packed weight matmuls.
                value = value.contiguous().clone()
                if name in ("w_q", "w_k", "w_v", "w_o", "w1", "w2", "w3"):
                    value = _u8_fp4(value)
                elif name.startswith("w_scale_") or name in ("w_scale1", "w_scale2", "w_scale3"):
                    if value.dtype == torch.uint8:
                        value = _u8_fp8(value)
                (attention if group == "attention" else mlp)[name] = value
            self._layers[index] = {"attention": attention, "mlp": mlp}
        return self._layers[index]


class H3TextPagedRunner:
    hidden_size = HIDDEN

    def __init__(self, weights: ReleaseTextWeights, *, num_layers: int = 50,
                 core_num: int = 4, device: str | torch.device = "cpu",
                 capacity_pages: int = CAPACITY_PAGES,
                 axmodel_dir: str | Path | None = None):
        import h3_text_kernels as K
        import h3_text_kernels.attention.flash_attn as FA
        import h3_text_kernels.mlp as MLP
        import h3_text_kernels.vocab_embedding as VE
        from h3_text_kernels.attention.flash_attn import flash_attention
        from h3_text_kernels.config import GRID
        from h3_text_kernels.vocab_embedding import vocab_embedding_kernel
        from h3img_text.weights import AxDeviceWeightCache
        from axnn.dsl.builder_ import KernelBuilder

        if axmodel_dir is not None:
            cache_dir = Path(axmodel_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
            builders = []
            for module in (FA, MLP, VE):
                for value in vars(module).values():
                    if isinstance(value, KernelBuilder) and value not in builders:
                        builders.append(value)
            for builder in builders:
                builder.enable_cache = True
                builder.cache_path = cache_dir
            self.axmodel_dir = cache_dir
        else:
            self.axmodel_dir = None

        self.K = K
        self.flash_attention = flash_attention
        self.GRID = GRID
        self.vocab_embedding_kernel = vocab_embedding_kernel
        self.weights = weights
        self.num_layers = num_layers
        self.core_num = core_num
        self.device = torch.device(device)
        self.capacity_pages = capacity_pages
        self.cache = AxDeviceWeightCache(device=self.device,
                                         max_resident=max(num_layers, 1))
        self._embed = None

    def clear(self) -> None:
        self.cache.clear()
        self._embed = None

    def embed_table(self):
        if self._embed is None:
            weight, scale = self.weights.embed_table()
            self._embed = (weight.to(self.device),
                           None if scale is None else scale.to(self.device))
        return self._embed

    @staticmethod
    def rotary_tables(max_position: int):
        inv = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM))
        pos = torch.arange(max_position + 1, dtype=torch.float32)
        angles = torch.outer(pos, inv)
        return angles.cos().contiguous(), angles.sin().contiguous()

    def encode(self, input_ids, position_ids, *, vision_rows=None,
               vision_features=None, deepstack_features=None,
               rope_rows: int | None = None, progress=None,
               start_layer: int = 0, end_layer: int | None = None,
               initial_hidden=None, snapshot_layers=(),
               layer_callback=None) -> torch.Tensor:
        """Run paged decoder layers.

        input_ids: [S] int
        position_ids: [S,3] int (Qwen M-RoPE, T/H/W per row)
        vision_rows: optional [Nvis] global row indices, in ViT output order
        vision_features: [Nvis,5120] merged vision embeddings
        deepstack_features: list of 3 x [Nvis,5120]
        start_layer/end_layer: half-open decoder-layer range.  This is used only
            for diagnostics against saved GPU hidden states.
        initial_hidden: optional [S,5120] layer-input state.  Vision features
            and deepstack are ignored; the state must already contain them.
        snapshot_layers: CPU-copy the page buffers after these layer indices.
        """
        ids = torch.as_tensor(input_ids, dtype=torch.int32).reshape(-1)
        pos = torch.as_tensor(position_ids, dtype=torch.int32).reshape(-1, 3)
        seq_len = int(ids.numel())
        pages = (seq_len + PAGE - 1) // PAGE
        end_layer = self.num_layers if end_layer is None else end_layer
        if not 0 <= start_layer <= end_layer <= self.num_layers:
            raise ValueError(f"invalid layer range {start_layer}..{end_layer} for {self.num_layers} layers")
        if pages > self.capacity_pages:
            raise ValueError(f"{seq_len} tokens need {pages} pages > {self.capacity_pages}")
        max_pos = (rope_rows - 1) if rope_rows else (int(pos.max()) if seq_len else 0)
        cos, sin = self.rotary_tables(max_pos)
        cos, sin = cos.to(self.device), sin.to(self.device)

        x_pages = []
        if initial_hidden is None:
            table, scale = self.embed_table()
            for p in range(pages):
                start = p * PAGE
                stop = min(start + PAGE, seq_len)
                rows = stop - start
                page_ids = torch.full((PAGE,), int(ids[-1]), dtype=torch.int32, device=table.device)
                page_ids[:rows] = ids[start:stop].to(table.device)
                x = torch.zeros((1, PAGE, HIDDEN), dtype=BF16, device=self.device)
                count = torch.tensor([rows], dtype=torch.int32, device=table.device)
                self.vocab_embedding_kernel[self.GRID, self.core_num](
                    page_ids, table, x[0], num_tokens=count,
                    **({} if scale is None else {"weight_scale": scale}),
                )
                # Tail rows repeat the last valid embedding, never read as keys.
                if rows < PAGE:
                    x[0, rows:] = x[0, rows - 1]
                x_pages.append(x)
        else:
            source = torch.as_tensor(initial_hidden, dtype=BF16)
            if source.ndim == 3:
                source = source[0]
            if tuple(source.shape) != (seq_len, HIDDEN):
                raise ValueError(f"initial_hidden must be [{seq_len},{HIDDEN}], got {tuple(source.shape)}")
            for p in range(pages):
                start = p * PAGE
                rows = min(PAGE, seq_len - start)
                x = torch.zeros((1, PAGE, HIDDEN), dtype=BF16, device=self.device)
                x[0, :rows] = source[start:start + rows].to(self.device)
                if rows < PAGE:
                    x[0, rows:] = x[0, rows - 1]
                x_pages.append(x)

        if initial_hidden is None and vision_rows is not None and vision_features is not None:
            vrows = torch.as_tensor(vision_rows, dtype=torch.long)
            vfeat = vision_features.to(torch.bfloat16)
            cursor = 0
            for p, x in enumerate(x_pages):
                start, stop = p * PAGE, min((p + 1) * PAGE, seq_len)
                local = (vrows >= start) & (vrows < stop)
                if local.any():
                    idx = vrows[local] - start
                    x[0, idx] = vfeat[cursor:cursor + int(local.sum())].to(self.device)
                cursor += int(local.sum())

        deepstack_pages = None
        if initial_hidden is None and deepstack_features is not None:
            if vision_rows is None:
                raise ValueError("deepstack requires vision_rows")
            vrows = torch.as_tensor(vision_rows, dtype=torch.long)
            deepstack_pages = []
            for feat in deepstack_features:
                feat = feat.to(torch.bfloat16)
                per_page = []
                for p in range(pages):
                    start, stop = p * PAGE, min((p + 1) * PAGE, seq_len)
                    local = (vrows >= start) & (vrows < stop)
                    buf = torch.zeros((1, PAGE, HIDDEN), dtype=BF16, device=self.device)
                    if local.any():
                        idx = vrows[local] - start
                        feat_idx = torch.nonzero(local, as_tuple=False).reshape(-1)
                        buf[0, idx.to(self.device)] = feat[feat_idx].to(self.device)
                    per_page.append(buf)
                deepstack_pages.append(per_page)

        cache = torch.zeros((self.capacity_pages, 2, PAGE, KV_HEADS, HEAD_DIM),
                            dtype=BF16, device=self.device)
        indices = torch.arange(self.capacity_pages, dtype=torch.int32, device=self.device)
        last_page_len = torch.zeros(32, dtype=torch.int32, device=self.device)
        page_out = torch.zeros((2, PAGE, KV_HEADS, HEAD_DIM), dtype=BF16, device=self.device)
        cursor = torch.zeros((1,), dtype=torch.int32, device=self.device)

        snapshots = {}
        for layer in range(start_layer, end_layer):
            with self.cache.resident(
                f"qwen3vl.layer.{layer}", self.weights.layer_weights(layer)
            ) as staged:
                attention = dict(staged["attention"])
                attention["cos"] = cos
                attention["sin"] = sin
                mlp_w = dict(staged["mlp"])
                wpqs = mlp_w.pop("w_pqs_down", None)
                for p in range(pages):
                    start = p * PAGE
                    rows = min(PAGE, seq_len - start)
                    x = x_pages[p]
                    attn = torch.zeros_like(x)
                    indptr = torch.tensor([0, p], dtype=torch.int32, device=self.device)
                    loc = torch.tensor([p, 0], dtype=torch.int32, device=self.device)
                    # The attention kernel masks history slots with the total
                    # valid prefix; the per-page cache store derives its own
                    # row count from cache_location.
                    valid = torch.tensor([min((p + 1) * PAGE, seq_len)],
                                         dtype=torch.int32, device=self.device)
                    positions = pos[start:start + rows].T.contiguous()
                    if rows < PAGE:
                        pad = positions[:, -1:].expand(3, PAGE - rows)
                        positions = torch.cat([positions, pad], dim=1)
                    addition = None
                    if deepstack_pages is not None and 0 < layer <= 3:
                        addition = deepstack_pages[layer - 1][p]
                    self.flash_attention(
                        x, attention, positions.to(self.device), attn,
                        cache, indptr, indices, last_page_len,
                        kv_page_out=page_out,
                        kv_write_page_cursor=cursor,
                        cache_location=loc,
                        valid_tokens=valid,
                        post_residual_addition=addition,
                        core_num=self.core_num,
                        has_mrope=True,
                        mrope_section=MROPE_SECTION,
                        mrope_interleaved=True,
                        has_history=p > 0,
                    )
                    self.K.mlp(SimpleNamespace(x=attn, residual=None, w_pqs_down=wpqs, **mlp_w), x)
            if layer in snapshot_layers:
                snapshots[layer + 1] = torch.cat(
                    [x[0, :min(PAGE, seq_len - p * PAGE)].to("cpu") for p, x in enumerate(x_pages)],
                    dim=0,
                )
            if layer_callback is not None:
                valid_pages = [
                    page[0, :min(PAGE, seq_len - p * PAGE)].detach().to("cpu")
                    for p, page in enumerate(x_pages)
                ]
                layer_callback(layer + 1, torch.cat(valid_pages, dim=0))
            if progress is not None:
                progress(layer)

        out = torch.zeros((seq_len, HIDDEN), dtype=BF16)
        for p, x in enumerate(x_pages):
            start = p * PAGE
            rows = min(PAGE, seq_len - start)
            out[start:start + rows] = x[0, :rows].to("cpu")
        self.last_snapshots = snapshots
        return out
