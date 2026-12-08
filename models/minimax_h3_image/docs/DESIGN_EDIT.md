# MiniMax-H3-Image reference edit on AX8860: data flow and tensor shapes

This document describes the two reference cases requested for the first edit
implementation:

- E1: 1024x1024 output, one reference image
- E2: 1024x1024 output, two reference images

The reference image for both is the 1024x1024 RGB cat at
`/data/junda/h3img/out/t2i_1024/image.png`. E2 adds a generated 1024x1024 dog
image. Both requests use seed 42. The generated canvas is 1024x1024 because
`min_generation_area=1024` is passed, so the requested size is not enlarged.

## 1. Pipeline order

The official `image_conditioned` workflow is:

```text
MiniMaxH3ImageEditResizeStep
MiniMaxH3ImageEditTextEncoderStep
MiniMaxH3ImageEditVaeEncoderStep
MiniMaxH3ImagePrepareCanvasStep
MiniMaxH3ImageEditPrepareLayoutStep
MiniMaxH3ImagePrepareLatentsStep          # target noise
MiniMaxH3ImageEditPrepareLatentsStep      # reference noise + t=0.999
MiniMaxH3ImageSetTimestepsStep
MiniMaxH3ImageDenoiseStep                 # 6 transformer calls
MiniMaxH3ImageAfterDenoiseStep
MiniMaxH3ImageDecodeStep
```

The three encoder products feed the DiT:

```text
prompt_embeds [1, L_text, 5120] bf16   hidden_states[50] of Qwen3-VL-32B
text_token_tags [L_text] int64          1=text, 0=vision block
reference_latents [1, 24, 64, 64] x N   normalized VAE latents
```

The DiT sees one packed sequence. Text rows come first, then every reference's
patchified latent rows, then the generated image's patchified noise rows. The
reference rows never change during denoising.

## 2. Reference preprocessing

Both consumers first apply EXIF transpose and convert to RGB. A reference whose
short edge is below 32 pixels is rejected. Each consumer then applies
`bound_short_edge` independently:

| consumer | short-edge bounds | rule |
|---|---|---|
| VAE | `[1024, 2048]` | keep the size if the short edge is in bounds; otherwise scale the short edge to the nearer bound and round both sides to a multiple of 32 |
| ViT | `[1024, 1024]` | effectively force the short edge to 1024, then round both sides to a multiple of 32 |

For the 1024x1024 cat both copies remain 1024x1024. The generated dog is also
1024x1024, so E2 has two 1024x1024 reference copies for each consumer.

Resizing is Pillow LANCZOS (`VaeImageProcessor.resize`, default
`reducing_gap=None`). There is no crop to the output canvas.

### 2.1 VAE input

Each VAE reference copy is processed independently:

```text
uint8 RGB HxW
  -> float32 / 255
  -> ImageNet normalize
     mean = (0.485, 0.456, 0.406)
     std  = (0.229, 0.224, 0.225)
  -> crop top-left to H-W multiple of 16
  -> [1, 3, 1024, 1024] fp32
```

The image VAE encoder is the causal video VAE encoder evaluated at `T=1`.
It uses 256x256 spatial tiles with at least 64 pixels of overlap. A 1024x1024
input therefore becomes 25 tiles (5x5) whose first tile is the top-left 256x256
region. One tile graph has:

```text
tile pixels [1, 3, 256, 256] fp32
  -> moments [1, 48, 16, 16] fp32
```

The 48 moments are posterior mean and logvar (24 channels each). After all
tiles are blended:

```text
moments [1, 48, 64, 64]
std = exp(0.5 * logvar)
sample = mean + std * eps, eps drawn from the request generator
latent = sample.to(float16).to(float32)
latent = latent[..., :64, :64]
latent = (latent - latents_mean) / latents_std
-> reference latent [1, 24, 64, 64] fp32
```

`latents_mean` and `latents_std` come from the VAE config, one value per
channel, reshaped to `[1, 24, 1, 1]`. The posterior draw is one generator
sample per reference.

### 2.2 ViT input

The ViT copy is fed to the official Qwen3-VL image processor. For a
1024x1024 image:

```text
PIL RGB 1024x1024
  -> resized to 1024x1024 (unchanged)
  -> patch 16, temporal fold 2, merge 2
  -> pixel_values [4096, 1536] fp32
  -> image_grid_thw [1, 64, 64] int64
```

The flattened patch vector is `3 * 2 * 16 * 16 = 1536`. `grid_thw` is in
16-pixel patch units, not merged-token units. With spatial merge 2, every
image has:

```text
vision tokens = (64/2) * (64/2) = 1024
```

For two references the processor batches them:

```text
pixel_values [8192, 1536]
image_grid_thw [[1, 64, 64], [1, 64, 64]]
```

The upstream ViT graph is single-image. The AX8860 implementation runs one
1024-token image at a time and concatenates the two results in reference order;
vision attention is per image, so this is numerically equivalent.

## 3. Text presentation and Qwen3-VL

### 3.1 Presentation

For reference `i` the presentation is:

```text
"Picture i: "                      5 tokens for i=1..9
<|vision_start|>                    1 token, token_tags=0
<|image_pad|> x 1024                1024 tokens, token_tags=0
<|vision_end|>                      1 token, token_tags=0
```

The prompt is appended verbatim with `add_special_tokens=False`. There is no
chat template, BOS, or EOS.

Case E1, prompt `"Make the cat black and add a red scarf"`:

| part | ids | token_tags |
|---|---:|---|
| `"Picture 1: "` | 5 | 1 |
| vision block | 1026 | 0 |
| prompt | 9 | 1 |
| **total `L_text`** | **1040** | 14 text / 1026 image |

Case E2, prompt `"The cat from Picture 1 and the dog from Picture 2 sitting
together on a sofa"`:

| part | ids | token_tags |
|---|---:|---|
| two labels | 10 | 1 |
| two vision blocks | 2052 | 0 |
| prompt | 18 | 1 |
| **total `L_text`** | **2080** | 28 text / 2052 image |

The `text_token_tags` tensor is `[1040]` or `[2080]` int64.
The Qwen-internal `mm_token_type_ids` is different: the vision start/end tokens
are text (`0`), and the 1024 image-pad tokens are `1`. Thus E1 has 16 Qwen text
tokens and 1024 Qwen image tokens; E2 has 32 and 2048.

### 3.2 Qwen3-VL M-RoPE

Qwen3-VL uses three-axis M-RoPE with head dimension 128 and interleaved
sections `(24, 20, 20)`, theta `5e6`. For one 64x64 image:

```text
text run before vision:   positions 0..5       (label + vision_start)
image run:                T=6
                          H=6..37
                          W=6..37
                          flattened row-major over the 32x32 merged grid
text run after vision:    positions 38..47     (vision_end + 9-token prompt)
```

The image temporal coordinate is constant (`6`), while its spatial
coordinates start at 6 and span 32 values. The next text position is
`6 + max(64,64)/2 = 38`.

For E2 the concatenated presentation has these runs:

```text
ref1: text 0..5, image T=6/H/W=6..37, text 38..44
ref2: image T=45/H/W=45..76, text 77..95
```

The run boundaries are:

- ref1 text prefix: label 5 + vision_start 1
- ref1 image: 1024 rows
- between refs: vision_end 1 + label 5 + vision_start 1 = 7 text rows
- ref2 image: 1024 rows
- trailing: vision_end 1 + prompt 18 = 19 text rows

At `L_text=1040` the maximum M-RoPE coordinate is 47; at `L_text=2080` it is
95. The host-side reference implementation writes the three positions as
`[L_text, 3]` and the text encoder consumes them as int32 after the
`[3,1,S]` layout conversion.

### 3.3 Deepstack

The vision tower has 27 blocks. Its merger produces:

```text
merger output             [1024, 5120]
deepstack[0] after blk 8  [1024, 5120]
deepstack[1] after blk 16 [1024, 5120]
deepstack[2] after blk 24 [1024, 5120]
```

The text decoder adds the three features to the visual token rows after
decoder layers 0, 1 and 2 respectively. Equivalently, the features are added
to the input of decoder layers 1, 2 and 3. All other rows are untouched.

The text encoder has 64 layers, but MiniMax-H3 takes
`hidden_states[50]`, i.e. the output after 50 decoder layers and before the
final RMSNorm. It never applies the LM head. The result is
`prompt_embeds [1, 1040, 5120]` or `[1, 2080, 5120]`, bf16.

Under paging, a deepstack feature row is injected **only into the page that
contains that vision row**.  For page `p`, the host builds a
`[1,256,5120]` dense buffer whose rows are zero except at the local vision
rows; those rows receive the matching slice of the `[N_ref*1024,5120]` ViT
deepstack output.  The kernel adds this buffer to its block input (the
official "added after layers 0/1/2" rule becomes "input of layers 1/2/3").
No deepstack value is ever written to a text row or to a non-vision page.

### 3.4 Text-encoder paging: 256 tokens per call

The official prompt limit is `max_sequence_length=4096`.  The NPU text
encoder no longer compiles one graph per sequence length: it processes one
256-token page per kernel call and attends to every earlier page plus the
current page from a retained KV cache.

| case | `L_text` | pages | rows in last page |
|---|---:|---:|---:|
| E1 | 1040 | 5 | 16 |
| E2 | 2080 | 9 | 32 |
| E2 + 256-token prompt upper tier | 2318 | 10 | 14 |
| 1024^2 T2I, 4096-token prompt | 4096 | 16 | 256 |
| E2 + 4096-token prompt (worst case) | 6158 | 25 | 14 |

The KV cache is therefore sized for **32 pages (8192 tokens)**, not 16, so
one compiled text encoder covers both the 4096-token pure-text limit and the
edit presentation, whose vision blocks add 2052 tokens ahead of the prompt.

Every page call consumes `x [1,256,5120]`, `position_ids [3,256]`,
`cache [32,2,256,8,128]`, `indptr [2]`, `indices [32]`,
`cache_location [2]`, `valid_tokens [1]` and (on layers 1/2/3)
`post_residual_addition [1,256,5120]`.  The attention is causal, exactly as
in the official Qwen3-VL decoder: history pages are fully visible, and within
the current page row `r` sees rows `0..r`.  This is the same mask the GPU
golden produces, so the page loop is numerically equivalent to one full
causal attention over the whole presentation.

Tail rows of the final page repeat the last token id and the last M-RoPE
position.  `valid_tokens` is the **total valid prefix length** through the
current page, `min((p+1)*256, L_text)`.  The history-tail mask compares it
against each history page's global slot number; the KV-scatter subtracts
`p*256` to recover the current page's row count and clamps every tail token
to the final real row.  Thus no cache row beyond the request is touched and
no full history page is hidden merely because the current page is short.
The tail query outputs are discarded.  The prefill AXModel does not take
`last_page_len`: that argument belongs to the decode graph and is a
wrapper-level no-op here (pass zeros if using the Python launcher).  Positions are never zeroed inside a live page:
padding only exists after `L_text`, and the causal mask already hides it from
real query rows.

The host selects one of two **statically compiled** attention graphs per page.
Page 0 uses `has_history=False`: AX8860 records a loop-carried writeback even
for a zero-trip `AxRange`, so the history loop must not be present at all.
Pages 1..P-1 use `has_history=True`.  The current page always reads the K/V
from the Q/K/V projection of this call (on-chip); only earlier pages are
gathered from `paged_kv_cache`.  The current page's scatter is recorded after
its attention and closed with a cross-core barrier, so the next page/layer
cannot observe a partially written cache.  With and without deepstack this
gives four prefill AXModels: `first/0`, `history/0`, `first/deepstack`,
`history/deepstack`.

## 4. Packed DiT sequence

The patch size is `(1,2,2)`, so one latent 2x2 patch becomes a 96-channel row
(`24 * 2 * 2`). For a 64x64 reference latent:

```text
patch grid = 32 x 32 = 1024 rows
```

For the 1024x1024 target latent the same grid is 1024 rows.

| case | text rows | reference rows | target rows | used rows |
|---|---:|---:|---:|---:|
| E1 | 1040 | 1024 | 1024 | **3088** |
| E2 | 2080 | 2048 | 1024 | **5152** |

The runtime DiT tiers are the next multiple of 512:

| case | used | padded tier |
|---|---:|---:|
| E1 | 3088 | **3584** |
| E2 | 5152 | **5632** |

The official text limit is 4096 prompt tokens.  A T2I presentation has no
51-row template (the 51-token figure was only a short-prompt example): a
1024^2 T2I request with a 4096-token prompt packs `4096 + 1024 = 5120` rows
exactly, so it needs the M=1 **5120** tier.  For edit, E1 adds 1031
text-template rows, one reference (1024) and the generated image (1024): a
4096-token prompt gives 7175 used rows and needs **7680**.  E2 adds 2062
template rows, two references (2048) and the generated image (1024): the same
prompt gives 9230 rows and needs **9728**.  The release ships M=2 edit tiers
3584 (E1 golden), 5632 (E2 golden), and 7680/9728 for the 4096-token edit
worst cases, plus the M=1 T2I tiers.

The runtime contract `padded - used < 512` means a tier serves used lengths
in `(padded-512, padded]`; shorter requests use the next smaller tier.  For
1024^2 T2I the M=1 bins are 1280, 1536, 2048, 2560, 3072, 3584, 4096, 4608
and 5120.  The 5120 bin is exactly `4096 text + 1024 image`; the 4608 bin
serves text lengths 3073..3584, and the lower bins cover everything below.
All official prompts from 1 to 4096 tokens therefore have a valid M=1 graph.

The packed layout is exactly:

```text
[ text rows 0..L_text-1
  reference 1 rows
  reference 2 rows (E2 only)
  generated image rows ]
```

`image_indices = [L_text .. used-1]`. The first `num_reference_rows` entries of
`image_indices` are the frozen references. `text_indices = [0 .. L_text-1]`.
`token_tags` copies `text_token_tags` for text rows and is 0 for every
reference and generated image row.

### 4.1 DiT position ids

The host builds `position_ids [used, 3]` in float64:

```text
text row i:       (i, 0, 0)
reference 1:      (L_text, h, w) on its 32x32 patch grid
reference 2:      (L_text+1, h, w)
generated image:  (L_text + N_ref, h, w)
```

For a square 64x64 latent the spatial axis is
`np.linspace(0, 1, 32, endpoint=False) * 32`, i.e. exactly `0..31`.
For a rectangular latent, each axis uses

```text
sqrt_area = sqrt(latent_h * latent_w)
ratio = dim / sqrt_area
left = (1 - ratio) / 2
coord = np.linspace(left, left + ratio, dim/2, endpoint=False) * 32
```

The rows of one image are row-major over the patch grid.

### 4.2 Noise and reference conditioning

The generator draw order is important:

1. target noise `randn([1,24,1,64,64])` fp32
2. one reference noise `randn([1,24,64,64])` fp32 per reference, in reference
   order

The target is patchified to 1024 rows, then appended after the reference rows.
Each reference is noised in fp32:

```text
x_ref_t = 0.999 * reference_latent + (1 - 0.999) * reference_noise
```

The literal is evaluated with the scheduler's tensor rules, so `1-0.999` is
the float32 value used by the official code. The noised reference is then
patchified to `[1024,96]` and placed in the packed sequence. The reference
rows are never modified after this point.

### 4.3 Six-step schedule and M=2 timesteps

The fixed sigma grid is:

```text
[1.0,
 0.9675236940383911,
 0.8875485062599182,
 0.75,
 0.5327739119529724,
 0.23200887441635132,
 0.0]
```

The model timesteps are `float32(1 - sigma[:-1])`:

```text
t0 = 0.0
t1 = 0.03247630596160889
t2 = 0.11245149374008179
t3 = 0.25
t4 = 0.4672260880470276
t5 = 0.7679911255836487
```

At every step, all rows receive the step's `t`, then the reference rows are
overwritten with `0.999`. `torch.unique(..., sorted=True)` therefore produces
`[t_i, 0.999]` (not `[0.999, t_i]`). Every reference row has
`timestep_index=1`; every text and generated row has `timestep_index=0`.
This is M=2 for every one of the six transformer calls.

The scheduler is configured with `euler_update_form="velocity"`, so only the
generated rows are updated:

```text
x0 = x_t + (sigma_i - sigma_{i+1}) * velocity
```

with float32 arithmetic and the grid sigmas. The reference rows are copied
through unchanged.

## 5. AdaLN budget

The existing text2image table is per step and has shape
`[6 params, 3 tags, 5376]` at every layer. `params` are
`shift_msa`, `scale_msa`, `gate_msa`, `shift_mlp`, `scale_mlp`, `gate_mlp`.
The tags are 0=image, 1=text, 2=audio (audio is unused for image).

For edit, each step needs two timestep slots in sorted M=2 order:

```text
slot 0: t_i,    rows 0..2 = tags 0,1,2
slot 1: 0.999,  rows 3..5 = tags 0,1,2
```

The block's combined index is:

```text
combined_index = timestep_index * 3 + token_tag
```

so reference rows (tag 0, timestep index 1) read row 3, and generated image
rows (tag 0, index 0) read row 0. Text/vision-text rows read row 1. Rows 2,
4 and 5 are audio/unused budget.

The new per-step AdaLN table is therefore:

```text
blocks [6 steps, 50 layers, 6 params, 6 rows, 5376] bf16
final_shift [6 steps, 2 rows, 5376] bf16
final_scale [6 steps, 2 rows, 5376] bf16
timestep [6 steps, 2] fp32
temb_fp32 [6 steps, 2, 2688] fp32
adaln_input [6 steps, 2, 2688] bf16
```

The two rows in the final table are again `[t_i, 0.999]`. The final layer only
needs the generated rows' image tag, so slot 0 is used for output; slot 1 is
present so the same M=2 indexing convention is valid.

The canonical timestep budget across the whole request is:

```text
0.999, 0.0, 0.03247630596160889, 0.11245149374008179,
0.25, 0.4672260880470276, 0.7679911255836487
```

The 0.999 embedding is identical in every step; only its row position changes
with the sorted unique output of that step.

## 6. NPU kernel ABI mapping

The logical names below are the ones the C++ host should implement. Exact
AXModel input order is in `KERNEL_ABI.md`.

### 6.1 Qwen3-VL ViT

| tensor | shape | dtype | notes |
|---|---|---|---|
| `pixel_values` | `[4096,1536]` per reference | bf16 | Qwen patch order, temporal fold 2; the golden is fp32 and is cast to bf16 by the graph ABI |
| `pos_embed` | baked `[4096,1152]` constant | bf16 | interpolated on the host from the 48x48 table, then compiled as a constant; not an AXModel input |
| `vision_rotary` | baked `[4096,64]` cos/sin constants | fp32 | built from the 32x32 merged grid, then compiled as constants; not AXModel inputs |
| `vision_out` | `[1024,4*5120]` | bf16 | `[merger | deepstack0 | deepstack1 | deepstack2]` |

For E2 call the ViT twice with the same 64x64 shape and concatenate outputs:
`[2048,4*5120]`, then split into merger `[2048,5120]` and three deepstack
tensors `[2048,5120]`.

Weight qualification: the official H3 checkpoint carries the vision tower in
BF16, and the upstream NVFP4 ViT checkpoint referenced by
`feat/h3-text_encoder`
(`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`) is not present on this host.
The release therefore compiles the graph with simulated BF16 GEMMs and ships
the 27 visual blocks in `release_add/vit/qwen3vl_visual_bf16.safetensors`.
This is an explicit deviation from the requested NVFP4 storage; it is not a
silent conversion of the BF16 weights.

### 6.2 Text encoder, one page of one decoder layer

| tensor | shape | dtype | notes |
|---|---|---|---|
| `x` | `[1,256,5120]` | bf16 | one padded page |
| `attention weights` | layer-specific | NVFP4/BF16 | q/k/v/o, norms |
| `mlp weights` | layer-specific | NVFP4/BF16 | gate/up/down |
| `positions` | `[3,256]` | int32 | M-RoPE T/H/W for this page |
| `cos`, `sin` | `[8192,64]` | fp32 | theta 5e6, top rows unused |
| `paged_kv_cache` | `[32,2,256,8,128]` | bf16 | shared by all 50 layers |
| `indptr` | `[2]` | int32 | `[0,p]`, history pages `0..p-1` |
| `indices` | `[32]` | int32 | logical->physical page table |
| `cache_location` | `[2]` | int32 | `[p,0]`, current page write slot |
| `valid_tokens` | `[1]` | int32 | total valid prefix: `min((p+1)*256, L_text)` |
| `last_page_len` | `[32]` | int32 | host wrapper/decode argument only; pass zeros. This prefill graph has no `last_page_len` AXModel input. |
| `kv_page_out` | `[2,256,8,128]` | bf16 | ABI output; undefined/unused because `cache_location` writes directly into `paged_kv_cache` |
| `post_residual_addition` | `[1,256,5120]` | bf16 or absent | deepstack on layers 1,2,3 only |
| `has_history` | compile-time bool | — | selects the first-page or history graph; not a runtime tensor |
| `layer_out` | `[1,256,5120]` | bf16 | new hidden for this page |

The embedding gather is the existing `vocab_embedding_kernel` (256 rows/page);
the 50-layer walk uses the flash-attention + MLP pair once per page.  The host
scatters the merged vision embedding into the 1024 image-pad rows of each
reference before layer 0, and scatters the three deepstack features into the
same rows on the three injection layers.  MLP pages are independent, so the
page loop is: embed page, then for layer 0..49 call attention(page) and
MLP(page).  The KV cache is shared by every layer because each layer rewrites
all pages in place before reading them; a per-layer cache is not required and
would multiply DDR by 50.

### 6.3 DiT block, M=2 and long text

The golden transformer receives image rows only (`hidden_states [1,2048,96]`
for E1, `[1,3072,96]` for E2) plus `encoder_hidden_states [1,L_text,5120]`.
The host first runs the embedding/refiner path to build the full packed
`[padded,5376]` activation.  The block kernel then sees:

| tensor | E1 | E2 |
|---|---|---|
| `x` | `[3584,5376]` bf16 | `[5632,5376]` bf16 |
| `adaln_input` | `[2,2688]` bf16 | `[2,2688]` bf16 |
| `combined_indices` | `[3584]` uint32 | `[5632]` uint32 |
| `sequence_bounds` | `[0,3088,3584]` int32 | `[0,5152,5632]` int32 |
| `rope_cache` | `[3584,96]` bf16 | `[5632,96]` bf16 |
| `rope_positions` | `arange(3584)` int32 | `arange(5632)` int32 |
| `block_out` | `[3584,5376]` bf16 | `[5632,5376]` bf16 |

`combined_indices = timestep_indices*3 + token_tags`, so the 6 AdaLN rows are
`0=image@t`, `1=text@t`, `2=audio@t`, `3=image@0.999`, `4=text@0.999`,
`5=audio@0.999`.  Only rows 0, 1 and 3 are read for edit.  `rope_cache` is
cos48|sin48, built by `host_ref.dit_rope_cache(position_ids, padded)`; the
kernel is handed `positions=arange(padded)` because each row has its own
precomputed entry.

The final layer uses the same M=2 table and `inverse_timestep_indices`
(int32 at the ABI) to select the per-row AdaLN slot.  The graph emits a
96-channel velocity for every real packed row (the golden `pdd_output` has
shape `[1,used,96]`); the host retains only the generated-image rows.  The
scheduler updates only `latents[num_reference_rows:]`; reference rows are
copied through unchanged.

### 6.4 Token refiner tiers

The refiner runs on text rows only, so its row count follows `L_text`, not the
packed tier.  The release ships these tiers:

| refiner rows | covers |
|---:|---|
| 512 | short T2I prompts (valid rows 448 in the compiled reference) |
| 1024 | T2I up to 1024 rows |
| 1536 | E1 (1040 text rows) |
| 2048 | T2I up to 2048 rows |
| 2560 | E2 (2080 text rows) |
| 4096 | 4096-token pure-text T2I prompt (exactly 4096 rows) |
| 4608 | spare T2I buffer; not needed at the official 4096-token limit |
| 5632 | 4096-token E1 prompt (1031+4096 = 5127 rows) |
| 6656 | 4096-token E2 prompt (2062+4096 = 6158 rows) |

The runtime `sequence_bounds = [0, L_text, rows]` contract requires
`rows - L_text < 512`, so the usable bins are 512, 1024, 1536, 2048, 2560,
4096, 4608, 5632 and 6656.  E1 (`L_text=1040`) uses 1536; E2
(`L_text=2080`) uses 2560; a 4096-token pure-text T2I prompt uses 4096; the 4096-token E1/E2 edit presentations use 5632
and 6656 respectively.  The
buffer is zero-padded to the tier; the final RMSNorm is applied to the real
rows and the result is scattered back to `[0,L_text)`.

### 6.5 Image VAE encoder

| tensor | shape | dtype | notes |
|---|---|---|---|
| `tile_pixels` | `[1,3,256,256]` | fp32 | ImageNet-normalized |
| `tile_moments` | `[1,48,16,16]` | fp32 | post-`quant_conv` mean/logvar (24+24), before posterior sampling |

Tile layout and blending are host-side and must match the official
`_split_tiles`/`_blend`/`_stitch_tiles` logic. The 1024x1024 case uses 25
tiles (5x5). For E2 run the same graph 50 times (two references).

### 6.6 DiT final layer and LoRA variant

The LoRA variant appends the eight BF16 tensors documented in
`h3lora/LORA_KERNELS.md`: `lora_a_qkv`, `lora_b_qkv`, `lora_a_out`,
`lora_b_out`, `lora_a_fc1`, `lora_b_fc1`, `lora_a_fc2`, `lora_b_fc2`, all at
`R_max=64`. Shapes are `[64,5376]`, `[21504,64]`, `[64,7168]`,
`[5376,64]`, `[64,5376]`, `[28672,64]`, `[64,14336]`, `[5376,64]` in
that order, all contiguous BF16. Zeroed A or B tensors reproduce the base
model. The output is added to each base projection before the residual
add, exactly as in the h3lora kernel.

The final layer reads the block output and the final AdaLN rows. Only the
generated image rows need a 96-channel velocity output; reference rows are
discarded. The final kernel still receives the full padded stream and the
runtime bounds, so the same graph can be used for E1 and E2.

### 6.7 Embedding, patchify and refiner

The host constructs both the target and reference image inputs:

```text
image_rows [1024*(N_ref+1), 96] bf16
```

and calls the existing image embedding kernel with source/destination indices
that place them at `[L_text, used)`. Text rows are projected from 5120 to 5376 by
`dit-context-proj`, a 256-row AXModel launched once per text page:
`x [256,5120] x weight [5376,5120]^T + bias [5376] -> [256,5376]`, BF16
input/weight/output with an FP32 accumulator. The two token-refiner layers and
final RMSNorm run only on the text rows (the refiner buffer must be at least
`L_text` rows, page-aligned to 64 or 512 as in the T2I path). The resulting
text rows are scattered back to `[0,L_text)`.

### 6.8 Quantities that stay on the host

- EXIF/RGB conversion, both resize decisions, VAE pixel normalization
- VAE tiling, blending, posterior sampling, fp16 rounding and latent
  normalization
- Qwen pixel packing and `image_grid_thw`
- presentation/tokenization, `token_tags`, Qwen M-RoPE positions and deepstack
  position mask
- target/reference noise draw order, `t=0.999` noising and patchify
- packed `position_ids`, RoPE cache and sequence bounds
- AdaLN table selection and final image-row gather
- scheduler update of only `latents[num_reference_rows:]`

## 7. Expected tensor inventory for the golden dump

For each of E1 and E2 the golden directory should contain:

```text
reference_vae_*.npy        resized RGB copies for the VAE
reference_vit_*.npy        resized RGB copies for the ViT
pixel_values.pt            Qwen pixel_values
image_grid_thw.pt          Qwen grid
vision_merger.pt           [N*1024,5120]
vision_deepstack_0..2.pt   [N*1024,5120] each
input_ids.pt               [L_text]
text_token_tags.pt         [L_text]
text_mrope_positions.pt    [L_text,3]
prompt_embeds.pt           [1,L_text,5120]
vae_moments.pt             [N,48,64,64] if captured
reference_latents.pt       list of [1,24,64,64]
reference_noise.pt         list of [1,24,64,64]
reference_latents_noised.pt list of [1,24,64,64]
packed_position_ids.pt     [used,3]
packed_token_tags.pt       [used]
packed_image_indices.pt
packed_text_indices.pt
steps[i]/args_kwargs.pt    full DiT inputs, including hidden_states
steps[i]/output.pt         DiT velocity [1,used,96] (or reference-equivalent)
final_latents.pt           [1,24,64,64]
image.png                   final decoded image
```

The host reference implementation in `host_ref.py` is the executable
definition of these formulas. The GPU dump is the numerical oracle; the host
implementation and kernel CRUNs are compared against it.
