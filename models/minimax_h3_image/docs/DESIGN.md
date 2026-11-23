# MiniMax-H3-Image 在 AX8860 DiT/VAE kernel ABI 上的映射（第一阶段）

## 1. 1024² T2I 的 packed 序列

GPU golden 的 packed 顺序是 **文本 51 | 图像 1024**，不是视频版的 text/audio/video 三段齐全：

- `text_indices = [0..50]`，`token_tags = 1`；`image_indices = [51..1074]`，`token_tags = 0`。
- `position_ids` 文本行是 `(i,0,0)`；图像行是 `(51,h,w)`，1024² 时 `h,w=0..31`，2048² 时步长 0.5。
- 每个采样步只有 1 个 timestep，因此 `timestep_indices` 全 0、`timestep` 形状 `[1]`，即 kernel 的 `M=1`。
- 对应视频版 ABI 的 `[text | audio | video | pad]` 时：`audio_len=0`、`video_len=1024`、`text_len=51`、`used=1075`。2048² 只把 video_len 改为 4096（used=4147），结构不变。

本阶段采用 64 行 ABI 最小对齐和 256 行计算对齐：`S=max(ceil(used/64)*64, ceil(used/256)*256)`。因此 1024² 用 `S=1280`，2048² 用 `S=4352`。传给 dense attention 的 host bounds 是 `(0, used, S)`：padding 是独立尾段，不参与真实 token 的 softmax；padding 的 hidden 先清零，AdaLN 索引填 0，RoPE 位置填 0。若启用 runtime `cu_seqlens`，则改为 512 对齐（1024² -> 1536，2048² -> 4608），因为上游 runtime 路径要求物理长度是 512 的倍数且有效长度落在最后一个 512 granule 内。

packing 由 `minimax_h3_embedding_kernel` 完成：raw text `[51,5120]` 走 `context_embedder`，图像 patch `[1024,96]` 走 `proj_in`，目标行分别从 `text_destination_start=0`、`video_destination_start=51` 写入。之后把 packed 的文本 51 行复制到独立的 64 行 refiner buffer（尾 13 行清零），跑 `context_proj 之后的 token refiner`：2 个无 RoPE refiner block + final RMSNorm，再 scatter 回 `[0:51]`。这保持 diffusers 的严格顺序 `context_embedder -> token_refiner -> pack`，同时 refiner 的 self-attention 不会混入图像行。图像行只经过 `proj_in`。

## 2. DiT 块与 AdaLN / RoPE / 输出头

- 每层调用一次 `run_minimax_h3_dit_block`，`x=[S,5376]`，dense attention，4 core。QKV 权重按 `[q|k|v]` 合并为 `[21504,5376]`；FFN 的 `fc1` 是 diffusers 的 gate/up 交织 `[28672,5376]`，`fc2=[5376,14336]`。
- M=1 时 `adaln_input=[1,2688]`（BF16 SiLU 后时间嵌入），kernel 的 plan rows 是 `M*3=3`（video/text/audio 三槽）。每步只使用 row 0（图像 tag=0）和 row 1（文本 tag=1），audio row 2 保留但不被索引：`combined_indices = timestep_indices*3 + token_tags`。
- 6 个固定 sigma 的 AdaLN 在 host 侧离线预算：对每步计算 `time_embedder(timestep)`，再对每层 `linear(SiLU(temb)) + bias`，reshape 成 6 个 `[3,5376]` BF16 张量，按上游 `adaln_params=(shift_msa,scale_msa,gate_msa,shift_mlp,scale_mlp,gate_mlp)` 缓存。最终层同样离线缓存 `norm_out.linear` 的 `shift/scale [1,5376]`。
- 3D RoPE 由 golden 的 `position_ids` 直接生成紧凑表：对每行计算 `freqs = concat(pos_t*inv_freq, pos_h*inv_freq, pos_w*inv_freq)`（长度 48），再取 `cos48|sin48` 组成 `[S,96]` BF16；kernel 的 `positions=arange(S)`，每个位置只查一行。这与 diffusers 的 `rotate_half`/duplicated-frequency 约定一致；padding 行取全零位置。
- 6 个 PDD 头按 `pdd_step_index` 替换 `final_layer.video_out`：`pdd_proj_out[i].weight [96,5376]`、bias `[96]` 直接作为上游 final-layer 的 video head。audio head 传零/哑权重，结果丢弃。final-layer 对全 `[S,5376]` 做 norm+投影，然后只取 `image_indices` 的 96 维行；图像版不做视频 ComfyUI 路径里的取负，直接与 diffusers golden 对拍。
- 线性层 NVFP4：QKV 作为整体共享一个 FP32 `scale2`，再按 16 输入通道一组存 E4M3 `scale1`；`out/fc1/fc2` 各自一个 `scale2`。patch embed、context embed、时间嵌入、refiner、AdaLN cache 和 pdd 头全部 BF16。OC 方向按 256 对齐加载（NVFP4 kernel 的 `NVFP4_WEIGHT_OC_TILE=256`），IC 方向 16 对齐；BF16 小层按 128 OC tile。

## 3. 图像 VAE 五段 kernel 常量

图像 VAE 是 2D ViT decoder：一个 256 px tile 对应 `16x16=256` latent token，追加 4 个 register 和一个零 token，共 `S=261`。24 层、16 头×64、宽 1024、gated-SiLU FFN inner 4096、QK RMSNorm 无 affine、RoPE 用前 32 维（2 轴×8 频点再复制）、theta=100、位置按每轴 `2*(i+0.5)/L-1` 归一化。整图按 diffusers `_split_tiles(256 px, 最小 overlap 64 px)` 切 tile，逐 tile 解码后用线性 ramp 在 pixel 空间拼接；1024² 为 5×5 个 tile，2048² 的 overlap 会被扩到 64/80 px 使覆盖恰好等于画布。

| 常量 | 视频 VAE（上游） | 图像 VAE（本任务） |
|---|---:|---:|
| latent channels | 24 | 24 |
| hidden / heads / head_dim | 2048 / 32 / 64 | 1024 / 16 / 64 |
| blocks | 36 | 24 |
| gated FFN inner | 8192 | 4096 |
| QKV / out | 6144 / 2048 | 3072 / 1024 |
| suffix tokens | 4 reg + 1 zero = 5 | 同左 |
| patch / output dim | 4×16×16 / 3072 | 16×16 / 768 |
| RoPE | 3D, 48 dim, theta 100 | 2D, 32 dim, theta 100 |
| norm | RMSNorm affine, QK RMS 无 affine | 同左 |
| quant | bf16/fp8/fp4/nvfp4 | **bf16（不量化）** |
| tile | row-band, 256 px | 256 px, min overlap 64 px |

五段边界沿用视频版：`embed`（post-quant 1×1 + `proj_in` + suffix）、`attn_proj`（norm1 + QKV + QK RMS + RoPE）、`attn_out`（全序列 attention + output proj + scale1 residual）、`block_ffn`（norm2 + gate/up + SiLU + down + scale2 residual）、`final`（LayerNorm + `proj_out` + 丢弃 suffix）。所有 GEMM 为 BF16 输入/FP32 累加，norm 与 softmax 为 FP32；4 core 分 token tile，attn 的两段 launch 作为跨核 Q/K/V 同步点。

## 4. 验收对象

主对拍形状是 1024²（`S=1280`，有效 1075）；2048²（`S=4352`，有效 4147）只做最终确认。单块 CRUN 使用 GPU golden 第 0 步、第 0 层的真实 `x/temb/adaln/rope`，输出对 GPU 上同一 block 的 NVFP4 fake-quant 结果；refiner 对 51 行真实文本；50 层链对 golden step-0 输出。VAE 单 tile 用 golden 最终 latent 的真实 `16x16` 切片，对 diffusers decoder 的同一 tile。
