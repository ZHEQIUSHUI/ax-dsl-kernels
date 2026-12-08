# MiniMax-H3-Image 在线（动态）LoRA 设计

日期：2026-11-21。工作目录：`/data/junda/work/qsmall/h3lora`（`$T`）。

## 1. 目标与结论

底模 NVFP4 权重和 50 个 DiT 块的 AXModel 常驻 CMM，之后每个请求可以指定
`0..N` 个 LoRA 及各自强度。切换 LoRA 时只改变运行时 A/B 的地址或组合缓存，
不重新加载、也不重编译底模；无 LoRA 请求继续走原来的 kernel 图，不执行任何
低秩支路。

数学定义为

```text
y = W x + s * (alpha / r) * B (A x)
```

其中 `W` 是常驻 NVFP4 权重，`A: [r, in]`、`B: [out, r]` 是 BF16 运行时输入。
LoRA 不量化，避免把低秩增量再量化一次；只有底模 `W` 保持 NVFP4。

## 2. 为什么支路必须在 DiT 块 kernel 内

四个大投影的输入都不是块外可见的张量：

- `qkv`：`RMSNorm(x) * (1 + scale_msa) + shift_msa`，且按 token 的 AdaLN
  `combined_indices` 选参数；
- `out`：50 个 head、4 个 core 分片后的 attention 输出拼接；
- `fc1`：`RMSNorm(residual) * (1 + scale_mlp) + shift_mlp`；
- `fc2`：`silu(gate) * up`，其中 gate/up 由当前块内 FC1 产生。

这些中间量只在 `minimax_h3_dit_block_kernel` 的 tile 生命周期里存在。若在块外
先算 `A x`，就必须把每个 tile 的调制后激活额外写回 DDR，既增加 IO，也破坏
当前按 tile 复用 OCM 的调度。因此支路进块 kernel，并复用每个投影已经准备好
的 `x_tile`。

## 3. 块内数据流与插入点

对每个投影只增加两条 BF16 matmul：

1. `rank_activation = A @ x`，`A` 为 `[R_tier, in]`；
2. `delta = B @ rank_activation`，`B` 为 `[out, R_tier]`；
3. `delta` 直接累加到原投影结果，之后照原逻辑做 RMSNorm/RoPE/gate/residual。

插入位置如下。

| 投影 | 块内输入 `x` | kernel 权重形状 | LoRA 累加位置 |
|---|---|---|---|
| `qkv` | norm1 + MSA modulate 后 | `[21504, 5376]`，按 `[q|k|v]` | Q/K/V 投影结果在 Q/K RMSNorm、RoPE 之前 |
| `out` | 所有 head/core 的 attention 输出 | `[5376, 7168]` | 输出投影累加后、gate/residual 之前 |
| `fc1` | norm2 + MLP modulate 后 | `[28672, 5376]`，kernel 顺序 `[silu-gate|up]` | gate/up 投影累加后、SiLU 之前 |
| `fc2` | `silu(gate)*up` | `[5376, 14336]` | 输出投影累加后、gate_mlp/residual 之前 |

`A x` 在每个 token tile 上只算一次：qkv 复用于本 core 的所有 q/k/v head wave，
fc1 复用于 gate/up 两个 OC wave。`B` 按当前 core 的实际输出行切片后累加。

## 4. 固定最大 rank 与多 LoRA 拼接

ABI 里的 A/B 是固定 tier 的稠密张量，不足的 rank 补零。当前编两档：

```text
R_max = 64, 128
```

host 对每个请求取“各投影拼接后最大 rank”能容纳的最小档：`0..64` 用 64 档，
`65..128` 用 128 档，超过 128 明确报错。社区 LoRA 的 rank 多在 16–64；第三轮
加入 128 档是为了 rank-96 的真实社区 LoRA。同一个序列长度档只编译一个带支路
的块 kernel，rank 档是编译期参数。拆分的 q/k/v 在 rank 维拼接，因此单个 r16
的 diffusers LoRA 在 qkv 上占 48 行，仍落在 64 档；如果多个 LoRA 或更高 rank
使某个投影超过 64，则整个请求提升到 128 档。

首版 ABI 保留 `lora_* = None` 的无支路 fast path，trace 出来的图与旧 kernel
完全相同。板上实测支路开销若 `< 2%`，服务将不再保留两个 kernel 变体，而是
统一使用带支路 kernel；无 LoRA 时绑定一组常驻零 A/B。这里“零”指权重为零，
输入仍是真实请求数据，不是零输入测试。

单个 LoRA 的每个投影独立占用自己的 rank 预算。多个 LoRA 合并时沿 rank 维
拼接：

```text
A_total = [A_1; A_2; ...; A_N]                 # [sum(r_i), in]
B_total = [s_1*B_1, s_2*B_2, ...]              # [out, sum(r_i)]
s_i = user_scale_i * alpha_i / r_i
```

强度折进 `B` 后，kernel 不再需要额外 scale 参数。多个请求若使用不同强度，
按 `(LoRA 内容哈希, strength)` 建缓存项；同一组合的请求只绑定已有地址。

### 4.1 拆分 q/k/v LoRA

diffusers 的 q、k、v 是三个独立 `Linear`，每个都有自己的 `A_q/A_k/A_v`。
块 kernel 的 qkv 是融合投影，因此对每个 LoRA：

```text
A_qkv = [A_q; A_k; A_v]                         # 3r, 5376
B_qkv = [B_q at rows 0..7168;                     # 21504, 3r
         B_k at rows 7168..14336;
         B_v at rows 14336..21504]
```

没有适配的 q/k/v 子块填零。多个 LoRA 继续沿 rank 维拼接。这样 q/k/v 共享
一次 `A_qkv @ x`，避免三次重复读 `x`。

### 4.2 融合 qkv 的 Comfy LoRA

Comfy/kohya 的 `qkv_proj` 已按 `[q|k|v]` 融合，直接映射为一组 A/B，无需拆分。
`out_proj` 映射到 o，`mlp.fc1/fc2` 映射到 FC1/FC2。

### 4.3 FC1 行顺序

diffusers 的 `ff.net[0].proj` 输出顺序是 `[x|gate]`；部署 payload 和 kernel
使用 `[silu-gate|up]`。LoRA 的 `B_fc1` 必须和底模一样交换前后半，否则 gate/up
会错位。映射层负责这一步，kernel 只看到最终的 `[silu-gate|up]` 行序。

## 5. Kernel ABI 与实现边界

只在块 kernel 末尾增加可选输入，原有输入、输出顺序和含义不变：

```text
lora_a_qkv, lora_b_qkv,
lora_a_out, lora_b_out,
lora_a_fc1, lora_b_fc1,
lora_a_fc2, lora_b_fc2
```

它们默认 `None`。非 `None` 时要求连续 BF16，形状分别为：

```text
qkv: [R,5376], [21504,R]
out: [R,7168], [5376,R]
fc1: [R,5376], [28672,R]
fc2: [R,14336],[5376,R]
```

首版只支持 dense attention；`attention_impl="sol_attn"` 与 LoRA 同时出现时报
错。现有 serving 路径使用 dense，故不影响当前服务。投影本身的切块代码
（`project_runtime_weight`）不修改；LoRA 使用同一 helper 的 BF16 分支，便于
rebase `h3perf` 对 NVFP4 主投影的调参。

块 kernel 的 shape 推导来自 `x.shape[0]` 和运行时权重 shape，没有绑定 1024
的常量。h3img 后续补编 1536–4608（每 512 一档）时，直接复用同一份支路代码，
每个“序列长度 × rank 档”只生成一个带支路 AXModel。当前已有 1280、1536、
4608 三个序列档的 `R_max=128` 产物；r64 和 r128 的差异只有 8 个 LoRA 输入的
rank 维。

## 6. 块外小层

以下层不在块 kernel 中，host 端在切换 LoRA 时合并到 BF16 副本，或重算少量
派生表：

- token refiner 2 层（qkv/out/fc1/fc2）；
- `proj_in`（patch embed）与 `context_embedder`（文本投影）；
- 时间嵌入的 `proj_in/proj_out`；
- 每块 AdaLN 投影，以及 final AdaLN；
- 6 个 PDD 输出头。

AdaLN 不修改常驻 6 步参数表，而是先用合并后的 AdaLN 权重重算
`silu(temb) -> linear` 的 6 步表；只有 `50 * 6 * 6 * 5376` 个 BF16 值，切换
成本小。PDD 头和 patch/text 投影的合并也只在请求组合变化时做一次。

文本编码器上的 LoRA 本轮不支持：遇到 `text_encoder.*`、`vae.*` 或未知键必须
报错并列出所有未知键，绝不静默忽略。

## 7. 格式与键名映射

### 7.1 支持的格式

- diffusers/PEFT：`lora_A.weight`、`lora_B.weight`；alpha 可来自
  `network_alpha`、LoRA metadata 或每模块 `.alpha`，缺省 `alpha=r`。
- ComfyUI/kohya：`lora_down.weight`、`lora_up.weight`、可带 `.alpha`。
- 可选 `transformer.`、`model_0.transformer.`、`diffusion_model.`、
  `base_model.model.` 前缀。
- PEFT 的 `.default` adapter 后缀。

### 7.2 大块键映射

| 输入键（去掉前缀后） | 目标 |
|---|---|
| `transformer_blocks.{i}.attn.to_q` | block i qkv 的 q 段 |
| `transformer_blocks.{i}.attn.to_k` | block i qkv 的 k 段 |
| `transformer_blocks.{i}.attn.to_v` | block i qkv 的 v 段 |
| `transformer_blocks.{i}.attn.to_out.0` | block i out |
| `transformer_blocks.{i}.ff.net.0.proj` | block i fc1（B 交换半区） |
| `transformer_blocks.{i}.ff.net.2` | block i fc2 |
| `diffusion_model.blocks.{i}.attn.qkv_proj` | block i qkv 融合支路 |
| `diffusion_model.blocks.{i}.attn.out_proj` | block i out |
| `diffusion_model.blocks.{i}.mlp.fc1` | block i fc1（B 不交换） |
| `diffusion_model.blocks.{i}.mlp.fc2` | block i fc2 |
| `token_refiner.refiner_blocks.{i}.attn.to_q/k/v` | refiner i qkv |
| `token_refiner.refiner_blocks.{i}.attn.to_out.0` | refiner i out |
| `token_refiner.refiner_blocks.{i}.ff.net.0.proj` | refiner i fc1（B 交换半区） |
| `token_refiner.refiner_blocks.{i}.ff.net.2` | refiner i fc2 |
| `diffusion_model.token_refiner.blocks.{i}.attn.qkv_proj` | refiner i qkv |
| `diffusion_model.token_refiner.blocks.{i}.attn.out_proj` | refiner i out |
| `diffusion_model.token_refiner.blocks.{i}.mlp.fc1/fc2` | refiner i fc1/fc2（fc1 B 不交换） |
| `proj_in` / `patch_embed` | patch embed |
| `context_embedder` / `context_proj` | 文本投影 |
| `time_embedder.proj_in/proj_out` | 时间 MLP |
| `transformer_blocks.{i}.adaln_proj.linear` | block i AdaLN |
| `norm_out.linear` | final AdaLN |
| `pdd_proj_out.{i}` | PDD head i |

`lora_A/down` 方向固定为 `[rank, in]`，`lora_B/up` 为 `[out, rank]`。
若形状与目标层不匹配，报错并列出期望/实际形状。

FC1 行序结论：我们的 kernel 使用 `[silu-gate; up]`。Comfy/reference 的
`mlp.fc1` 已经是 `[gate; value/up]`，因此 `lora_B/up` **不交换**；diffusers
的 `ff.net.0.proj` 是 `[value; gate]`，因此 `lora_B` **必须交换半区**。
这与 diffusers 官方 `_convert_non_diffusers_minimax_h3_lora_to_diffusers`
的转换一致（`up_gate, up_value = up.chunk(2)`，输出
`cat(up_value, up_gate)`），见
`/data/junda/h3img/src/diffusers/src/diffusers/loaders/lora_conversion_utils.py`。

### 7.3 明确不支持的格式

- DoRA：`lora_magnitude_vector`、`dora_scale`；
- LoKr：`lokr_w1`、`lokr_w2`、`lokr_t2`；
- LoHa：`hada_w1_a`、`hada_w1_b`、`hada_w2_a`、`hada_w2_b`、`hada_t1`、
  `hada_t2`；
- LoRA-FA、VeRA、序列/嵌入层 LoRA、文本编码器和 VAE LoRA；
- 带非平凡 `rank_pattern`/`alpha_pattern` 且无法逐层解析的 adapter。

遇到上述模式直接抛 `UnsupportedLoraError`，错误信息包含文件、键名和原因。

后续方案：

- DoRA 可把 magnitude 向量折叠成每个输出行的缩放：先在 host 端计算
  `W0` 的行范数，再得到 `[out]` scale，块内只需在 LoRA 输出上乘行向量；
- LoKr 可离线用 SVD 把 Kronecker 增量截断到 `R_tier`，再写成普通 A/B；
- LoHa 可先离线重构完整 delta，再 SVD 截断到 `R_tier`；二者都只在加载期做，
  不改 kernel ABI。

## 8. 缓存、内存与切换

每个合并后的 LoRA 组合按块、按投影保存 A/B。BF16 理论大小：

| 投影 | R=64 合计/块 | R=128 合计/块 |
|---|---:|---:|
| qkv | 3.28 MiB | 6.56 MiB |
| out | 1.53 MiB | 3.06 MiB |
| fc1 | 4.16 MiB | 8.31 MiB |
| fc2 | 2.41 MiB | 4.81 MiB |
| 四投影合计 | 11.38 MiB | 22.75 MiB |
| 50 块 | 569 MiB | 1138 MiB |

加 refiner 和 padding 后约 `0.6 GiB`（r64）/`1.2 GiB`（r128）。较小 rank
仍按所选档补零，CMM 占用不降低，但不需要为每个 rank 单独编译；r16 的
diffusers 拆分 qkv 占 48 行，使用 r64 缓冲；r96 domokun 的 qkv 支路使用
r128 缓冲。以上是尺寸估算；本轮只允许使用 4090，没有新的板上 CMM 实测。

服务端策略：

1. 首次加载：解析 safetensors、校验全部键、映射、按 rank 拼接、上传 CMM；
2. 同一 `(content_hash, strength, 组合顺序)` 命中组合缓存，请求只绑定地址；
3. 单 LoRA 权重和缩放后的打包结果均进 LRU；CMM 余量低于安全线时逐出最旧项；
4. 常驻底模、AXModel 和 AdaLN 从不因 LoRA 切换重建；
5. 首版无 LoRA 请求不传 A/B，走原始 fast path；若支路开销实测 `< 2%`，后续
   改为绑定常驻零 A/B 的单 kernel 策略。

实测的加载、首次上传、缓存命中和 CMM 增量记录在 `REPORT.md`，脚本输出在
`logs/`。

## 9. 验收矩阵

- 数值：真实 hook 输入 + 真实 LoRA，CRUN 单块对 GPU 同方案 `cos >= 0.999`；
- identity：strength 0 与无 LoRA 输出逐位或 cos 等价；
- 叠加：两个 LoRA 的 GPU 参考与 NPU 组合结果一致；
- 性能：板上 BRUN 单块无 LoRA / r16 / r64 / r96-r128，支路目标 `<5%`，并据
  实测决定是否合并为只保留带支路 kernel；
- 服务：同进程连续请求不同 LoRA / 不同强度 / 无 LoRA，记录每次耗时与 CMM；
- 出图：板上 6 步图与 GPU 同 LoRA 图目视一致。

## 10. 已知边界

- 当前量化底模是 NVFP4，LoRA 支路 BF16；LoRA 不会改善底模量化误差。
- 6 步 PDD 采样对单步扰动敏感，板上 4 核不是位级可复现；整图比较使用目视
  加 latent cos/PSNR，不承诺位级相等。
- r64/r128 两档均已编；rank 65–128 自动选 r128，rank>128 报错。r128 的
  真实 CRUN 目前只覆盖 domokun r96（qkv r96、out r32、MLP 为零），其它格式
  和更高 rank 仍需更多真实样本。
- r128 的 1280/1536/4608 三档已完成单块 CRUN；板上 BRUN、整图、同进程切换和
  CMM 实测仍由 C++/板端流程负责。
