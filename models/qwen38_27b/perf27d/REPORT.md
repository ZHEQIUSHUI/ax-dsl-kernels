# perf27d：27B 长上下文 decode 定位与提速方案（先测量）

测量板：`.184`（AX8860，4 core，无风扇；`/data/qiushui/perf27d`，经 4090 跳板）。
所有 NPU 命令经 `/data/qiushui/lockrun.sh perf27d`；只按 PID 发 TERM，未用 SIGKILL/pkill。
编译与 CRUN 在 4090 完成。发布包只读：板上 `/data/qiushui/rel1109/27b`。
kernel 源：`ax-dsl-kernels/models/qwen38_27b`（分支 `perf27d`，base `b60fc30`）；
host：`llama`（分支 `perf27d`，base `8f0e59a2e`）。

状态：**测量与原型完成；u4 已移植 decode / verify4 / mtp.t1 并做板上 A/B**。理论下限、上下文曲线、
五段拆解、verify4/MTP/输出头、实现审阅全部完成；`KV_UNROLL=4`（两页预取 + 逐页顺序更新）在三条路径上
都是同一数学：decode 4k dump 逐 bit、verify4 4k dump 逐 bit、mtp.t1 4k `hnext/hraw` 逐 bit；PPL `-ub 1`
发布/候选都是 **10.9699**，`-ub 4` 候选落在发布自身的 run-to-run 散布内（§6.8）。MTP 端到端同温配对：
64k **12.28 → 14.10 tok/s**、120k **9.58 → 11.13 tok/s**（`n_predict=1024` 固定生成长度）。
剩余风险主要是发布栈自身的 run-to-run 非确定性（§6.7），不是 u4。

---

## 0. 一句话结论（当前）

- 发布 plain decode 的固定成本约 **16.66 ms/group（4 group/token）**，即 **66.6 ms/token 的 kernel 时间**；
  `lm_head` 实测 3.26 ms、host 约 2 ms，合计与发布 4k 13.5–13.8 tok/s（72–74 ms/token）一致。
- 长上下文的唯一显著增量是 **KV 历史页扫描**：实测 **29.2 µs / 256-token page / group**（4 group 合计 **0.117 ms / 256-token page**，即 **0.456 µs / cached token**），
  即 **7.3 µs/page-layer**；每 page-layer 读 512 KiB，边际有效带宽只有 **~72 GB/s**，
  约为无历史整组实测 **198.6 GB/s**（3.234 GB / 16.67 ms）的 **36%**，或 MLP 段 **218 GB/s** 的 **33%**。
- 换算成每 token：4k **1.9 ms（2.7%）**、64k **29.5 ms（30.6%）**、120k **54.6 ms（45.1%）**。
  分段实测（4k，五段相减闭合到 ±0.03 ms）：MLP **10.44 ms/group（60.9%）**、
  GDN 分支（投影+recurrent/conv state）**4.54（26.5%）**、
  attention 分支（qkv/o 投影+score/value+KV 写，不含历史）**1.28（7.5%）**、
  KV 历史 **0.47（2.7%）**、骨架 **0.43（2.5%）**。
- 线性拟合 `t(nblk) ≈ 16.65 ms + 0.0292 ms × nblk`（每 group），
  与 4k/16k/32k/64k/128k/256k 实测偏差 <0.5%。
  外推 120k（nblk=468）：**~30.32 ms/group → ~121.3 ms kernel + 3.3 ms lm_head + ~6.9 ms host ≈ 131.5 ms/token ≈ 7.6 tok/s**；
  实测 plain 120k **131.5 ms/token（7.60 tok/s）**，与发布 7.7 一致。
- 实现上的直接原因：每页一次 `index_select` 拉整页 `2*256*4*256 = 512 KiB`，
  7.29 µs/page-layer 中数据搬运按 218 GB/s 只需 2.4 µs，**每页固定/依赖开销约 4.9 µs**
  （35B 同法测得固定约 3 µs），且页循环无展开/无显式预取重叠；
  4 核按页号 `c, c+4, ...` 切分，每核仍对全部 24 个 Q head 做 score/value（4× 冗余计算），
  但 KV 字节没有重复读。verify4 每页只读一次，4 行共享同一页；KV 读不随行数翻倍，计算随行数增加。
- **原型已实测（推荐形态 u4）**：`KV_UNROLL=4`（两页预取、逐页顺序更新）把页边际
  **29.17 → 19.91 µs/nblk/group（−31.8%）**，有效带宽 **71.9 → 105.4 GB/s**；因为算子/顺序与发布完全相同，
  4k dump **逐 bit 相同**、PPL `-ub 1` 完全一致（10.9699）。端到端 64k/120k 不能用“逐字一致”作门禁：
  发布栈自身 run-to-run 就会在近似并列处分叉（第二轮 §9 给出 64k/120k 的重复运行与 logprob 证据）。
  端到端 plain **64k 103.74 → 94.76 ms（9.64 → 10.55 tok/s）**、**120k 131.69 → 115.58 ms（7.59 → 8.65 tok/s）**。
- 更激进的 `KV_UNROLL=2`（两页合并 softmax）再快 0.6–2.6 ms，但改了 fp 结合顺序，120k 贪心会分叉，
  **只作对照、不作发布候选**。u4 已同时移植到 verify4/MTP：verify4 页边际 **32.39 → 19.27 µs/nblk/group**
  （64.7 → 108.8 GB/s，−40.5%），`mtp.t1` **8.17 → 6.42 µs/nblk**（−21%）；同温 MTP 端到端
  64k 轮时间 **147.1 → 133.5 ms（−9.2%）**、120k **191.4 → 165.0 ms（−13.8%）**。详见 §6.8。

---

## 1. 理论带宽下限（发布 bank 实际字节）

### 1.1 每 token 字节

数据来自 `manifest.json` 的 `bytes`，并用板上真实 dump 的 77 个输入文件大小逐个核对（全部一致）。

| 段 | 计算 | 字节/token |
|---|---:|---:|
| 16 层 bank 权重（MXFP4 + E8M0 scale） | 4 group × 3,233,873,920 B | **12,935,495,680** |
| 小 pack（p4/pw/ps/pf/pb）+ x/cs/pn/mask | 4 × 2,376,334 B | **9,505,336** |
| GDN recurrent + conv state 读写 | 12 层 × 2 × 3,207,168 B × 4 group | **307,888,128** |
| KV 新行写入 | 32 层行 × 4 head × 256 dim × 1 B | **32,768** |
| `lm_head`（MXFP4 248320×5120 + scale） | 635,699,200 + 39,731,200 | **675,471,364** |
| `lm_head` logits 写（248320 f32） | 248320 × 4 | **993,280** |
| **合计（不含 KV 历史）** | | **13,929,386,556 (13.93 GB)** |
| KV 历史 | ctx × 32,768 B | **ctx × 32 KiB** |

> 每 cached token：16 个 attention 层 × 2(K/V) × 4 KV head × 256 dim × 1 B = **32,768 B**。
> 每 page（256 token）全模型：16 × 512 KiB = **8 MiB**。
> GDN state 每层读+写 = 2 × [(48×128×128 f32) + (3×10240 bf16)] = 6,414,336 B，12 层 × 4 group 即上表 307.9 MB。
> 小 pack 的 mask 按 256k 的 512 KiB 计；4k 时少约 2 MB，对结论无影响。

按 manifest/布局逐段核对（每 group）：
**MLP 2,272.8 MB + GDN 738.4 MB + attention 222.8 MB = 3,234.0 MB**，与 16 层 bank 字节一致。

### 1.2 下限表

三个参考带宽都来自本次实测：**218 GB/s** 是 MLP 段（最大连续权重流，2.2728 GB / 10.44 ms），
**198.6 GB/s** 是无历史整组（3.234 GB / 16.67 ms），**194 GB/s** 是保守值。
注意：218 已是目前观测到的最好段，不能假设 GDN/attention 也能达到；整组 198.6 才是现成路径的现实上限。

| ctx | KV 历史字节 | 总字节 | 下限 @218 GB/s | @198.6 GB/s | @194 GB/s | nblk/group |
|---:|---:|---:|---:|---:|---:|---:|
| 4k | 134.2 MB | 14.064 GB | **64.5 ms** | 70.8 ms | 72.5 ms | 16 |
| 16k | 536.9 MB | 14.466 GB | **66.4 ms** | 72.8 ms | 74.6 ms | 64 |
| 32k | 1.074 GB | 15.003 GB | **68.8 ms** | 75.5 ms | 77.3 ms | 128 |
| 64k | 2.147 GB | 16.077 GB | **73.8 ms** | 80.9 ms | 82.9 ms | 256 |
| 128k | 4.295 GB | 18.224 GB | **83.6 ms** | 91.8 ms | 93.9 ms | 512 |
| 256k | 8.590 GB | 22.518 GB | **103.3 ms** | 113.4 ms | 116.1 ms | 1024 |

发布实测（团队数字）：plain 4k 13.4–13.6 tok/s（73.5–74.6 ms）、64k 8.9（112 ms）、120k 7.7（130 ms）。
本次实测 4k kernel 68.7 ms + lm_head 3.3 + host ~2 = 74 ms，正好落在 194 GB/s 线上；
64k/120k 明显高于下限（96.6 / 121.3 ms kernel），差额正是 KV 页扫描低效（见 §2）。
4k 仍有约 4–5 ms/token 的“把 GDN/attention 也提到 218 GB/s”的理论空间，但 GDN 含串行 recurrent，
不能全靠带宽解释（见 §5）。

---

## 2. 板上上下文曲线（真实 4k dump + 等价页数输入）

### 2.1 输入与防挂板

- 真实 4k dump：发布 `llama-completion -c 8192 -b 4096 -ub 4096 -f p4k.txt -n 2`，
  `GGML_AXERA_DUMP_ROLE=decode.group`、`GGML_AXERA_DUMP_CALL=0` 抓取。
  77 个输入文件字节数与 manifest 完全一致；`pn=(3908,16,7748)`，mask 为真实 causal mask。
- **状态清零**：decode group 的 `kv3/7/11/15` 与 `st/cq/ck/cv` 是 **output only**（`iojson` 核对 77 in / 53 out），
  `axrun` 分配输出时清零、不从 `out_*.bin` 读初值，所以回放里的 KV 历史与 recurrent state 都是 0。
  这对计时无损（读的字节数相同），但数值结论只覆盖“同一输入下两 kernel 等价”，见 §6.6。
- 16k–256k：同一份真实权重/x/cs，仅把 `pn` 改为 `(ctx-1, ceil(ctx/256), page_stride+row)`，
  mask 的对应页填 0（全可见）。**这是“页数/字节等价”输入，不是真实提示词**；
  它保持每页 512 KiB 的 KV 读取量和相同循环次数，因此对时钟/带宽测量有效，但不用于数值正确性结论。
  4k 使用真实 mask（374 个非零字节）。
- 板上每个 dir 用 symlink 指向真实权重；CMM 需求：输入 3.236 GB + 输出 2.186 GB ≈ **5.42 GB**，
  板上空闲 CMM 约 46 GB。256k 也满足，故一并跑了。

### 2.2 实测（`axrun` 20 runs；温度 39–43 °C）

| ctx | nblk/group | ms/group | 与拟合残差 | 每 nblk 增量 |
|---:|---:|---:|---:|---:|
| 4k | 16 | **17.13** | +0.01 | — |
| 16k | 64 | 18.56 | +0.02 | 29.2 µs |
| 32k | 128 | 20.43 | +0.02 | 29.2 µs |
| 64k | 256 | 24.12 | -0.02 | 29.2 µs |
| 128k | 512 | 31.59 | -0.02 | 29.2 µs |
| 256k | 1024 | 46.55 | +0.01 | 29.2 µs |

拟合：**t(nblk) = 16.674 ms + 0.029165 ms × nblk**（R² = 0.99999）。
4 group/token，所以 KV 边际 = **0.1168 ms / 256-token page**（全模型 4 group），即 **0.456 µs / cached token**。

### 2.3 隔离历史扫描：`nblk=0`

用真实 4k 权重/x/cs/mask，只把 `pn[1]` 改成 0（不扫描历史，仍写当前 KV 行）：

| 变体 | ms/group（3×20 runs） |
|---|---:|
| full 4k（nblk=16） | 17.11 / 17.16 / 17.13 |
| `nblk=0` | 16.69 / 16.63 / 16.66 |

差值 **0.47 ms/group** = 16 page × 4 layer × **7.3 µs/page-layer**，
与长上下文斜率完全一致。**KV 扫描是上下文相关成本的 100% 来源（在当前 kernel 中）。**

### 2.4 有效带宽

- 每 page-layer：`2 × 256 × 4 × 256 = 524,288 B`。
- 7.29 µs → **71.9 GB/s**；4 layer/group → 2 MiB / 29.16 µs = **72.0 GB/s**。
- 对比同板同包实测的分段有效带宽：
  MLP **217.7 GB/s**（2.2728 GB / 10.44 ms）、无历史整组 **198.6 GB/s**、
  GDN 分支 **179.4 GB/s**（(738.4+77.0) MB / 4.544 ms）、attention 分支 **174.2 GB/s**（222.8 MB / 1.28 ms）。
  KV 扫描只有最好段的 **33%**。
- 512 KiB @ 218 GB/s 只需 **2.40 µs**，实测 7.29 µs，即每 page-layer 有 **4.9 µs** 的固定/依赖开销
  没有与搬运重叠。35B 同法测得固定开销约 3 µs；27B 的 page 是 35B 的 2 倍，
  若固定开销同为 3 µs，则搬运段只有 (7.29−3)=4.29 µs → 122 GB/s，
  说明页内 gather→score→softmax→value 的串行依赖仍在关键路径上。
  35B 的“固定 3 µs + 1.8 µs 搬运”对应 256 KiB/page-layer；27B 是 512 KiB/page-layer，
  所以固定开销占比应更低，但实测仍只有 71 GB/s，说明页内 gather/softmax 依赖链也在关键路径上。

---

## 3. attention 历史 KV 实现审阅（源码事实）

文件：`ax-dsl-kernels/models/qwen38_27b/decode/q35_group.py`。

- 布局：`kv<j> [NBLK=1024, 2, BC=256, HKV*D=1024]` FP8 E4M3，静态 `KV8_SCALE=8`；
  每层 512 MiB，16 层共 8 GiB。页大小 256 token。
- 写：`kv_write_paged` 把当前 K/V 行（各 `HKV*D=1024` B）`select_scatter` 进页；
  随后 `index_select` 读回 1 个元素并乘 0，作为“本核 store 已落地”的依赖屏障。
- 读：`attention_split_qa` 对每个分到的页做
  `index_select(kv.reshape(NBLK, 2*BC*HKV*D), index)` → `(2*BC, HKV*D)`，
  即**一次拉整页 512 KiB**（K 256 KiB + V 256 KiB），再切 K/V。
- 4 核切分：`range(start=c, step=4, stop=nblk)`，**按页 round-robin**；
  每核对每一页计算**全部 24 个 Q head × 4 个 KV head** 的 score 和 value，
  最后只在 shared OCM 合并各核的 `mi/li/oi`，每核写出自己的 6 个 Q head。
  → KV 字节不重复，但 score/value 计算是 **4× 冗余**（每核都算 24 head）。
- 循环：单层一个串行 `ax.dsl.range`；页内 `index_select`、score matmul、softmax、
  value matmul、online-softmax 更新依次依赖；**没有页级 unroll、没有下一頁预取、
  没有把 gather 与上一页的 matmul 重叠**。
- `nblk` 从 `pn[1]` 读入，所有 4 个 attention 层共用同一个 `nblk`。
- 每页每核的实际工作量：`kv_page` 拉 512 KiB → 4 个 KV head × 24 个 Q head 的 score
  （4×256×256 MAC）→ 行 max/exp/sum → 4 个 KV head × 24 Q head 的 value matmul → 重标定并累加。
  这些都在同一个 range body 里串行，编译器只能在本页内调度；页与页之间没有可重叠的独立工作。
- **o_proj 是普通 GEMV，不是 35B 的 NMC 路径**：`wo = strip(m["w_o"], c*QH*D, (c+1)*QH*D)`，
  `q.proj(gated, wo)` 后交给 `reduce()` 做 4 核 fp32 求和。GDN 的 `w_out` 同构。
  这与 MLP down-projection 的 `strip(w_down, fs)` + `reduce` 完全一样，而 MLP 段实测 217.7 GB/s；
  所以 35B 的 o_proj 低效结论**不适用于 27B**。

### verify4（MTP 4 行）

`verify/verify_group_m4.py` 使用 `G.attention_split_qa_rows`：
每个 KV 页只 `kv_page()` 一次，然后对 `T=4` 行分别做 score/value，mask 用 4 份。
因此：

- **KV 历史读不随行数翻倍**：4 行共享同一页，每页仍是 512 KiB。
- score/value 计算约 **4×**；online-softmax 状态也是 4 份。
- 权重（qkv/o/mlp）在 4 行间共享（一次 matmul 的 M=4），这也是 MTP 的主要收益来源。
- 实测（§4.3）：verify4 的页边际 = **32.42 µs/nblk/group → 64.7 GB/s**，比 decode 的 71.9 GB/s
  低 11%，增量正是 4 行 score/value；ntok=1..4 的固定成本相同（18.7 ms/group，±0.8%），
  证明“每页读一次、4 行共享”在硬件上也成立。
- `mtp.t1` 不走 `attention_split_qa_rows`，而是 `mtp/mtp_kernel.py` 自己的
  `attention_split_qa_pre`；它的 KV 是 **bf16 1 MiB/page**（`mtp/build_mtp.py` 的 `kv` dtype），
  单页循环，实测 8.17 µs/nblk → **128 GB/s**（bf16 页更大，固定开销占比更低）。

---

## 4. verify4 / MTP / 输出头实测

### 4.1 4k 真实输入（host `GGML_AXERA_REPEAT_ROLE`，同包同输入）

| role | 输入（真实 4k dump/prompt） | ms/call | 备注 |
|---|---|---:|---|
| `decode.group` | 真实 4k dump，nblk=16 | **17.13 / group** | 4 group/token = 68.5 ms |
| `decode.verify` | 真实 MTP 第 1 次 verify，nblk=15，ntok=4 | **18.74 / group** | 4 group/round = **74.9 ms** |
| `mtp.t1` | 真实第 1 次 draft，nblk=15 | **1.85 / draft** | |
| `lm_head` | 真实 decode hidden，4 行 | **3.255 / call** | 675.5 MB → 207 GB/s |
| `lm_head.draft` | 真实 draft hidden | **0.963 / call** | 178.3 MB → 185 GB/s |

`decode.verify` 的 18.74 ms 与发布 README 的 “verify 74.6 ms/round”（4 group）完全吻合；
`mtp.t1` 的 1.85 ms 也解释了三 draft 约 5.5 ms 的 kernel 部分。

### 4.2 verify4 的行缩放

同一真实 verify dump，只改 `ntok`：

| ntok（有效行） | 4 | 3 | 2 | 1 |
|---|---:|---:|---:|---:|
| ms/group | 18.708 | 18.866 | 18.718 | 18.727 |

**1–4 行成本相同（±0.8%）**：verify4 是权重流主导，行数只增加很小的 matmul；
KV 页只读一次，4 行共享。因此 MTP 的 verify 吞吐主要取决于“每轮一次 3.236 GB 权重流”，
而不是行数。

但 verify4 每 group 额外写 `ssnap = 151 MB`（4 行 × 12 个 GDN 层的 f32 状态快照），
4 group 即 **604 MB/round ≈ 3.1 ms**（按 194 GB/s）。这解释了 verify 相对 decode 的固定增量：
`18.24 − 16.67 = 1.57 ms/group`（6.3 ms/round）；其中约 0.78 ms/group 是 ssnap 写，
其余是 4 行 mask/attention/state 的固定成本。**ssnap 是 MTP 的一个明确优化目标（见 §6）。**

### 4.3 verify4 / mtp.t1 的上下文缩放（真实权重，页数等价输入）

verify4（ntok=4，mask 全可见，pn 页数按 ctx）：

| nblk/group | 64 | 256 | 512 | 1024 |
|---|---:|---:|---:|---:|
| ms/group | 20.31 | 26.57 | 34.85 | 51.43 |

拟合：**18.24 ms + 0.03242 ms × nblk** per group。
边际 = 32.4 µs / nblk / group；每 nblk 读 4 layer × 512 KiB = 2 MiB →
**64.7 GB/s**（每 page-layer 8.1 µs）。比 decode 的 29.16 µs / 71.9 GB/s 慢 **11%**，
增量来自 4 行 score/value 计算。

mtp.t1（真实 4k 输入 + 页数等价）：

| nblk | 15 | 16 | 64 | 256 | 512 |
|---|---:|---:|---:|---:|---:|
| ms/call | 1.849 | 1.847 | 2.246 | 3.815 | 5.905 |

拟合：**1.723 ms + 0.00817 ms × nblk**。**MTP 的 KV 是 bf16**（`mtp/build_mtp.py` 的 `kv` 是
`(NBLK, 2, BC, HKV*D)` bf16），每 page **1 MiB**，所以边际有效带宽是 **128.4 GB/s**，
不是 decode 的 512 KiB/page 口径；这也说明 bf16 MTP cache 的扫描效率反而是 decode fp8 cache 的 1.8 倍，
进一步支持“decode 的 72 GB/s 不是硬件限制，而是每页固定开销/依赖链”的判断。
固定 1.723 ms 对应 225.7 MB 权重流 → 131 GB/s（小 kernel，效率低于 decode group）。

### 4.4 端到端（真实长文本，同发布包；板温 40→52/59 °C）

| 模式 | 实际 prompt tokens | ms/token | tok/s | 备注 |
|---|---:|---:|---:|---|
| plain 64k | 64,562 | **104.17** | **9.60** | 与模型 99.8 + host ~4.4 一致 |
| plain 120k | 119,784 | **131.54** | **7.60** | 与模型 124.7 + host ~6.8 一致；发布 7.7 |
| MTP 64k | 64,562 | 89.4 | **11.19** | draft 108 / accepted 26 |
| MTP 120k | 119,784 | 102.7 | **9.74** | draft 98 / accepted 30 |

> 发布 MTP 数字是 17.9 / 13.6 tok/s，但接受率/提示词不同；本次 book_en 提示词的接受率只有
> 0.24 / 0.31（每 draft），所以端到端 tok/s 不能直接对比。**kernel 时间与接受率无关**：
> 120k 时每轮 verify 4×~33 ms + 3 draft ×~5.5 ms + lm_head/draft head + host ≈ 165–200 ms/round。
> MTP 在长上下文的瓶颈已经从“verify 权重”转向 **verify 的 KV 页扫描 + ssnap 写**。

### 4.5 MTP 轮次模型（用于 §6 预测）

每轮（3 draft）时间：

```
T_round(nblk) ≈ 4*(18.24 + 0.03242*nblk)      # verify4
              + 4*(0.78)                        # ssnap 已含在 18.24
              + 3*(1.723 + 0.00817*nblk)        # mtp.t1
              + 3*0.963                          # draft head
              + 3.255                            # lm_head
              + host (~8 ms, 长上下文实测更大)
T_token = T_round / (1 + accepted_per_round)
```

4k（nblk=16）：≈ 74.9 + 5.5 + 2.9 + 3.3 + host ≈ 94.6 + host；实测 4k MTP 轮 ~103 ms（host ~8）。
120k（nblk=468）：≈ 133.6 + 16.7 + 2.9 + 3.3 + host ≈ 156.5 + host；
实测轮 ~201 ms（host/其他 ~44 ms，待真实 `REPEAT_ROLE` 复核）。

---

## 5. 分段拆解

### 5.1 已实测的分段（4k / 64k，真实 4k dump + 页数等价输入）

变体均用同一份发布 bank/pack、同一真实 4k 权重/x/cs/mask。SKIP 的语义是“去掉该层的那一段、保留该层的 MLP”：
`skipgdn` 把 12 个 GDN 层换成纯 MLP，`skipattn` 把 4 个 attention 层换成纯 MLP，
`skipmlp` 去掉 16 层 MLP，`bare` 去掉全部子图。相减不严格可加，但下面五段闭合到 ±0.03 ms，标为**可靠**。

| 段 | 4k ms/group | 64k ms/group | 4k 占比 | 64k 占比 | 依据 |
|---|---:|---:|---:|---:|---|
| **全部** | 17.13 | 24.12 | 100% | 100% | 曲线 |
| **MLP**（16 层 gate/up/down） | **10.44** | **10.44** | 60.9% | 43.3% | full − skipmlp |
| **GDN 分支**（qkv/z/b/a/out 投影、conv、recurrent state 读写） | **4.54** | **4.54** | 26.5% | 18.8% | full − skipgdn |
| **attention 分支**（qkv/o 投影、score/value、KV 写；不含历史） | **1.28** | **1.30** | 7.5% | 5.4% | full − skipattn − KV |
| **KV 历史页扫描** | **0.47** | **7.45** | 2.7% | 30.9% | full − full(nblk0) |
| **骨架/launch** | **0.43** | **0.43** | 2.5% | 1.8% | bare |
| 合计 | 17.16 | 24.16 | | | 相减非严格，闭合 ±0.03 |

原始变体（同温 39–42 °C）：

| 变体 | 4k ms/group | 64k ms/group | 说明 |
|---|---:|---:|---|
| full | 17.133 | 24.123 | 曲线 |
| `skipgdn` | **12.588** | **19.565** | 差 4.54 ms 与 ctx 无关 → GDN 分支纯固定成本 |
| `skipattn` | **15.383** | **15.374** | 差 1.75 / 8.75 ms；64k 多出的 7.0 ms 全是历史扫描 |
| `skipmlp` | 6.713 | 13.746 | nblk=0 6.2375；历史斜率 29.3–29.7 µs/nblk |
| `bare` | 0.429 | 0.429 | 只保留 x 拷贝 |

`skipattn` 在 4k 与 64k 几乎相同（15.383 / 15.374），直接证明**上下文相关成本 100% 在 attention 历史页扫描**；
`skipgdn` 在两 ctx 也相同（12.588 / 19.565 的差 = full 的 KV 增量），说明 GDN 与上下文无关。
`skipmlp` 的 nblk 斜率 29.3–29.7 µs 与 full 的 29.165 µs 一致（**可靠**）。

### 5.2 每 token（×4 group）与长上下文外推

| 段 | 4k ms/token | 64k ms/token | 120k ms/token | 120k 占比 |
|---|---:|---:|---:|---:|
| MLP | 41.8 | 41.8 | 41.8 | 34.4% |
| GDN 分支 | 18.2 | 18.2 | 18.2 | 15.0% |
| attention 分支（不含历史） | 5.1 | 5.2 | 5.2 | 4.3% |
| KV 历史页扫描 | 1.9 | 29.5 | 54.6 | 45.0% |
| 骨架 | 1.7 | 1.7 | 1.7 | 1.4% |
| **group kernel 合计（实测曲线）** | **68.5** | **96.5** | **121.3** | |
| `lm_head` | 3.3 | 3.3 | 3.3 | |
| host/其他（实测端到端 − kernel − lm_head） | ~2 | ~4 | ~7 | |
| **端到端预测** | **~73.8** | **~103.8** | **~131.6** | |

端到端实测：plain 64,562 tokens **104.17 ms/token（9.60 tok/s）**、
119,784 tokens **131.54 ms/token（7.60 tok/s）**。预测与实测差 <1%，**可靠**。

> 结论：**4k 时 MLP 是大头（60.9%），长上下文时 KV 页扫描成为第一大头（120k 45.0%）**。
> GDN 18.2 + attention 5.2 = 23.4 ms/token 是第二块固定成本；MLP 41.8 ms/token 是最大固定成本。
> 短上下文只能优化 GDN/attention 与 MLP 的有效带宽（上限约 4 ms/token），长上下文优先 KV 页扫描。

### 5.3 分段带宽与 o_proj 结论

| 段 | 每 group 字节 | 实测 ms/group | 有效带宽 | 同 218 GB/s 应为 | 差额 |
|---|---:|---:|---:|---:|---:|
| MLP | 2,272.8 MB | 10.44 | **217.7 GB/s** | 10.44 | 0 |
| GDN（权重 738.4 + state 77.0） | 815.4 MB | 4.54 | **179.4 GB/s** | 3.74 | 0.80 |
| attention（权重 222.8，不含历史） | 222.8 MB | 1.28 | **174.2 GB/s** | 1.02 | 0.26 |
| KV 历史（每 nblk） | 2 MiB | 0.0292 | **71.9 GB/s** | 0.0096 | 0.0196 |
| 骨架 | — | 0.43 | — | — | — |

**o_proj 不是 35B 那个 NMC 问题**：27B decode 的 `q35_group.py` 里 GDN `w_out` 和 attention `w_o` 都是
`q.proj(gated, strip(w, c*K, (c+1)*K))` + 4 核 fp32 `reduce`——每核读 1/4 的 K 行、算完整 5120 输出、
共享 OCM 求和。这和 MLP 的 `down` 投影是**同一个结构**（`strip(w_down, fs)` + `reduce`），
而 MLP 段整体跑到 217.7 GB/s。所以 35B 的 “o_proj 只有 77–81 GB/s” 结论**不能迁移到 27B**；
27B 的 o_proj 没有单独的低效证据。

GDN 的 0.80 ms/group 差额更可能是 **144 次串行 `gdn_recurrent_step`**（每核每 group 12 层 × 12 个 value head）
及 conv/norm 的延迟，而不是带宽：state 本身只有 77 MB/group（@218 为 0.35 ms）。
attention 的 0.26 ms/group 里包含 score/value 的 4× 冗余计算（每核对全部 24 个 Q head 做）。

骨架 0.43 ms/group 是 `bare`（所有子图都跳过、只留 x 拷贝）的上界；16 层 group 的真实 launch/handoff 已包含在
各段里，不额外重复计。

### 5.4 prof 构建的等价性（防止“变体本身改变了 kernel”）

- `build_variants.sh` 用同一份源、同一 pack 布局、同一 `G=16` 形状构建；`KV_UNROLL=1`、`SKIP=` 为空时，
  与发布 kernel 的差别只有 kernel 名。
- 实测：`prof_none` 在同一份 4k dump 输入上 `out_out.bin` 与发布 kernel **逐 bit 相同**
  （md5 `fcfaece6befecf4a0875e36f69334086`）；用时 **17.098 / 24.108 ms/group**
  对比发布 17.133 / 24.123（−0.2% / −0.06%，温 41.3→42.8 °C）。
- 因此后续变体（skipgdn / skipattn / skipmlp / bare / KV_UNROLL=2）与它的差就是改动本身。
- **陷阱**：`dump_4k_full/out_out.bin` 是抓取进程的**另一次**调用的输出（与本 dump 的 pn 不对应；
  直接比较 cos 只有 0.556），不能当数值基线。基线必须用同一批输入重跑发布 kernel 得到。

---

## 6. 改法排序与预测（含实测原型）

### 6.1 已实测原型：`KV_UNROLL=2`（两页/迭代）

实现（`q35_group.py attention_split_qa_u2`，默认关闭）：每核按自己的页序一次处理两页（c, c+4），
**两个 `kv_page` 都在任何数学之前发出**，两页共用一次 online-softmax 更新（max/exp/sum 在 2×BC 上）；
主循环覆盖 8 页整数倍前缀，余数（<8 页）走原单页循环。页集合、mask、KV 写完全不变；仅 KVF8 decode 路径。

数值：同一份 4k dump 输入（nblk=16，16 页全部走主循环）下，`out_out.bin` 与发布 kernel **逐 bit 相同**
（md5 `fcfaece6befecf4a0875e36f69334086`；对照 `prof_none` 也相同）。

| ctx | nblk/group | 发布/对照 ms/group | `KV_UNROLL=2` | 差值 |
|---:|---:|---:|---:|---:|
| nblk=0 | 0 | 16.65–16.69 | 16.677 | ~0 |
| 4k | 16 | 17.133 | 17.043 | −0.09 |
| 16k | 64 | 18.559 | 17.941 | **−0.62** |
| 32k | 128 | 20.426 | 19.171 | **−1.26** |
| 64k | 256 | 24.123 | 21.644 | **−2.48** |
| 128k | 512 | 31.589 | 26.467 | **−5.12** |
| 256k | 1024 | 46.548 | 36.135 | **−10.41** |

拟合：**t = 16.734 ms + 0.018970 ms × nblk**（残差 ≤0.06 ms），对照发布 **16.674 + 0.029165 × nblk**。

- 页边际 **29.17 → 18.97 µs/nblk/group（−35.0%）**；有效带宽 **71.9 → 110.5 GB/s**。
- 固定部分不变（16.734 vs 16.674，差在温度/测量噪声内）；收益全部来自每页固定/依赖开销的摊薄。
- 每 256-token page 的 KV 成本（4 group 合计）：**0.1167 → 0.0759 ms**（**−0.0408 ms/page = −0.159 µs/cached token**）。
- 每 token 省：**4k 0.65、16k 2.6、64k 10.4、120k 19.1、128k 20.9 ms**。
- 代价：全量 G=16 编译从 ~5 min 涨到 ~75 min（`SIM=0` 直接编）；模型 49.7 → 51.8 MB。运行期无额外权重/显存。

### 6.2 改法排序（收益、位置、工作量、风险）

收益按每 token（4 group 已乘）；`4k/64k/120k` 的 nblk 取 16/253/468。
“可靠”= 已实测；“推测”= 同结构外推，需要再验证。

| 排序 | 改法 | 预计省 ms/token（4k / 64k / 120k） | 改哪里 | 工作量 | 风险 | 可靠性 |
|---:|---|---|---|---|---|---|
| **1** | **KV 两页预取 + 逐页顺序更新（`KV_UNROLL=4`，逐 bit）** | **plain 实测 0.59 / 9.12 / 16.11** | `attention_split_qa_u4` | M（已完成） | **低：4k dump 逐 bit；端到端门禁改用 PPL/needle/分布（§9）** | **可靠（实测）** |
| 1b | 两页合并 softmax（`KV_UNROLL=2`，再快 0.6–2.6 ms） | 0.65 / 10.4 / 19.1（实测） | `attention_split_qa_u2` | M（已完成） | 中：改了 fp 结合顺序，120k 贪心会分叉 | 可靠（实测），**不建议发布** |
| 2 | 两页相邻页 + 单次 1 MiB gather（`KV_UNROLL=3`） | 目标再 10–25%（u4 之上 64k 1–2.5 / 120k 2–5） | `kv_page2` + `attention_split_qa_u3` | M（已实现，编译失败） | 中：页→核映射改变，跨核归约顺序也变，**不可能逐 bit** | 推测 |
| **3** | **把 u4 的两页预取移植到 verify4 rows（已完成）** | **MTP 每轮：64k 13.2 / 120k 24.5 ms（实测）** | `attention_split_qa_rows` | M（已完成） | **低：4k out 逐 bit；页边际 −40.5%** | **可靠（实测）** |
| **4** | **`mtp.t1` 的 bf16 页也用两页预取（已完成）** | **MTP 每轮：64k 1.3 / 120k 2.5 ms（实测）** | `mtp/mtp_kernel.py` | S–M（已完成） | **低：4k hnext/hraw 逐 bit** | **可靠（实测）** |
| **4b** | **三条路径全部换 u4（decode+verify4+t1）** | **MTP 端到端实测：64k −10.5 ms/token（12.28→14.10 tok/s）；120k −14.6 ms/token（9.58→11.13 tok/s）** | `cand_full/kernels` | 已完成 | 低；仍受发布栈非确定性影响 | **可靠（同温配对）** |
| 5 | verify4 `ssnap` 减半/按需 | MTP：~1.5 ms/round（604 MB/round 的一半） | `verify_group_m4.py` + host | S–M | 低–中（rollback 数值） | 由字节数推得 |
| 6 | GDN 分支（179 GB/s + 串行 recurrent） | 上限 3.2（全 ctx）；实际可能 1–2 | GDN recurrent/conv 调度 | L | 中（数值） | 推测（0.80 ms/group 差额实测） |
| 7 | 去掉每核 4× 冗余 score/value | decode ≤1.0；verify4 页成本 8.1→7.3 µs | 页/头 2D 切分 + partial 交换 | M–L | 中 | 推测 |
| 8 | 页大小 256→512 | 在 #1 之后再省 10–20% 扫描 | host 页表 + pack + prefill | L | 高（ABI/页表全改） | 推测，不叠加 #1 的全部收益 |

### 6.3 端到端实测（含 lm_head 与 host；同包、同输入、同温成对跑）

候选 `cand4/kernels/`：其余文件全部 symlink 到发布 kernels，唯一替换是 decode group 的
`qwen38_27b_group16_..._kvf8_ks.axmodel` → `KV_UNROLL=4`（同 manifest、同 GGUF、同 prompt、同 seed）。

| 场景 | 发布 kernel | u4 候选 | 变化 | 板温 |
|---|---:|---:|---:|---:|
| plain 64k（64,562 tok，63 runs） | 103.74 ms / 9.64 tok/s | **94.76 ms / 10.55 tok/s** | **−8.98 ms / +9.4%** | 39.8→51.8 / 51.8→52.6 °C |
| plain 120k（119,784 tok，63 runs） | 131.69 ms / 7.59 tok/s | **115.58 ms / 8.65 tok/s** | **−16.11 ms / +14.0%** | 52.6→51.8 / 51.8→52.6 °C |
| greedy 64k，16 tok | 105.00 ms/tok | 95.94 ms/tok | −9.06 ms | 高热 |
| greedy 120k，12 tok | 132.40 ms/tok | 118.36 ms/tok | −14.0 ms | 52.6→53.3 °C |

- kernel 级预测 64k −9.4、120k −17.0 ms；64k 反向配对后两轮均值 −9.12 ms，120k 实测 −16.11 ms
  （差 0.3 / 0.9 ms，约 0.3–1%）。
  64k 的发布跑从 39.8 °C 起步、候选跑从 51.8 °C 起步（约 1–2%），是差额的一部分；host/lm_head 固定项不变。
- **短跑贪心输出逐字相同**（16/12 token；长跑会暴露发布栈自身分叉，见第二轮 §9）：
  - 64k（n=16）：发布与 u4 都是 `o say that we have been very happy.\"\n\nIn the effusion of`；
  - 120k（n=12，`p120k.txt`）：发布与 u4 都是 `24 hours on the road, and he came here but`。
- **needle 命中**（针在 50% 深度，问 code）：
  - 64k（n=20）：发布与 u4 都输出 `The secret access code for the museum archive is DAWN-4721.`
  - 120k（n=16）：发布与 u4 都输出 `The secret access code for the museum archive is DAWN-472`（n 截断）。
- **4k dump 输入**：发布 / u2 / u4 的 `out_out.bin` 全部 md5 `fcfaece6befecf4a0875e36f69334086`（逐 bit）。

### 6.4 u4 的 kernel 曲线（与发布/u2 同温 A/B/C，20 runs，39–43 °C）

| ctx | nblk/group | 发布 ms/group | u2 | **u4** | u4−发布 |
|---:|---:|---:|---:|---:|---:|
| 4k | 16 | 17.088 | 16.981 | **17.011** | −0.08 |
| 16k | 64 | 18.524 | 17.919 | **17.994** | −0.53 |
| 32k | 128 | 20.369 | 19.183 | **19.262** | −1.11 |
| 64k | 256 | 24.086 | 21.624 | **21.808** | −2.28 |
| 128k | 512 | 31.570 | 26.440 | **26.917** | −4.65 |
| 256k | 1024 | 46.491 | 36.124 | **37.075** | −9.42 |

拟合（µs/group，残差 ≤0.04 ms）：

- 发布 `16.621 + 29.170 × nblk`（71.9 GB/s）
- u2 `16.677 + 18.992 × nblk`（110.5 GB/s）
- **u4 `16.692 + 19.905 × nblk`（105.4 GB/s，−31.8%）**

u4 只比 u2 慢 4.8%（页面边际 19.905 vs 18.992 µs），即“把两页的 softmax 分开算”只花掉 0.9 µs/页，
却换回与发布逐 bit 相同。固定部分三者相同（16.62–16.69 ms）。

### 6.5 原型状态与后续

- **`KV_UNROLL=4`（u4）：推荐形态**。已全量编译（52.8 MB，前端 14 min + 后端 60 min）；
  构建：`KV_UNROLL=4 SIM=0 ./build_variants.sh none builds/u4_g16 16`，产物
  `builds/u4_g16/qwen38_27b_group16_prof_none_u4.axmodel`（板上按 manifest 名放到 `cand4/kernels/`）。
  它的 IO 与 u2 完全一致、与发布只差 MXFP4 输入的 dtype/shape 元数据（字节数完全相同 3,236,250,254 in / 2,185,979,904 out）；
  已用它跑过 4k dump 逐 bit、64k/120k 贪心逐字、needle 64k/120k 命中、PPL `-ub 1` 完全一致（见 §6.7），以及 4k–256k 曲线（§6.4）。
- `KV_UNROLL=2`（u2）：更快的对照（再多 0.6–2.6 ms），但改了 fp 结合顺序，**不作发布候选**。
- `KV_UNROLL=3`（相邻两页 + 单次 gather）：实现后编译失败（`kv_page2` 的 2 元素动态 index
  reshape 报 `size 2 cannot explode into 512`）；且它改变页→核映射，跨核归约顺序也变，**不可能逐 bit**，
  因此不再作为发布方向。
- 移植到 verify4 rows / mtp.t1：**已完成**（commit `a0ebaf2`）。verify4 的 4k 真实输入 `out` 逐 bit 相同
  （md5 `8dc33ccc89907166ff285a860e448751`），页边际 32.39 → 19.27 µs/nblk/group；`mtp.t1` 的真实 4k
  `hnext/hraw` 与发布逐 bit 相同。完整实测见 §6.8。
- PPL：`-ub 1`（decode 路径）发布与全部 u4 候选都是 **10.9699**；`-ub 4`（verify 路径）发布本身
  run-to-run 散布 **10.8947–10.9781**（6 次），verify4-u4 候选 3 次 **10.9595–10.9826**，与发布重叠
  （均值差 +0.24%）。
  **verify 路径的非确定性是发布就有的**，不能用“逐次完全相同”做门禁。

### 6.6 120k 贪心分叉：u2 的合并 softmax 不是逐 bit；u4 改为“两页预取 + 逐页顺序更新”

**现象**：候选（u2）在真实 120k 上贪心输出第 ~8 个 token 起与发布不同
（发布 `...24 hours on the road, and he came here but`，u2 `...and came here only an`）；
64k 贪心 16 token 逐字相同；4k/64k/128k 的 axrun 回放逐 bit 相同（见下面的方法学更正）。

**原因（推测，由代码结构可确定）**：u2 每迭代把两页的 score 并进同一个 `(HQ, 1+2·BC+1)` 行，做**一次**
max / ratio / 累加，而单页循环是两次独立的 online-softmax 更新：

- 状态缩放：u2 是 `ratio = exp(mi − m_next)`（m_next 是两页的最大值）；单页循环是
  `exp(mi − m1)` 再乘 `exp(m1 − m2)`。两者数学等价，但浮点结果不同；
- `oi` 的状态张量是 **bf16**：u2 每两页只做一次 bf16 舍入，单页循环每页做一次。
  u2 的舍入次数更少（本身更准），但与发布**不是同一个数**。

64k（253 页）没在这 16 个 token 里翻过近似并列，120k（468 页）翻了一次。这是“更准但与发布不同”，不是逻辑 bug，
但不能满足“贪心与发布一致 / 逐 bit”的验收口径。

**u4：保留预取、恢复逐 bit**（`KV_UNROLL=4`，`attention_split_qa_u4`）：

- 仍然在**任何数学之前**发出两页的 `kv_page`（这是实测 −35% 的来源：页 2 的 DDR 读与页 1 的 score/value 计算重叠）；
- 之后按与单页循环**完全相同的算子、形状和顺序**做两次 online-softmax 更新（两页各自 `max/exp/sum`，
  各自 bf16 `oi` 回写，`mi` 也逐页更新）→ 数学上逐 bit 等于发布；
- 页集合（core c 取 c, c+4, ...）、页序、mask、`<8` 页尾段全部不变；KV 写、页表、host 都不动；
- 代价：两页的 K/V 在页 1 的数学期间必须常驻（K 2×256 KiB + V 2×512 KiB，与 u2 相同）；页 2 的计算串在页 1 之后，
  但页 2 的 DMA 不受影响。

**方法学更正（重要）**：decode group 的 KV cache（`kv3/7/11/15`）与 GDN 状态（`st/cq/ck/cv`）在 kernel IO 里是
**output only**——`iojson` 核对：77 个输入、53 个输出，`kv*` 不在输入表里。`axrun` 对每个输出都
`AX_SYS_MemAllocCached` + `memset(0)`，**不会**从 `out_*.bin` 读回初值；`AXRUN_ALIAS` 也只能把输出绑到同尺寸的**输入**。
所以所有 axrun 回放的 **KV 历史与 recurrent state 都是 0**。由此：

- 4k “真实 dump”与合成 64k/128k 的逐 bit 相同，验证的是**同一输入（x 真实、history=0）下两个 kernel 等价**，
  不是真实历史数值；真实历史只能靠端到端贪心/采样（64k 16 token 相同、120k 分叉就是真实历史的证据）；
- 这不影响计时：页扫描读的字节数与数据无关，零页与真实页的带宽相同；
- 若要把“真实 120k 历史”搬进 axrun，需要给 `axrun` 加“输出初值从 `seed_<name>.bin` 读入”的开关，
  并 dump 一次 group0 的 4×512 MiB KV（板上现在空出 10.3 GB，单个 group 可以落盘）。

### 6.7 发布栈自身的 run-to-run 非确定性（新发现，与本次改动无关）

同包、同输入、同参数重复跑，发现两处**发布侧**的非确定性：

1. **120k 首 token 近似并列**：needle prompt（119,822 tok，nblk=469）在 `-n 16` 下重复 3 次，
   发布输出 2 次 `The secret access code ... DAWN-472`、1 次 `<think> The user is asking ...`；
   u4 在同样配置下也出现两种输出。`-n 16/-n 20` 的表观差异是采样噪声，不是 n 的作用
   （热机后 `-n 16` 也会翻成 `<think>`）。
2. **verify 路径**：`llama-perplexity -c 512 --chunks 4 -ub 4`（走 `decode.verify`，当时**未改**）
   连跑 3 次：10.9176 / 10.9433 / 10.9756（PPL 差 0.5%）。同一命令 `-ub 1`（decode 路径）两次都是
   **10.9699**，完全一致。

结论与风险：

- 这两处都不是 u4 引入的：当时的 decode-only 候选里 verify kernel 与发布逐字节相同；120k 首 token
  的两种输出发布自己也会出现。§6.8 把 verify4 也换成 u4 后，`-ub 4` 的 3 次结果仍在发布自身散布内。
- 影响：任何“贪心逐字一致”的门禁在**近似并列**处不可靠，需要给出 logit 差或多次采样；
  长上下文/投机解码的复现性存在发布级风险，建议单独定位（重点怀疑跨核共享 OCM 的部分和在
  `nblk % 4 == 1` 时页尾不均衡：core0 多一页，`axd.pub/sub` 的到达顺序窗口更大）。
- 本轮 u4 的门禁先用短跑 16/12 个贪心 token；第二轮把 64k 扩到 64 token 后发现发布自身 3 次已有 1 次在
  token 19 分叉，因此最终门禁改为 4k kernel 逐 bit、PPL、needle 与重复运行分布（§9），不再要求长上下文逐字。

### 6.8 u4 移植到 verify4 / mtp.t1 与 MTP 端到端实测

**产物与 IO 防挂板检查**（全部在 host 先比对，再上板）：

- verify4-u4：`builds/verify_u4/qwen35_group16_verify4_m4_gggagggagggaggga_mx4_kvc_c16384_npu4.axmodel`，
  **58,773,888 B**，md5 `713253dc59eaf89cb9e22cdbfbdcf2fd`；板上按发布名
  `..._c262144_npu4_kvf8_ks.axmodel` 部署。其 135 个 IO 的 name / shape / dtype / bytes 与发布 manifest
  **逐项一致**（input 3,237,854,262 B，output 2,339,954,688 B），不是“看起来差不多”。
- mtp.t1-u4：**5,758,479 B**，md5 `61f944908b06fca24eda4b11f4dc06bb`；10 个输入（含 `p4/pw/ps/pf/pb`）
  与 3 个输出（`hnext/hraw/kv` 1 GiB）的 shape/dtype/bytes 与 manifest 一致。
- decode-u4：沿用 §6.4 的 `cand4/kernels` 产物；三条路径在板上合成 `cand_full/kernels`（manifest 名不变，
  只替换三个 `.axmodel`）。
- 构建成本：verify4-u4 在 4090 上约 **1 h 45 min**（前端 2 个 phase + 后端 op 串行化/调度/仿真），
  峰值 RSS ~100 GB；产物 58.8 MB（发布 57.1 MB）。mtp.t1-u4 约 16 min。发布包只换文件，无运行期额外内存。

**verify4 历史页曲线**（真实 verify 4k 输入；nblk 64/256/512/1024 为页数等价输入；每点 30 runs，
release/u4 交错各 3 对，板温 45–46 °C）：

| nblk/group | 64 | 256 | 512 | 1024 | 拟合 |
|---:|---:|---:|---:|---:|---|
| 发布 verify4 ms/group | 20.291 | 26.544 | 34.847 | 51.393 | **18.24 + 0.032389 × nblk** |
| verify4-u4 ms/group | **19.543** | **23.247** | **28.180** | **38.047** | **18.31 + 0.019274 × nblk** |

- 页边际 **32.39 → 19.27 µs/nblk/group（−40.5%）**；每 nblk 读 4 层 × 512 KiB = 2 MiB，
  有效带宽 **64.7 → 108.8 GB/s**。固定成本 18.24 → 18.31 ms（噪声内）。
- 每轮（4 group）省：nblk=64 **3.35 ms**、253（64k）**13.24 ms**、468（120k）**24.49 ms**、
  512 **26.79 ms**、1024 **53.58 ms**。
- 真实 4k 输入（nblk=15）`out` 与发布 **逐 bit 相同**（md5 `8dc33ccc89907166ff285a860e448751`），
  18.983 → 18.927 ms/group。

**mtp.t1 曲线**（bf16 KV，1 MiB/page；50 runs，release/u4 交错 3 对，39–43 °C）：

| nblk | 15 | 64 | 256 | 512 | 拟合 |
|---:|---:|---:|---:|---:|---|
| 发布 ms/call | 1.8485 | 2.2488 | 3.8205 | 5.9363 | **1.723 + 0.00817 × nblk** |
| u4 ms/call | **1.8361** | **2.1490** | **3.3956** | **5.0635** | **~1.72 + 0.00642 × nblk** |

- 页边际 **8.17 → 6.42 µs/nblk（−21%）**，128 → ~163 GB/s。每轮 3 次 draft 省 64k **1.3 ms**、
  120k **2.5 ms**。真实 4k `hnext/hraw` 与发布逐 bit 相同
  （`18b46c557b5f79e85b52a3b106197d71` / `922ebe06430668fcb7a50aa36500c107`）。

**MTP 端到端同温配对**（同一发布包、同一真实 prompt、`n_predict=1024`（64k 受上下文限制为 974）、
release/full 均从 40.6 °C 起跑；full = decode-u4 + verify4-u4 + mtp.t1-u4）：

| ctx | 模式 | 实际生成 | tok/s | accepted / draft | ms/round | 轮时间变化 |
|---|---:|---:|---:|---:|---:|---:|
| 64k | 发布 | 974 | 12.282 | 433 / 1617 | **147.1** | — |
| 64k | full u4 | 971 | **14.098** | 457 / 1548 | **133.5** | **−9.2%** |
| 120k | 发布 | 1024 | 9.582 | 463 / 1675 | **191.4** | — |
| 120k | full u4 | 1024 | **11.130** | 465 / 1672 | **165.0** | **−13.8%** |

- 轮时间按 `predicted_ms / (draft_n / 3)` 计，**与接受率无关**；tok/s 随接受率波动。
  每 token 端到端：64k **81.4 → 70.9 ms（−12.9%）**、120k **104.4 → 89.8 ms（−14.0%）**。
- 与 kernel 预测对照：64k 轮预测 −(13.24+1.3) = **−14.5 ms**，实测 **−13.6 ms**；120k 预测
  −(24.49+2.46) = **−27.0 ms**，实测 **−26.4 ms**。两者都在测量误差内，说明没有漏掉 host/lm_head 项。
- 4k 预测：verify nblk=15 省 0.78 ms/round + t1 0.08 ms ≈ **0.9 ms/round**（约 +0.9%），
  4k MTP 的瓶颈仍是权重流。
- 方法学备注：不设上限的 120k 发布 run 生成 11,288 token，平均 **17.9 tok/s**（accept 7955/9993，
  越到后面重复文本接受率越高）；u4 同配置早期文本分叉、接受率跌到 ~9.9 tok/s，所以不能用“整段无限生成”
  的 tok/s 比 kernel。上面固定 `n_predict=1024` 的配对 + 轮时间才是可比的；发布自身 64k/120k run 的文本
  公共前缀也只有 465/247 字符（§6.7、§9）。

**正确性与风险**：

- `-ub 1`（decode 路径）PPL 发布 / full u4 都是 **10.9699**；`-ub 4`（verify 路径）发布 6 次
  **10.8947–10.9781**（今天 10.8947 / 10.9691 / 10.9781，此前 10.9176 / 10.9433 / 10.9756），
  full u4 3 次 **10.9826 / 10.9733 / 10.9595**，与发布区间重叠、均值差 +0.24%。
  verify4-u4 的 4k `out` 已逐 bit，**没有证据表明 u4 引入新的数值差**；`-ub 4` 的 run-to-run 散布
  是发布验证路径的问题。
- 短跑贪心 64k/120k（`-n 16`, `p64k/p120k.txt`）full u4 与发布逐字相同：64k 为
  `o say that we have been very happy.” ...`，120k 为 `24 hours on the road, and he came here but ...`。
  扩到 64 token 后发布自身在近似并列处出现 run-to-run 分叉，因此这不构成逐字门禁（§9）。
- needle 64k 命中 `The secret access code for the museum archive is DAWN-472`；120k 第一次跑走
  `<think>` 分支（发布同样会翻），同一候选重跑命中 `DAWN-472`。这两条都走 decode-u4，与 §6.3 的
  needle 结果一致。
- MTP 生成本身仍不可逐次复现：64k 发布/候选的文本公共前缀只有 465 字符，120k 发布两次的公共前缀只有 247 字符，
  发布/候选只有 43 字符；首 token 在近似并列处
  会翻（§6.7）。因此这里用“同温、同输入、同生成长度的轮时间”验收，不用逐字文本验收；full u4 的
  文本与发布不同不构成数值错误。
- 仍建议后续把 `ssnap` 写（604 MB/round）和 verify 的跨核归约顺序问题单独处理；它们现在是 MTP 轮时间
  里除 verify 权重/页扫描之外最大的低效项。

---

## 7. 待办（按优先级）

1. **发布候选**：把 decode-u4 + verify4-u4 + mtp.t1-u4 作为同一 `cand_full/kernels` 交付（manifest 名不变）；
   本轮已过 4k decode/verify/t1 逐 bit、PPL `-ub 1/4`、64k/120k 贪心与 needle、MTP 64k/120k 同温计时。
   发布前把 §6.7 的非确定性写进验收说明即可。
2. **发布栈非确定性定位**（§6.7）：120k 首 token 在近似并列处 2/1 翻转、`-ub 4` PPL 3 次差 0.5%。
   重点检查跨核 `axd.pub/sub` 的部分和交换、`nblk % 4 == 1` 时 core0 多一页的负载不均衡、
   以及 KV 新行写与页扫描的先后（“zero read back”）是否真是全核可见的顺序。
3. **真实 120k 历史的 axrun 回放**：给 `axrun` 加 `seed_<out>.bin`（输出初值从文件读入），
   用 call k-1 的 `out_st/cq/ck/cv/kv` 作 call k 的初值，做一次确定性的逐 bit 对比
   （板上已腾出 10.3 GB，可 dump 一个 group；全模型 KV 仍不建议落盘）。
4. `KV_UNROLL=3`（相邻页单次 gather）：已实现但编译失败；且改页→核映射 → 跨核归约顺序变，不能逐 bit，
   仅作为性能上限参考，不投发布。
5. verify4 `ssnap` 减半（604 MB/round）与 GDN 分支（0.80 ms/group 差额）的进一步定位。
6. 页大小/跨核归约的进一步优化（#2/#7/#8）：只在完成发布候选后做。

---

## 8. Commit 记录

- `1014ccc` qwen38_27b: decode profiling knobs and two-page KV unroll prototype
  （默认关闭的 SKIP / KV_UNROLL=2，`build_variants.sh`）。
- `64708ea` qwen38_27b: measured five-way decode split; SIM=0 build-only path for prototypes
  （五段拆解、字节/带宽表、o_proj 结论、prof 等价性、SIM=0）。
- `e983a8d` qwen38_27b: two-page KV unroll measured (71.9 -> 110.5 GB/s, -35% scan)
  （u2 曲线 + 端到端预测）。
- `cb873e9` qwen38_27b: bit-exact two-page KV prefetch (KV_UNROLL=4) and replay-state caveat
  （u4 源、build_variants 的 SIM=0 产物路径修复、axrun 回放 state=0 的方法学更正）。
- `35fbc9c` qwen38_27b: u4 measured (+9.4% 64k, +14.0% 120k, bit-exact) and release nondeterminism
  （decode-u4 全量编译、曲线、端到端、贪心/needle/PPL 与非确定性记录）。
- `a0ebaf2` qwen38_27b: port bit-exact two-page KV prefetch to verify4 and mtp.t1
  （`attention_split_qa_rows_u4`、`attention_split_qa_pre_u4`、`SRC_KS` 构建路径；本轮 verify4 曲线、
  MTP 端到端与 §6.8 全部数据）。
- `a63ec85` qwen38_27b: measure verify4/MTP u4 (64k -9.2%, 120k -13.8% round) and gates
  （§6.8 实测表、PPL/贪心/needle 门禁与报告）。
- `e340aa7` qwen38_27b: note bounded MTP comparison vs unbounded acceptance drift
  （固定 `n_predict=1024` 与无限生成的接受率漂移说明）。
- `963bd3c` / `1184d8c` qwen38_27b: record measurement commits and verify4-u4 build cost
  （报告修订：commit 表、verify4-u4 1 h 45 min / 100 GB RSS 构建成本）。
- `fed8283` qwen38_27b: validate u4 and port to verify4/mtp.t1
  （第二轮：三条路径 4k 逐 bit、plain 64k/120k、MTP 固定长度、4k MTP ABBA、发布栈分叉证据与候选包；
  新增 `run_bench4k_mtp_ab.sh`）。
- `b483a7e` qwen38_27b: evaluate verify4 ssnap reduction
  （`ssnap` 604 MB/round 的去重/半量/重放方案与逐项收益，作为独立 commit）。

---

## 第二轮：u4 验证与 MTP 移植

本轮做三件事：把 u4（两页先预取、逐页按原算子/原顺序做 online-softmax）在 decode / verify4 / mtp.t1
三条路径上收尾；做真实 4k/64k/120k 端到端与 MTP 验证；把候选打成 `perf27d/cand2/kernels`。
结论先说：

- 三条路径的 **4k 真实输入 kernel 级逐 bit 相同**（decode `out`、verify4 `out`、mtp.t1 `hnext/hraw`）。
- 64k/120k 端到端**不能**用“逐字一致”作门禁：同包发布自身、同内核候选自身都会在近似并列处翻 token。
  64k 发布三次有 1 次在 token 19 分叉；120k 发布 A/B 在 token 51 分叉，候选 B/C 自己在 token 8 分叉。
  token 8 的 `came/he` 在发布 B 中只差 **0.0097 nat**。这是发布栈上游/跨核归约的 run-to-run 噪声，
  不是 u4 的页顺序；u4 在固定输入下逐 bit。
- 速度目标达到：plain 64k 两轮 ABBA 平均 **−9.12 ms/token（−8.73%）**、120k **−16.11 ms/token（+14.0%）**；
  MTP 固定 1024 token 轮时间 64k **−9.2%**、120k **−13.8%**；4k MTP ABBA 轮时间 **112.34 → 112.30 ms**，
  在噪声内，不回退。
- 按任务要求，**没有移植 u2**。u2 的两页合并 softmax 改了浮点结合顺序，不能作为逐 bit 发布候选。

### 9.1 候选包与防挂板核对

板上候选包：`/data/qiushui/perf27d/cand2/kernels/`。只放三个实际改动的 axmodel，其余 15 个 manifest 文件
用 symlink 指到只读发布包 `/data/qiushui/rel1109/27b/kernels/`；`manifest.json` 内容与发布完全相同，
只更新 `kernels.md5` 中对应三行。manifest 的 15 个文件名全部存在，没有缺文件。

| 路径 | 文件 | 字节 | md5 |
|---|---|---:|---|
| decode.group | `qwen38_27b_group16_gggagggagggaggga_mx4_kvc_c262144_npu4_kvf8_ks.axmodel` | 52,809,670 | `b6dac097fea3f8e55c2c204ebeeddf5a` |
| decode.verify | `qwen35_group16_verify4_m4_gggagggagggaggga_mx4_kvc_c262144_npu4_kvf8_ks.axmodel` | 58,773,888 | `713253dc59eaf89cb9e22cdbfbdcf2fd` |
| mtp.t1 | `qwen35_mtp_t1_mx4_kvc_c262144_npu4.axmodel` | 5,758,479 | `61f944908b06fca24eda4b11f4dc06bb` |

- `manifest.json` md5 `20ffc28d6d02cb873642044c37b6c43c`，与发布相同；`kernels.md5` 已同步。
- 与发布 `kernels.md5` 对比，只有上面三个文件的校验和变化；其余 12 个 manifest 文件逐字节相同。
- 三个 axmodel 的输入/输出 name、shape、dtype、bytes 均在 host 与发布逐项比对；decode 仍是
  **3,236,250,254 B in / 2,185,979,904 B out**，verify 仍为 **3,237,854,262 B in / 2,339,954,688 B out**。
  运行期没有新增 KV/state 分配，CMM 需求与发布相同；上板前已核对，未发生 CMA 打满。
- 编译全部在 4090；板上只跑推理。NPU 命令都经 `/data/qiushui/lockrun.sh perf27d`，清理只按 PID 发 TERM。

### 9.2 u4 三条路径的 kernel 级数值

方法照旧：同发布 bank/pack、同真实 4k dump/输入，`axrun` 20–50 runs，对比输出文件；不是 estimated_cycles。

| 路径 | 真实输入 | 发布 md5 | u4 md5 | 结果 |
|---|---|---|---|---|
| decode.group | 4k decode dump | `fcfaece6befecf4a0875e36f69334086` | 同左 | **逐 bit** |
| decode.verify | 真实 MTP 第 1 次 verify，nblk=15，ntok=4 | `8dc33ccc89907166ff285a860e448751` | 同左 | **逐 bit** |
| mtp.t1 | 真实 4k MTP 输入 | `18b46c557b5f79e85b52a3b106197d71` / `922ebe06430668fcb7a50aa36500c107` | 同左 | **逐 bit**（`hnext/hraw`） |

页边际（同温交错，真实权重/输入；详见 §6.4/§6.8）：

- decode：**29.17 → 19.91 µs/nblk/group**（−31.8%，71.9 → 105.4 GB/s）。
- verify4：**32.39 → 19.27 µs/nblk/group**（−40.5%，64.7 → 108.8 GB/s）。
- mtp.t1：**8.17 → 6.42 µs/nblk**（−21%，约 128 → 163 GB/s）。

**重要限制**：`axrun` 的输出-only KV/state 会清零，不能回放真实 120k 历史；上面的逐 bit 只证明
“同一输入、同一历史（0）下 u4 与发布同算子同顺序”。真实历史只能由端到端运行验证，见 §9.3–9.4。

### 9.3 plain 与下游门禁

同包、同真实 prompt、`-n 64`；64k 做了正向/反向两轮（ABBA，取均值），120k 是同温配对。

| 场景 | 发布 | u4 候选 | 变化 | 板温 |
|---|---:|---:|---:|---:|
| plain 64k 正向（release→u4，63 runs） | 103.74 ms / 9.64 tok/s | **94.76 ms / 10.55 tok/s** | **−8.98 ms / +9.4%** | rel 39.8→51.8 / u4 51.8→52.6 °C |
| plain 64k 反向（u4→release，63 runs） | 105.23 ms / 9.50 tok/s | **95.96 ms / 10.42 tok/s** | **−9.27 ms / +9.7%** | u4 40.6→52.6 / rel 52.6→52.6 °C |
| plain 120k（119,784 tok，63 runs） | 131.69 ms / 7.59 tok/s | **115.58 ms / 8.65 tok/s** | **−16.11 ms / +14.0%** | 52.6→51.8 / 51.8→52.6 °C |

64k 两轮 ABBA 平均：发布 **104.48 ms / 9.57 tok/s**，u4 **95.36 ms / 10.49 tok/s**，
**−9.12 ms/token（−8.73%，tok/s +9.6%）**。正/反向配对把起温偏差抵消，结论比单向配对更稳。

- PPL：`-ub 1` 发布/候选都是 **10.9699**；`-ub 4` 发布 6 次 10.8947–10.9781，候选 3 次
  10.9595–10.9826，区间重叠、均值差 +0.24%。**可靠**。
- needle 64k：命中 `The secret access code for the museum archive is DAWN-472`；120k 第一次走 `<think>`，
  同候选重试命中 `DAWN-472`。发布在 120k 同样会翻，**可靠但非确定性**。
- 4k/64k/120k 的 `-n 16/20` 短跑贪心曾经逐字相同；扩到 64 token 后显示这只是“没有踩到近似并列”，
  不能作为最终门禁（§9.4）。

### 9.4 64k/120k 的真实历史分叉：先查原因

用 `llama-server` + `n_probs=5` + `return_tokens` 回放同一真实 prompt，贪心 64 token。结果如下
（`rel` = 发布 kernel，`cand` = `cand2` 三 kernel；同一 tag 是独立进程/独立 run）。

| 运行 | 公共前缀 token（相对发布 A） | 说明 |
|---|---:|---|
| 64k 发布 A vs B | **64/64** | 两次完全相同 |
| 64k 发布 A vs C | **19** | 发布自身在 token 19 翻：`their` vs `leave` |
| 64k 候选 A vs B | **11** | 候选自身也翻：`In` vs `On` |
| 64k 发布 A vs 候选 B | 19 | 与发布 C 同一分支 |
| 120k 发布 A vs B | **51** | 发布自身在 token 51 翻 |
| 120k 候选 B vs C | **8** | 同候选同内核自身翻 |
| 120k 发布 A vs 候选 C | 47 | 候选 C 与发布共享更长前缀 |

logprob 证据（**可靠**，直接来自 `completion_probabilities`）：

- 64k：发布三次首 token 都是 `\n\n`，但 logprob 已在 **−1.2794 / −1.3066 / −1.3344** 之间摆，
  极差 **0.055 nat**；token 19 的 `their/leave` 仅差约 **0.047 nat**。
- 120k：token 8 发布 A `came` **−1.66897**；发布 B `came` **−1.75961**，同位置 `he` **−1.76924**，
  仅差 **0.0097 nat**；候选 B 选 `he`（−1.73887），候选 C 选 `came`（−1.78094）。
  候选 B/C 自己在这一位翻，直接排除了“u4 固定把 `came` 改成 `he`”的解释。
- token 47/51 的分叉同样是近似并列：发布 A/B 的 `He` vs `I` 差 0.017/0.014；候选 C 的 `I` vs `He`
  差 0.014。没有出现“u4 稳定偏移一个大 logit”的现象。

**结论**：分叉来自发布栈的 run-to-run 数值噪声；当前证据能把它限定在 prefill/跨核归约/KV 可见性
这一层（**推测**，尚未定位到单条指令），不是 u4 的页顺序（**可靠**：u4 固定输入逐 bit，且候选自身也翻）。
因此本轮停止“逐字一致”的要求并如实报告；没有用 u2 去换更快但改变数学顺序的结果。

补充：`GGML_AXERA_DUMP_OUTPUTS=1` 在 prefill 输出上会触发 `pVirAddr` assert，当前 harness 不能直接
dump 真实 120k prefill 的 hidden；这也是本轮只能用端到端重复运行与 logprob 证据的原因。该失败没有
影响 decode/verify/mtp kernel 的 axrun 对比。

### 9.5 verify4 / mtp.t1 移植与 MTP 端到端

移植方式与 decode u4 相同：两页 gather 先发出，随后逐页调用**原** attention/softmax/value 更新；
页集合、页序、mask、`<8` 页尾和输出布局都不变。verify4 的四行共享同一页读取不变；mtp.t1 的 bf16 页
也是两页预取、逐页更新。产物与 IO 见 §9.1，真实 4k 数值见 §9.2。

同温固定生成长度 `n_predict=1024`（64k 受上下文限制 974）的 MTP 端到端：

| ctx | 模式 | 实际生成 | tok/s | accepted / draft | ms/round | 轮时间变化 |
|---|---:|---:|---:|---:|---:|---:|
| 64k | 发布 | 974 | 12.282 | 433 / 1617 | **147.1** | — |
| 64k | full u4 | 971 | **14.098** | 457 / 1548 | **133.5** | **−9.2%** |
| 120k | 发布 | 1024 | 9.582 | 463 / 1675 | **191.4** | — |
| 120k | full u4 | 1024 | **11.130** | 465 / 1672 | **165.0** | **−13.8%** |

- 轮时间仍按 `predicted_ms / (draft_n / 3)`；它与接受率无关，适合比较 kernel 改动。
- 64k 预测 −(13.24 + 1.3) = −14.5 ms，实测 −13.6 ms；120k 预测 −(24.49 + 2.46) = −27.0 ms，
  实测 −26.4 ms。差值在板温/接受率波动内，说明 lm_head/host 没有被漏算。
- MTP 生成本身不可逐字验收：64k 发布自身两次（unbounded）公共前缀 534 字符；固定 1024 的
  release-vs-full 公共前缀 465 字符；120k 发布 A/B 公共前缀 247 字符，release-vs-full 只有 43 字符。
  这是与 §9.4 同源的噪声，不是 u4 特有的错误。

### 9.6 4k MTP（bench.sh 场景）不回退

用发布 `bench_mtp4k.json`、`-c 8192 -b 4096 -ub 4096`、`LLAMA_SPEC_ADAPTIVE=0`、
`--spec-type draft-mtp --spec-draft-n-max 3`，按 release/candidate/candidate/release（ABBA）各跑一次；
每次先 8 token 热机，再同一请求生成 64 token。轮时间 = `predicted_ms / (draft_n / 3)`。

| run | kernel | predicted_ms | ms/round | tok/s | draft / accepted | 板温 |
|---|---|---:|---:|---:|---:|---:|
| release A | 发布 | 3489.205 | 112.555 | 18.056 | 93 / 30 | 40.6→57.8 °C |
| candidate A | u4 | 3479.872 | 112.254 | 18.104 | 93 / 30 | 45.1→57.8 °C |
| candidate B | u4 | 3370.573 | 112.352 | 18.691 | 90 / 31 | 45.8→57.8 °C |
| release B | 发布 | 3475.870 | 112.125 | 18.125 | 93 / 30 | 45.1→57.8 °C |

均值：发布 **18.090 tok/s / 112.340 ms/round**；u4 **18.398 tok/s / 112.303 ms/round**。

- 轮时间差 **−0.037 ms（−0.03%）**，在噪声内；候选后两次起温更高仍没有回退。4k 的瓶颈是权重流，
  u4 在 nblk=15 的页扫描只占很小一部分，符合预测（约 0.3–0.9 ms/round，低于本组噪声）。
- 4k 请求本身带采样（`temp 0.7/top-k 20`），输出文本本来就不能逐字比；这里验收的是轮时间、tok/s、
  接受率不回退。接受率 release 60/186=32.3%，u4 61/183=33.3%。

### 9.7 本轮结论与边界

- **可交付**：`cand2/kernels` 的 decode-u4 + verify4-u4 + mtp.t1-u4；manifest 名不变，发布目录未改。
- **可靠**：kernel 级 4k 逐 bit；plain 64k/120k 同包 A/B 提速；MTP 64k/120k 固定长度轮时间；
  4k MTP ABBA 不回退；PPL/needle 通过。
- **不可靠/不可作为门禁**：64k/120k 逐字一致。发布自身和候选自身都会在近似并列处分叉，且已给出
  logprob 与重复运行证据。若要恢复逐字门禁，必须先修发布栈的非确定性（跨核归约/可见性），
  这不是 u4 能解决的。
- **未做**：u2 不移植；不合并 `axera-dev/main`；不改发布目录；不上传 HF。

### 9.8 verify4 `ssnap` 减半/按需评估（只给方案，不含本次候选）

先核对字节：每个 verify4 group 有 12 个 GDN 层；`ssnap` 是 `[T=4, 12, 48, 128, 128]` f32，
即 **150,994,944 B/group = 151 MB/group**，四个 group 一轮 **603,979,776 B = 604 MB/round**。
另有 `cqsnap/cksnap` 各 0.59 MB/group、`cvsnap` 1.77 MB/group，三个 conv snapshot 合计
约 **11.8 MB/round**。按与 MLP 同板的 **194 GB/s** 写带宽估算，604 MB 约 **3.11 ms/round**，
即约 **0.78 ms/group**；这正是 §4.1/§6.8 中 verify 相对 decode 固定增量（约 1.57 ms/group）的一半。
这是**字节数估算**，
不是单独计时。它们在 kernel 里是异步 DDR store，部分可与后续 row/层重叠，实际可省可能低于线性值。

**方案 A（推荐先做，逐 bit、低风险）：不写 `ssnap` 的第 3 行，最终状态直接用 pool。**

- 事实：kernel 除了四行 `ssnap`，还把最后一行（`t=T-1`）写入 `st/cq/ck/cv` 输出，host 把这些输出
  绑到 pool；而 `verify()` 结束后又调用 `state_at(set, T-1)` 把当前状态绑到 `ssnap` 第 3 行。
  第 3 行 `ssnap` 与 pool 中的最终 state **是同一份数据的两次写**。
- 改法：kernel 只写 `ssnap[0:T-1]`（rollback 需要 row 0/1/2），`snapshot_guard` 同步缩小；
  host 在“全接受、下一次 `c0 == ver_c0 + T`”的路径把 `where[]` 直接绑到 pool（新增一个不改内存的
  `state_to_pools`，不能用会先拷贝的 `state_home`），`ver_set` 仍保留，rollback 时照旧
  `state_at(set, row=c0-ver_c0-1)` 从 row 0/1/2 取。`cq/ck/cv` 的 row3 同理可省，但收益只有约
  0.015 ms/round。
- 收益：每轮少写 1/4 `ssnap` = **151 MB/round ≈ 0.78 ms/round（估算）**；相对 4k MTP 112.3 ms
  约 **0.7%**、64k 133.5 ms 约 **0.6%**、120k 165.0 ms 约 **0.5%**。
- 风险/工作量：S；风险主要在校验 host 的 `state_at/state_home/save_state` 三条路径和页边界，
  不改变任何数学。需要用 4k 逐 bit、PPL `-ub 4`、MTP 64k/120k 重复运行验证。**可靠方案**。

**方案 B（真正的“减半”）：只写两行，rollback 缺失行时重放。**

- 不能天真地只保留 row3：host 在 draft 被拒时会读任意 row `0..2`（`c0-ver_c0-1`）；只保留 row3
  会让下一次 decode 从错误 state 开始。也不能只保留 row0+row3：接受 1/2 个 draft 时就缺 row1/2。
- 可行的半量方案必须配套“pre-verify state anchor + 缺失行重放”：例如只写 row0/row2（只缺
  row1），若 accepted=1，就从 row0 用 row1 的 GDN recurrent 输入重放一次 state update。若把每行的
  q/k/v/g/beta 另存为小型 replay pack，可以避免重跑整组 18–19 ms 的权重路径；但重放仍要读 row0 state、
  写 row1 state（约 37.75 MB/group），只可能省掉“本来就不需要写的 row1 快照”，并不是无成本。
  当前 MTP 的 draft 接受率只有约 26.8%（433/1617 或 463/1675），accepted=1 可能很常见，因此
  **不能按最乐观情况估 1.56 ms**；必须先统计 accepted count 0/1/2/3 的分布。
- 先决条件：需要按 round 统计 accepted count 的分布（0/1/2/3 各多少），抓 host 的 `draft_n_accepted`
  不够（只有总数）。工作量 M–L，风险中–高；建议在方案 A 合入并拿到分布后再决定。**推测收益，
  不进入本次候选**。

**方案 C（不推荐）：`ssnap` 改 bf16/fp16。** 字节可减半，但 state 本身是 f32，下一次 GDN 更新会从
量化后的 state 开始，破坏与发布逐 bit/PPL 的等价性；除非重新做全量数值验收，否则风险不匹配约
1.5 ms/round 的收益。

**理论上限**：若能在 acceptance 已知后只写“实际需要的那一行”，可省 75% `ssnap`（约 2.3 ms/round），
但当前 kernel 在执行时还不知道 acceptance，且四行状态只存在于 kernel 内部的临时 buffer；要么把四行
都留在片上（容量不够），要么引入 replay/额外 kernel。这个上限仅作方向，不作为近期方案。

结论：先做**方案 A（row3 与 pool 去重）**，它是唯一明确逐 bit、可直接验收的收益；`ssnap` 真正的
半量需要 host 回滚协议和重放，不能只改 output 大小。本节的 0.78/1.56/2.3 ms 均为字节推算，未计入
异步 store 与计算重叠，需单独实测后再改发布候选。
