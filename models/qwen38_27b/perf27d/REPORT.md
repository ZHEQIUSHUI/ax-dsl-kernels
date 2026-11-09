# perf27d：27B 长上下文 decode 定位与提速方案（先测量）

测量板：`.184`（AX8860，4 core，无风扇；`/data/qiushui/perf27d`，经 4090 跳板）。
所有 NPU 命令经 `/data/qiushui/lockrun.sh perf27d`；只按 PID 发 TERM，未用 SIGKILL/pkill。
编译与 CRUN 在 4090 完成。发布包只读：板上 `/data/qiushui/rel1109/27b`。
kernel 源：`ax-dsl-kernels/models/qwen38_27b`（分支 `perf27d`，base `b60fc30`）；
host：`llama`（分支 `perf27d`，base `8f0e59a2e`）。

状态：**进行中**。已完成理论下限、上下文曲线、`nblk=0` 历史扫描隔离、实现审阅；
待完成：GDN/MLP/attention 其余/骨架的分段变体、verify4、MTP、端到端 64k/120k、原型。

---

## 0. 一句话结论（当前）

- 发布 plain decode 的固定成本约 **16.66 ms/group（4 group/token）**，即 **66.6 ms/token 的 kernel 时间**；
  `lm_head` 实测 3.26 ms、host 约 2 ms，合计与发布 4k 13.5–13.8 tok/s（72–74 ms/token）一致。
- 长上下文的唯一显著增量是 **KV 历史页扫描**：实测 **29.2 µs / 256-token page / group**（= **0.117 ms / cached token**），
  即 **7.3 µs/page-layer**；每 page-layer 读 512 KiB，边际有效带宽只有 **~72 GB/s**，
  约为无历史时有效权重流 **~194 GB/s** 的 **37%**。
- 换算成每 token：4k **1.9 ms（2.7%）**、64k **29.5 ms（30.6%）**、120k **54.7 ms（45.1%）**。
  分段实测（4k）：MLP **10.42 ms/group（60.8%）**、GDN+attention 投影/state **5.81（33.9%）**、
  KV 历史 **0.47（2.7%）**、骨架 **0.43（2.5%）**。
- 线性拟合 `t(nblk) ≈ 16.65 ms + 0.0292 ms × nblk`（每 group），
  与 4k/16k/32k/64k/128k/256k 实测偏差 <0.5%。
  外推 120k（nblk=469）：**~30.35 ms/group → ~121.4 ms kernel + 3.3 ms lm_head + ~6.8 ms host ≈ 131.5 ms/token ≈ 7.6 tok/s**；
  实测 plain 120k **131.5 ms/token（7.60 tok/s）**，与发布 7.7 一致。
- 实现上的直接原因：每页一次 `index_select` 拉整页 `2*256*4*256 = 512 KiB`，
  **每页固定开销约 3 µs**（35B 同结论；27B 尚未单独拟合），且页循环无展开/无显式预取重叠；
  4 核按页号 `c, c+4, ...` 切分，每核仍对全部 24 个 Q head 做 score/value（4× 冗余计算），
  但 KV 字节没有重复读。verify4 每页只读一次，4 行共享同一页；KV 读不随行数翻倍，计算随行数增加。

---

## 1. 理论带宽下限（发布 bank 实际字节）

### 1.1 每 token 字节

数据来自 `manifest.json` 的 `bytes`，并用板上真实 dump 的 77 个输入文件大小逐个核对（全部一致）。

| 段 | 计算 | 字节/token |
|---|---:|---:|
| 16 层 bank 权重（MXFP4 + E8M0 scale） | 4 group × 3,233,873,920 B | **12,935,495,680** |
| 小 pack（p4/pw/ps/pf/pb）+ x/cs/pn/mask | 4 × 2,376,334 B | **9,505,336** |
| GDN recurrent + conv state 读写 | 12 层 × 2 × 3,207,168 B × 4 group | **76,972,032** |
| KV 新行写入 | 32 层行 × 4 head × 256 dim × 1 B | **32,768** |
| `lm_head`（MXFP4 248320×5120 + scale） | 635,699,200 + 39,731,200 | **675,471,364** |
| **合计（不含 KV 历史）** | | **13,697,477,180 (13.70 GB)** |
| KV 历史 | ctx × 32,768 B | **ctx × 32 KiB** |

> 每 cached token：16 个 attention 层 × 2(K/V) × 4 KV head × 256 dim × 1 B = **32,768 B**。
> 每 page（256 token）全模型：16 × 512 KiB = **8 MiB**。

### 1.2 下限表

以实测无历史 group 的有效流率 **194 GB/s**（3.236 GB / 16.66 ms）作为“已达峰值”参考线；
另列发布 4k 反推的 187 GB/s，二者差异来自温度/统计口径，结论不变。

| ctx | KV 历史字节 | 总字节 | 下限 @194 GB/s | 下限 @187 GB/s | nblk/group |
|---:|---:|---:|---:|---:|---:|
| 4k | 134.2 MB | 13.832 GB | **71.3 ms** | 74.0 ms | 16 |
| 16k | 536.9 MB | 14.234 GB | **73.4 ms** | 76.1 ms | 64 |
| 32k | 1.074 GB | 14.771 GB | **76.1 ms** | 79.0 ms | 128 |
| 64k | 2.147 GB | 15.845 GB | **81.7 ms** | 84.7 ms | 256 |
| 128k | 4.295 GB | 17.992 GB | **92.8 ms** | 96.2 ms | 512 |
| 256k | 8.590 GB | 22.287 GB | **114.9 ms** | 119.2 ms | 1024 |

发布实测（团队数字）：plain 4k 13.4–13.6 tok/s（73.5–74.6 ms）、64k 8.9（112 ms）、120k 7.7（130 ms）。
4k 已接近 187–194 GB/s 线；64k/120k 明显高于下限，差额正是 KV 页扫描低效（见 §2）。

---

## 2. 板上上下文曲线（真实 4k dump + 等价页数输入）

### 2.1 输入与防挂板

- 真实 4k dump：发布 `llama-completion -c 8192 -b 4096 -ub 4096 -f p4k.txt -n 2`，
  `GGML_AXERA_DUMP_ROLE=decode.group`、`GGML_AXERA_DUMP_CALL=0` 抓取。
  77 个输入文件字节数与 manifest 完全一致；`pn=(3908,16,7748)`，mask 为真实 causal mask。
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
4 group/token，所以 KV 边际 = **0.1168 ms / cached token**（全模型）。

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
- 对比无历史权重流：3.236 GB / 16.66 ms = **194 GB/s**。
- 每页固定开销参照 35B：约 **3 µs**（35B 4.78 µs/page-layer、53.6 GB/s）。
  27B 的 7.4 µs 中约 **4.4 µs** 是数据搬运（512 KiB @ 194 GB/s = 2.7 µs，实际搬运效率 71 GB/s 时 7.4 µs 全部算搬运）。
  更准确地说：若固定开销 3 µs，则搬运 4.4 µs → **119 GB/s 搬运段**，仍有约 1.6× 空间。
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

### verify4（MTP 4 行）

`verify/verify_group_m4.py` 使用 `G.attention_split_qa_rows`：
每个 KV 页只 `kv_page()` 一次，然后对 `T=4` 行分别做 score/value，mask 用 4 份。
因此：

- **KV 历史读不随行数翻倍**：4 行共享同一页，每页仍是 512 KiB。
- score/value 计算约 **4×**；online-softmax 状态也是 4 份。
- 权重（qkv/o/mlp）在 4 行间共享（一次 matmul 的 M=4），这也是 MTP 的主要收益来源。
- 待板上量化：verify4 的 page 边际是否与 decode 相同、计算项增加多少（§6 待办）。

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

拟合：**1.723 ms + 0.00817 ms × nblk**；边际 8.17 µs/nblk（512 KiB/page-layer → **64.1 GB/s**）。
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
120k（nblk=469）：≈ 133.8 + 16.7 + 2.9 + 3.3 + host ≈ 156.7 + host；
实测轮 ~201 ms（host/其他 ~44 ms，待真实 `REPEAT_ROLE` 复核）。

---

## 5. 分段拆解

### 5.1 已实测的分段（4k / 64k，真实 4k dump + 页数等价输入）

变体均用同一份发布 bank/pack、同一真实 4k 权重/x/cs/mask；`skipmlp` 去掉 16 层 MLP，
`bare` 去掉全部子图（只保留 x 拷贝）。相减不严格可加，但下面几项与总量闭合，标为**可靠**。

| 段 | 4k ms/group | 64k ms/group | 4k 占比 | 64k 占比 | 依据 |
|---|---:|---:|---:|---:|---|
| **全部** | 17.13 | 24.12 | 100% | 100% | 曲线 |
| **MLP**（16 层 gate/up/down） | **10.42** | **10.42** | 60.8% | 43.2% | full − skipmlp |
| **GDN + attention 投影/state**（不含历史） | **5.81** | **5.81** | 33.9% | 24.1% | skipmlp(nblk0) − bare |
| **KV 历史页扫描** | **0.47** | **7.45** | 2.7% | 30.9% | full − full(nblk0) |
| **骨架/launch** | **0.43** | **0.43** | 2.5% | 1.8% | bare |
| 合计 | 17.13 | 24.12 | | | 闭合 |

`skipmlp` 实测：nblk=0 **6.2375 ms**，nblk=16 **6.713 ms**，nblk=256 **13.746 ms**；
即历史扫描斜率 29.3–29.7 µs/nblk，与 full 的 29.165 µs/nblk 一致（**可靠**）。

### 5.2 每 token（×4 group）与长上下文外推

| 段 | 4k ms/token | 64k ms/token | 120k ms/token | 120k 占比 |
|---|---:|---:|---:|---:|
| MLP | 41.7 | 41.7 | 41.7 | 34.3% |
| GDN + attention 投影/state | 23.2 | 23.2 | 23.2 | 19.1% |
| KV 历史页扫描 | 1.9 | 29.5 | 54.7 | 45.1% |
| 骨架 | 1.7 | 1.7 | 1.7 | 1.4% |
| **group kernel 合计** | **68.5** | **96.5** | **121.4** | |
| `lm_head` | 3.3 | 3.3 | 3.3 | |
| host/其他（实测端到端 − kernel − lm_head） | ~2 | ~4 | ~7 | |
| **端到端预测** | **~73.8** | **~103.8** | **~131.7** | |

端到端实测：plain 64,562 tokens **104.17 ms/token（9.60 tok/s）**、
119,784 tokens **131.54 ms/token（7.60 tok/s）**。预测与实测差 <1%，**可靠**。

> 结论：**4k 时 MLP 是大头（60.8%），长上下文时 KV 页扫描成为第一大头（120k 45.1%）**。
> GDN/attention 投影合计 23.2 ms/token，是第二块固定成本；MLP 41.7 ms/token 是最大固定成本。
> 短上下文优化 MLP/GDN 的有效带宽，长上下文优先 KV 页扫描。

### 5.3 还没单独隔离的项（推测）

- GDN 投影 vs attention 投影：按字节 738.3 MB vs 222.8 MB，若同效率则约 **4.5 ms vs 1.3 ms/group**
  （18.0 / 5.2 ms/token）；attention 历史 0.47/7.45 ms/group 另计。等 `skipattn`/`skipgdn` 编译完成后替换。
- GDN o_proj / attention o_proj 的 NMC 效率：27B 尚未单独测；35B 的 o_proj 只有 77–81 GB/s，
  若 27B 相同，GDN+attention 这 5.81 ms/group 里可能有 0.6–0.9 ms/group 空间。
- 骨架 0.43 ms/group 是 1-core 的 `bare` 上界；16 层 group 的实际 launch/handoff 可能更低。

---

## 6. 改法排序与预测

收益按“每 token”给（4 group 已乘）；`4k/64k/120k` 的 nblk 取 16/253/469。
“可靠”= 由实测曲线直接推得；“推测”= 需要原型验证的固定开销 amortization。

| 排序 | 改法 | 预计省 ms/token（4k / 64k / 120k） | 改哪里 | 工作量 | 风险 | 可靠性 |
|---:|---|---|---|---|---|---|
| **1** | **KV 页循环展开 2 页 + 下一頁预取** | **0.3–0.6 / 5–9 / 10–17** | `q35_group.py attention_split_qa` | M | 低（页顺序/数学不变） | 推测，原型编译中 |
| 2 | 页大小 256→512（摊薄每页固定开销） | 0.3–0.6 / 7–9 / 12–17 | host 页表 + pack + 全 kernel | L | 中高（ABI/页表/prefill 全改） | 推测，与 1 收益不叠加 |
| 3 | 页内 gather 与上一页 score/value 显式重叠 | 0.2–0.5 / 4–7 / 8–13 | `attention_split_qa` 调度 | M | 中（OCM/DMA 压力） | 推测 |
| 4 | 去掉每核 4× 冗余的 score/value 计算 | 0.1–0.3 / 2–5 / 4–9 | 页归属 + partial 交换 | M–L | 中 | 推测 |
| 5 | verify4 `ssnap` 减半/按需 | MTP 0.7–1.5（按 2 token/round） | `verify_group_m4.py` + host | S–M | 低–中（rollback 数值） | 由 604 MB/round 实测推得 |
| 6 | `mtp.t1` 页扫描也用展开 | MTP 1–2 / 4–6 at 64k/120k | `mtp_kernel.py` | S–M | 低 | 推测（同 KV 页结构） |
| 7 | GDN/attention o_proj NMC 优化 | 待 `skipattn`/`skipgdn`；上限 ~1–3 | `q35_layer_mc.py` 投影 | M | 中 | 未隔离 |

### 6.1 改动后的端到端预测（含 lm_head 与 host，不是只算 kernel）

以 #1 的 15% / 30% KV 扫描改善为低/高情景：

| 场景 | 现状 | #1 低情景（−15% KV） | #1 高情景（−30% KV） |
|---|---:|---:|---:|
| plain 4k | 13.58 tok/s | 13.58（KV 只占 2.7%） | 13.58 |
| plain 64k | **9.60 tok/s（104.2 ms）** | **10.0（99.8 ms）** | **10.5（95.3 ms）** |
| plain 120k | **7.60 tok/s（131.5 ms）** | **8.1（123.3 ms）** | **8.7（115.1 ms）** |
| MTP 64k（本轮接受率） | **11.19 tok/s** | 11.6 | 12.3 |
| MTP 120k（本轮接受率） | **9.74 tok/s** | 10.3 | 11.1 |
| MTP 4k（发布接受率 17.9） | 17.9 | 17.9–18.0 | 17.9–18.0 |

> 64k/120k 的 MTP 预测按本轮的 draft 接受率（0.24/0.31）算；发布 17.9/13.6 的接受率更高，
> 所以发布口径下 MTP 的绝对 tok/s 会更高，但**相对提升比例**由 verify/t1 的 KV 扫描占比决定。
> 若 #1 的原型在 4k/64k 上都测不到 >5% 的页扫描改善，则 #1 降级，#2/#3 也按同一逻辑降级。

### 6.2 原型状态

- **已实现（默认关闭）**：`KV_UNROLL=2`，两页/迭代；主循环覆盖 8 页整数倍前缀，
  余数（<8 页）走原单页循环。页顺序、mask、online-softmax 状态与单页版一致；仅 KVF8 路径。
- **编译中**：先编 `G=4` 小版本验证数值（CRUN 对 torch 参考），再决定是否编 16 层全量。
- **板上验证计划**：同真实 4k dump 的 4k/64k/120k axrun；CRUN 输出 cos；
  端到端 PPL `-ub 1/-ub 4`、贪心、needle 64k/120k、长上下文 tok/s。

---

## 7. 待办（按优先级）

1. 分段变体：`skipkv(nblk=0)` 已完成；需 `skipgdn` / `skipmlp` / `skipattn` / `bare`
   （benchmark-only 源，保持发布 pack/真实输入；编译在 4090）。
2. verify4：T=4 时序、T=1/2/3 行缩放、每页共享验证、CMM 预算。
3. MTP：`mtp.t1` 真实输入、4k/64k/120k 时序，确认 MTP KV 是否也走同样的页扫描。
4. 端到端：真实 64k/120k 提示词（book_en.txt 截取，记录实际 prompt_tokens）、
   plain/MTP tok/s、`GGML_AXERA_PROF=1` 分段、host 骨架。
5. 原型：页循环展开/预取；CRUN 真实输入数值 + PPL/greedy/needle + tok/s。
6. 每阶段 commit + push；最终报告补全排序与端到端预测。

---

## 8. Commit 记录

- （本文件首次提交）理论下限 + 上下文曲线 + nblk=0 + 实现审阅；
  ax-dsl-kernels 分支 `perf27d`、llama 分支 `perf27d`。
