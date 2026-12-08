## 9. 第九轮：奇数组档位尾组算错（2026-11-23）

### 9.1 根因

受影响的是 `padded % 512 == 256` 的所有 runtime 档。`dense_attn_kernel.py`
的 `_runtime_tail_layout()` 对这类宽度把最后 K/V 组设为 **256 行**
（512 对齐档则设为 512 行）；`_minimax_h3_attention()` 剩余的一个 256 行 query
state 走 prepared-Q 尾路径，`_attention_tile()` 用
`_online_attention_merge_head_group_wide()` 做**单状态** wide merge，K/V tile
也是 256 列。这个单状态 256x256 score 路径在完整 DiT block 的 CRUN/BRUN
调度下会被错误排布：尾组内一部分有效行得到错误结果，坏行数与有效尾行数
一起增长（768 从第 518 行起坏，1280 从 1024 行起坏）。偶数档没有这个 remainder：最后 256 行是最后一个 512-row query group
的第二个 query state，走两状态 `_online_attention_merge_pair_update()`。

第一版修复把 prepared-Q 尾改成“同一 256 行 Q 喂两遍”的 pair 仿真。它仍使用
同一 256 列 K/V tile，不是可靠修复：768 R64 尾组最小 0.9936（19 行 <0.999），
768 R128 最小 0.9799（167 行），1280 R64 `used=1029` 也再次暴露坏行。

最终修复不再保留“单个 256 行缺失 query state”：奇数 runtime 档取
`ceil(token_count/512)` 个 query group，最后一个 group 的 offset 在运行时
clamp 到 `token_count-512`，与上一组重叠 256 行，只依赖已验证的两状态
512-row group 路径。重叠部分被确定性重算并覆盖，结果幂等；prepared-Q 尾
路径现在只在 static packing 下使用。

### 9.2 为什么只在奇数档、为什么第二/四轮 CRUN 没发现

- 768/1280/1792/2304/2816/3328/3840/4352/16640 的 `padded % 512 == 256`，
  是唯一会编译 256-row remainder 的档；512/1024/1536/2048/2560/3072/3584/
  4096/4608 以及 granule-512/1024 的所有档都是 512 对齐，不进入该路径。
- 第二/四轮 CRUN 只报全局 cos，且 `used` 离 `padded` 很远：768 用
  `used=556`（尾组只有 44 行），1280 用 `used=1075`（51 行），16640 用
  `used=16435`（51 行）。全局 cos 被前面 90% 的正确行稀释后仍然 >0.999。
  按行复查旧输出，768 `used=556` 的 44 个尾行里已有 19 行 <0.999
  （min 0.9922）；1280 `used=1075` 的 51 个尾行里 24 行 <0.999
  （min 0.9831）。所以不是 CRUN 跑错了，而是抽样位置 + 只看全局 cos 掩盖了它。

### 9.3 修复后 CRUN（真实输入 / GPU ref / used≈padded）

所有新数字都是当前交付文件的同一 SHA-256；所有计入证据的 CRUN 并发不超过 2，`nice 19`。期间曾误起两个 1280 base 进程与旧对照重叠，发现后立即按确切 PID 终止，二者未产生任何证据。
旧数字来自同一真实输入、同一 tail 起点的修复前 kernel。

| tier / model | used | old cycles | old tail min / bad | new cycles | new global cos | new tail min / bad | delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| 768 block | 767 | 936,338 | 0.980249 / 166 | 1,059,922 | 0.999970 | 0.999934 / 0 | +13.20% |
| 768 R64 | 767 | 994,552 | 0.991610 / 151 | 1,117,028 | 0.999969 | 0.999903 / 0 | +12.31% |
| 768 R128 | 767 | 1,013,155 | 0.991931 / 148 | 1,134,873 | 0.999974 | 0.999889 / 0 | +12.01% |
| 1280 block | 1279 | 1,683,675 | 0.980540 / 171 | 1,866,790 | 0.999940 | 0.999799 / 0 | +10.88% |
| 1280 R64 | 1279 | 1,970,362 | 0.999847 / 0 | 1,970,367 | 0.999950 | 0.999833 / 0 | +0.0003% |
| 1280 R128 | 1279 | 1,815,966 | 0.980390 / 180 | 1,994,191 | 0.999944 | 0.999846 / 0 | +9.81% |
| 1792 block | 1791 | 未跑（本轮只要求新档） | - | 2,785,720 | 0.999952 | 0.999887 / 0 | - |

1280 短尾 `used=1029`（尾组 5 行）：

- block：1,866,795 cycles，global 0.9999507，尾组 min **0.9998663**，坏行 **0**。
- R64：1,970,362 cycles，global 0.9999450，尾组 min **0.9998573**，坏行 **0**。
- 修复前 1280 宽路径在 `used=1075` 已经有 24/51 坏行；第一版 pair 仿真在
  `used=1029` 的 block 尾组 min 只有 0.99675（1 行 <0.999），所以被否决。

证据文件：

- `crun_out/round9_768_base_interm.json`（旧 768 block）、
  `crun_out/round9_768_r64_old.json`、`round9_768_r128_old.json`。
- `crun_out/round9_1280_base_old.json`（旧 1280 block）、
  `round9_1280_r64_old.json`、`round9_1280_r128_old.json`。
- `crun_out/round9_768_overlap.json`（新 768 block，文件 SHA 与交付一致）、
  `round9_768_r64_final.json`、`round9_768_r128_final.json`。
- `crun_out/round9_1280_base_overlap_u1279.json`、`..._u1029.json`、
  `round9_1280_r64_final.json`、`round9_1280_r64_u1029_final.json`、
  `round9_1280_r128_final.json`。
- `crun_out/round9_1792_base_overlap_u1791.json`。

### 9.4 性能回退（超过 3%，请 owner 决定）

正确路径每个奇数档多算一个 512-row query group（重算尾部前 256 行）：

- 768 block/R64/R128：**+13.20% / +12.31% / +12.01%**。
- 1280 block/R128：**+10.88% / +9.81%**；1280 R64 实测 **+0.0003%**
  （旧 R64 恰好也走了同成本的调度，但精度是数据相关的，不能依赖）。
- 1792 block 新 2,785,720 cycles。旧 wide 路径本轮未单独仿真；早先的
  pair-tail 中间版本是 2,545,477 cycles（+9.44% 仅作参考，不是旧发布版）。
- 3840/4352 多算一组的占比更小；16640 的 attention 占比低，未做新一轮
  CRUN（按任务要求大档不跑仿真）。

这是修正单状态 miscompile 的实测代价。没有找到既不改算法、又对所有 tested
`used`（包括 5 行短尾）都正确且 ≤3% 的路径；若要压到 3% 以内，需要新增
专用 512-wide 单状态尾 kernel 或改算法，本轮未做。

### 9.5 同类风险排查

- **t2i granule 1024（5632…16896）**：全部是 512 的整数倍，最后 1024 行由
  完整的 512-row query group 覆盖，不进入 256-row remainder；不受影响，未重编。
- **16640（granule 256）**：`16640 % 512 == 256`，属于受影响档，已按
  512-row overlap 重编 base/R64/R128。其旧 CRUN 的 `used=16435` 只有 51 个
  尾行，和 1280/768 的漏检方式相同；本轮按任务要求不跑大档 CRUN，由 owner
  板上验收。
- **编辑 granule 512（2560…10240）与 granule 1024（11264…20480）**：全部
  512 对齐；`dit-block-edit` / `dit-final-edit` / 第八轮 edit-lora R64/R128
  均不编译 256-row remainder，未重编。
- **token refiner 512-row 窗口**：复用了 `_minimax_h3_attention`，但所有编译
  窗口都是 512 行整数倍，query group 覆盖全部行，不进入 remainder；未重编。
- **dit-final**：不含 dense attention，文件大小不随奇偶变化；未重编。
- **偶数 256 档**：不进入 remainder；未重编。
- **零 LoRA 对照**：本轮没有把 `used=1029` 的全零 pack 跑出一份有效 cos
  （进程在 simulator 阶段退出）；改用真实 R64 在同一短尾上验证，尾组
  0.999857、0 坏行。全零 LoRA 的等价性在前几轮 5632/12288 已验，本轮未重做。

### 9.6 交付与校验

- `deliver_round9/`：27 个 AXModel（9 档 × block/R64/R128），
  76,819,795 B；`manifest.json` / `SHA256SUMS` / `README.md`。
- purpose/shape 字符串逐字沿用已发布 manifest；ABI 名称、顺序、dtype、
  输出顺序不变。base 38 个 ABI value（34 入 + 4 出），LoRA 46 个
  （42 入 + 4 出）。
- `python scripts/check_round9_delivery.py` 校验了 27 个文件的 bytes/SHA、
  purpose/shape 与已发布产物一致，以及 ONNX input/output 名称/类型/非序列
  维度与旧 ABI 一致；结果 `logs/round9_delivery_check.log`。
- 源码提交：`h3perf` `34818da68d`，`h3perf-r128` `9188e486ae`，作者
  ZHEQIUSHUI，未 push。
- `FIRST_READY` 是第一版 768/1280 base 的时间戳；其 pair 仿真版本已被本目录
  的最终 overlap 版本取代，owner 请以当前 `manifest.json` / `SHA256SUMS` 为准。

### 9.7 未做

- 板上 BRUN/整图：未做，按纪律不登录板子，由 owner 的 C++ 程序验收。
- 1792 旧 wide 路径的对照 CRUN：未跑；任务只要求新档 1792 block。
- 2304…4352、16640 的新 CRUN：未跑；按任务要求只做编译 + ABI/SHA/manifest
  校验，其余由 owner 板上出图验收。
- 板端四核寄存器 / CMM：未接触。

## Board acceptance (2026-11-24)

The 27 recompiled kernels were installed on an AX8860 board and checked with full images through `axdiffusion-server`
(107-token prompt, bottom 256 px inspected at native resolution):

- plain blocks: 1024x1024 (`used` 1131, tier 1280) twice, and one near-full image on each of 768, 1280, 1792, 2304, 2816,
  3328, 3840, 4352 (`used` within 7 rows of `padded`), plus 4096x4096 on 16640: all clean;
- LoRA R64 and R128: 1024x1024 twice each and near-full images on 768, 2304, 4352: all clean.

Timings on the board, same process, old kernels vs. new (DiT, 6 steps, 19-token prompt): 1024x1024 5.63 s -> 5.91 s
(+5%), 2048x2048 23.97 s -> 24.10 s, 2720x1536 23.23 s -> 24.10 s, 1024x1024 + LoRA R64 5.96 s -> 6.22 s,
4096x4096 152.3 s -> 155.5 s. Tiers that are even multiples of 256 are unchanged.
