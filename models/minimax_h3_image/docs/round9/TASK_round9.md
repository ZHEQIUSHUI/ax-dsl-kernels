# h3perf 第九轮：修"奇数组档位"尾组算错（已发布 kernel 的精度 bug，最高优先）

## 现象（owner 11-23 在板上实测，文生图，真实长提示词 107 token，seed 固定）
对 512…4608 每个 256 步长档各出一张 used≈padded 的图（used 距 padded 0–7 行），放大看底部：
- **坏**：768、1280、1792、2304、2816、3328、3840、4352（padded/256 为奇数）——图像最底部若干行糊化/拼贴状错位；
  1280 档 used=1262 时底部约 220 px（≈最后 238 个有效行）全坏，used=1110 时坏约 70–100 px；768/1280 最严重，档位越大越轻但 4352 仍可见。
- **好**：512、1024、1536、2048、2560、3072、3584、4096、4608（padded/256 为偶数）——底部完全干净。
- 同一 1280 档、短提示词（used=1029…1052）基本看不出问题 → 坏的是**最后一个 256 行组里的有效行**，与 used 超过 (padded-256) 的行数成正比。
- 坏档的 block axmodel 文件大小都是 ~2.649 MB，好档都是 ~2.286 MB：奇数组档位走了不同的代码生成路径
  （猜测是 query group 成对处理后剩下的单个 256 行"remainder/尾组"路径在 runtime sequence_bounds 下算错，
  类似第六轮 1024 行尾组的问题；commit 2560e4bfb0 / 22c087192b "fuse dense attention remainders" 附近请重点看）。
- LoRA R64/R128 的同档 kernel（文件大小同样按奇偶交替）大概率同病。final kernel 大小不随奇偶变，暂不怀疑，但请一并确认。

## 要做的事
1. 找到根因并写进 REPORT.md（哪段代码、为什么只在奇数组档位出错、为什么第二/四轮 CRUN 没发现——当时 used 取在哪）。
2. 修复。优先让奇数组档位走与偶数档相同、已验证正确的路径；性能回退不超过 3% 可接受，超过请给出数字让我定。
3. 排查同类风险并在 REPORT 里逐项给结论（有问题就一起修、一起重编）：
   - 文生图 granule 1024 档（5632…16896）与 16640；
   - 编辑档 granule 512（2560…10240）与 granule 1024（11264…20480），含第八轮的 edit-lora R64/R128；
   - token refiner 的 512 行窗口 kernel。
4. 重编所有受影响的档位：`dit-block`、`dit-block-lora`(R64)、`dit-block-lora-r128` 的 768/1280/1792/2304/2816/3328/3840/4352，
   以及第 3 步查出的其他档。purpose/shape 字符串/ABI 与现有产物完全一致（owner 直接替换文件）。

## 验收（缺一不可，注意 owner 嫌 CRUN 仿真占 CPU：只跑下面列的小档，不要跑大档仿真）
- CRUN，真实输入对 GPU ref，**used 取 padded-1 … padded-8（尾组几乎填满）**，按行报告 cos：全局、尾组最小行、尾组 <0.999 行数。
  必跑：768、1280 的 block / R64 / R128（修复前先用旧 kernel 复现出低 cos，证明用例能抓到这个 bug，再给修复后的数字）；1792 block 一档。
  其余奇数档只做编译 + ABI/sha/manifest 校验，owner 上板出图验收。
- 同时给 1280 档 used=1029（短提示词）的数字，确认修复没有弄坏短尾。
- PYRUN 不算精度证据。CRUN 并发不超过 2 个，nice 19。

## 交付
- `deliver_round9/`：axmodel、manifest.json（格式同 round8）、SHA256SUMS、README.md；先把 `dit-block` 的 768 与 1280 两档修好编出来，
  立刻写 `deliver_round9/FIRST_READY`（一行时间戳），owner 先上板验证方向，再编其余档。全部完成写 `deliver_round9/ALL_READY`。
- REPORT.md 追加第九轮一节（不要覆盖旧内容）。
- 源码提交到 h3perf / h3perf-r128 分支，作者 ZHEQIUSHUI <qiushui.zhe@gmail.com>，不加 Co-Authored-By。

纪律同前：不登录板子、不 push；并行编译注意内存留余量；不要改 h3edit 目录。
