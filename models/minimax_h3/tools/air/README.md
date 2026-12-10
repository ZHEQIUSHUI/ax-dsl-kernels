# MiniMax H3 VAE encoder model-inference tests (audio-enc / video-enc)

Audio VAE **encoder** 与 Video VAE keyframe **encoder** 的 torch.compile（`backend="axera"`）→ axmodel
model-inference 配方目录，由源仓库的 `feat/h3_audio_vae_encoder` / `feat/h3_video_vae_encoder`
两分支合入。同名 `encoder_common/encoder_model` 已拆分为 `audio_encoder_*` 与 `video_encoder_*`；
audio VAE **decoder** 配方（`audio_vae_decoder_*.py` / `decoder_*.py`）留在源仓库同路径，未随迁。

---

# 第一节: audio VAE encoder

MiniMax H3 音频 VAE **encoder** 的 torch.compile（`backend="axera"`）推理验证。
入口 `audio_vae_encoder_build.py`，结构对齐
`qwen3vl/qwen3vl_board_smoke.py`：REFERENCE / SIMULATOR / NPU 三阶段独立开关，
支持 `--dump-axmodel` / `--compile-only` / `--load-axmodel`。

**当前交付配方（全图版，host 零模型数学）**：`--npu-mode NPU2`（默认）+
`--dtype bf16` → waveform `[B,1,800T]` fp32 直进、
已归一化 latent 直出（conv_in 与 `(z-mean)/std` 都在图内；旧 yasched
group-op 崩溃已被 2026-11-10 合入的 master 修复，T=64/207 均通过）。板测
（224）：**31.81 / 25.96 dB**，corr 0.9997/0.9987；**0.41 s/条件**
（conv_in 进图多花 ~0.1 s NPU）、axmodel 349 MB、编译 ~3 h。host 只剩
视图操作、H2D 1.3 MB（拆分版的 1/65）。历史上的 `--host-conv-in` 拆分
路径（host 算 conv_in + 85 MB H2D，0.29 s/条件）已删除。

**输入契约（固定 5 秒窗口）**：每条输入波形经 ffmpeg 提取 + 32 kHz 重采样后
一律切到 `FIXED_SAMPLES = 160000` 采样（5.0 s = 200 latent 步，契约常数
定义在 `audio_vae_encoder_build.py`，`--audio-steps` 可覆盖为冒烟几何）
——超过截断、不足右侧补零。切窗是 H2D 前的形状
整理而非模型数学；encoder 卷积非因果，边界效应只落在尾部感受野内（≤1-2 个
latent 步），`(z-mean)/std` 用 per-channel 常数（config 元数据）、与输入
统计无关，不受切窗影响。一个 axmodel 服务所有请求；改窗口 = 改一个常数
重编（编译时间与 T 基本无关）。

这里直接编译**完整的 encode forward**：FX Graph → Axera FrontendIR →
axmodel。conv→matmul 分解原语（`MatmulConv1d` / `_windows` / `_zero_pad`）
在 `model.py`（与源分支 `feat/minimax-h3-decoder` 的 `model.py` 同一文件）；
encoder 的 1D 卷积走 conv 引擎原生路径，只用其中 `_zero_pad`，其余符号服务
decoder 半边，随 decoder 配方日后合入时使用。

## 模型与边界

- 模型实现：`encoder_model.py`（自包含，仅依赖 torch + `model.py`）。复刻
  serving bundle `models/vaes/minimax_h3_audio_vae` 的 encode 半边
  （`DacAudioVAE`：`Encoder` → `AttnProjection` pre_block → `mean_proj`）：
  `[B, 1, 800T]` waveform → `[B, 32, T]` **已归一化** posterior-mean latent
  （`(z-mean)/std` 以 per-channel fp32 常数烘焙在图内，`LatentNormalize`；
  board runner 拿到 rows 只差一次视图 transpose/reshape）。
- checkpoint remap 见 `encoder_common.py`：flat `encoder.block.N` Sequential
  名重映射、weight-norm 加载期烘焙（`g*V/||V||`）、conv 权重保持 checkpoint
  的 `[O,I,K]` 原生布局（`NativeConv1d`）、q/k/v 三段 bias 融合进 qkv
  Linear、Snake1d 的 `1/(alpha+1e-9)` 烘焙。
- 模型层适配（背景约束：AX8860 矩阵引擎无 FP32 matmul 通路；FX conv 路径
  历史上不能承接 1D 卷积——本提交集的 conv1d 修复已解决，见下）：
  - 1D 卷积（dense/dilated/strided，含 EncoderBlock 尾卷积 k=2s/s）一律
    走 conv 引擎：`NativeConv1d`（`nn.Conv1d` 子类，checkpoint 的 `[O,I,K]`
    权重原样加载）走 `aten::conv1d` → NCL AxConv → conv 引擎，**fp32 累加、
    fp32 输出**，逐层 rel_rms 5e-4~~6e-5。依赖本提交集的两处工具链修复：
    FX 转换器 rank-3 卷积 NCL 约定（`axera_air/ops/inference/nn.py`）与
    `conv_utils.py` FUSE_WIDTH 的 kw>1 一律 de-fuse（旧行为对 tap 对齐尾
    tile 产生空 unfold、对头部 tile 重复计算 taps——静默 ~~50% 错误）。
    （历史上的 window-cat matmul 分解是修复落地前的原始配方——慢 3~~13×、
    逐层 rel_rms 2e-3~~5e-3——已删除，原始实现见源仓 git 历史。）
  - **causal attention 显式化**：matmul + softmax + 加性下三角 mask buffer
    （上三角 -1e4，softmax 下溢为严格 0，等价 `is_causal=True` SDPA）；
    `mean(dim=2)`（head 平均）+ `adaptive_avg_pool1d(256→32)`（无 converter）
    重写为精确等价的 reshape+mean；
  - 已知数值偏差：`GeGluMlp` 的 `GELU(tanh)` 在图内落到 erf 版 `AxGelu`
    （max ~3e-4，低于周围层的 bf16 舍入）；
  - 参数一律加载期塑形为广播形状（AOT 函数化会把图内参数 view 变成无
    converter 的 `aten::alias`）。
- 部署 dtype 配方（实测见精度阶梯）：**激活全程 fp32，仅 GEMM/conv 边界
  舍入 bf16**。axmodel 常数的精确分配（`load_audio_encoder` 加载期定型，
  `encoder_common.py` 的 recipe 注释为准）：
  - **bf16**：全部 1D conv 的 weight+bias（`NativeConv1d`）与
    pre_block 六个 Linear（`attn.qkv` / `attn.proj` / `proj` /
    `mlp.w0/w1/w2`）的 weight+bias；
  - **fp32**：其余一切 — LayerNorm / Snake1d 参数、causal mask、全部激活
    （GEMM/conv 输出即回 fp32；conv 引擎内部本就 fp32 累加、fp32 输出）、
    conv_in 的 7-tap 逐元素链与
    `LatentNormalize` 的 mean/std 常数（都在图内，精确 fp32）。
- checkpoint：`--model-dir`（默认 `/mnt/AI-data/MiniMax/MiniMax-H3`）下的
  `audio_vae/diffusion_pytorch_model.safetensors`（605 MB FP32，完整 VAE，
  md5 `8205d28c7bf52e6bf0aa5d745fabb8e7`，2026-08-20 发布原样未动）；
  `latents_mean/std` 取自其 config.json。**本文所有 axmodel（matmul/native ×
  NPU1/2/4，含交付版 `84b16314`）都编译自这一份权重**，版本间差异只在编译
  配置，不在权重。
- 输入复刻 serving `_load_waveform`：ffmpeg f32le 提取 + torchaudio
  `Resample(44.1k→32k)`（内核从 torchaudio 2.11 vendored——venv 的 torch
  没有配对的 torchaudio wheel；纯 torch 实现、跨版本稳定）+ 固定 5 秒切窗
  （超长截断 / 不足补零，`prepare_encoder_input`）。

## 环境与运行

```bash
source script/npu_dev
cd <npu-codebase 根目录>
D=torch_axera/third_party/axera_air/tests/model_inference/minimax_h3_vae

# 小几何图冒烟（REFERENCE = pyrun，无硬件）
python3 $D/audio_vae_encoder_build.py --audio-steps 8 --reference

# 真实音频 eager fp32 验证（固定 5s 窗口）
python3 $D/audio_vae_encoder_build.py --audio <media> --reference

# 交付产物：固定 5s 全图（bf16 + native conv，--npu-mode NPU2 默认，编译 ~3 h）+ 板端 payload
python3 $D/audio_vae_encoder_build.py --audio <media> \
    --simulator --compile-only --dtype bf16 \
    --dump-axmodel audio_vae_encoder_fullgraph_npu2.axmodel \
    --dump-payload board_payload

# 回放已导出的 axmodel（SIMULATOR，无需 NPU）
python3 $D/audio_vae_encoder_build.py --audio-steps 32 --simulator \
    --load-axmodel <m> --no-gate
```

参数速查：`--audio`（真实媒体文件，固定 5s 窗口 + eager fp32 参考）、
`--audio-steps`（输入窗步数，合成与 `--audio` 两条路径共用，默认 200 = 交付几何）、
`--dtype {fp32,bf16}`（GEMM 精度）、
`--npu-mode {NPU1,NPU2,NPU4}`（SIMULATOR/NPU 编译核数，默认 **NPU2** =
交付配置；`compile_to_axmodel.py` 的 `npu_mode` 参数，未显式传时回退读
环境变量 `AXERA_NPU_MODE`）、`--dump-axmodel/--compile-only/
--load-axmodel/--dump-payload`；其余与 qwen3vl 同名参数语义一致。

## 验证状态（真实 REF2VA dump：`d92f899f-*_io/audio_vae_encoder`，

2 条件 × 5.1667 s → `[2,1,165600]` → T=207，参考 rows `[414,32]`）

| 阶段                                                          | 结果                                                                                 |
| ------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| eager fp32 vs GPU dump rows                                   | **86.5 / 93.4 dB**（corr 1.000000）—— 移植 + 输入复刻正确                            |
| REFERENCE (pyrun) vs eager fp32 @T=8                          | max_abs 8.4e-5 —— 图结构正确                                                         |
| SIMULATOR 回放 @T=32（`--load-axmodel`）                      | rel_rms 2.4e-2 vs eager —— AX bf16 语义一致                                          |
| **AX8860 实板 · NPU1 matmul**（198.7 MB）                     | **31.78 / 25.89 dB**（corr 0.9997/0.9987），**1.65 s/条件**（2026-10-31/11-02）      |
| **AX8860 实板 · NPU2 native（交付）**（202 MB，md5 84b16314） | **31.84 / 26.19 dB，0.29-0.30 s/条件**（板 155，2026-11-10）；SIMULATOR 与板逐位一致 |
| AX8860 实板 · NPU4 native（master 含 bcace161 后）            | 31.81 / 25.96 dB（正确）但 0.52 s/条件、348 MB —— 见「多核现状」                     |

**板端速度/精度总表**（T=207，两条件，热态）：

| 配置                                               | 用时/条件   | SNR cond0/cond1 (dB) | axmodel  |
| -------------------------------------------------- | ----------- | -------------------- | -------- |
| NPU1 matmul                                        | 1.65 s      | 31.78 / 25.89        | 198.7 MB |
| NPU2 matmul                                        | 0.89 s      | 31.11 / 25.54        | —        |
| NPU2 native（旧 host-conv-in 拆分，路径已删）      | 0.29 s      | 31.84 / 26.19        | 202 MB   |
| NPU4 native（无 bcace161，输出错）                 | 0.24-0.26 s | 1.06 / 4.42 ✗        | 193.3 MB |
| **NPU4 native（含 bcace161，全图，当前交付形态）** | 0.52 s      | 31.81 / 25.96        | 348.4 MB |

注：当前交付配方 = 全图版（conv_in + `(z-mean)/std` 在图内，输入固定 5 秒窗）。
上表为 T=207 变长口径的历史实测（拆分行仅作对照，对应代码已删除）；
固定 5s（T=200）产物待按新契约重编实测，toolchain 侧 T=200 位于已验证的
T=64/207 区间内。

NPU4 多核编译还需要本提交集的两处调度修复（NPU2 不需要）：`n2n_concat_opt_mv`
的聚合 DDR 判定（a2a 两侧视图 + GEMM 切片叠加驻留超每核 OCM 时逐张量判定
漏判）与 `build_dma`/`ldst` 的 SDMA 18bit 单行上限折叠（cmodel 测试
`temppytest/verif_cfg/sdma_fold_test.py`）。

**精度阶梯**（eager 仿真 vs GPU dump rows，cond1/cond0；编码器对 bf16 远比
decoder 敏感，误差由 GEMM 边界的舍入主导）：

| 配方                                                         | SNR (dB)          |
| ------------------------------------------------------------ | ----------------- |
| 全 bf16（激活+权重）                                         | 13.8 / 19.0       |
| + conv_in 精确 fp32 逐元素（波形舍入单独贡献 ~80 dB 损失）   | 22.6 / 29.1       |
| + 激活全程 fp32、仅 GEMM 边界舍入（**最终配方**）            | **27.0 / 32.2**   |
| GEMM 输入舍入、fp32 输出（需工具链 bf16-in/fp32-out matmul） | ~36（逐层界外推） |
| bf16x2 拆分 + fp32 partial                                   | 82.2 / 61.4       |

逐层扫描定位：`encoder.conv_in` 的**输入**舍入单独把 SNR 打到 13.9 dB
（权重舍入无害，63.6 dB）——第一层是对相邻样本做差分的滤波器组，波形
自身的 bf16 噪声原样穿透；其余各层单独 36-55 dB。要突破 27/32 dB 需要
工具链支持 bf16 输入、fp32 输出的 matmul（AX8860 矩阵引擎内部本就 fp32
累加；DSL 路线的 quantization-aware ABI 已支持）。

### fp16 GEMM：无硬件通路（已确认），精度提升方向是 fp32 输出 dtype

**底层只有 bf16 matmul，不存在 fp16 matmul 通路**（工具链同事确认：
fp16 输入在计算时被转换为 bf16 matmul）。此前实测的 fp16 路线现象与
此一致：T=207 真实输入在 cmodel 与 AX8860 实板上输出全 inf（与输入
幅度无关），该转换路径不可用，`--dtype fp16` 已从脚本中移除。

提高精度的方向（同事建议，与本文精度阶梯的仿真结论一致）：**把 matmul
的输出 dtype 改成 fp32**（即 bf16-in/fp32-out）。eager 仿真该配置 ~36 dB；
若配合 hi/lo 拆分（bf16x2，3 次 bf16 matmul 在 fp32 中加和）可达
82/61 dB。当前 FX 路径把 matmul 输出 dtype 钉死为输入 dtype，且 torch
语义下 bf16 matmul 输出即 bf16——需要工具链支持后才能落地。

## 多核现状：NPU4 的 a2a 不均匀切分 bug（已由 master `bcace161` 修复）

auto-parallel 在 NPU4 下把激活时间维切给 4 核，L 不整除时尾核经
all_to_all/all_exchange 交换的**余数块数据是错的**（错误编译进图，cmodel
与实板逐位一致；NPU2 同样不整除但只走 AllGather，无恙）。根因与修复均
在工具链 master 提交 `bcace161`（a2a 输出统一重命名 `__output`，消除
shmem lowering 对 rank-local 切片名的依赖）——**必须包含该提交编译**，
用它之前的 master 编出的 NPU4 模型输出损坏（上表 1.06/4.42 dB）。

但 `bcace161` 在本模型上有 **~2× 性能/体积代价**：重命名使各核集合通信
输出不再共享名字、常数去重失效（193.3 → 348.4 MB，0.26 → 0.52 s/条件），
修复后 NPU4 反而慢于 NPU2（0.29 s）——因此默认交付 NPU2。待工具链对
重命名输出恢复共享常数后 NPU4 有望回到 ~0.24 s。完整证据链与复现包：
`/data/lihongjie/minimax-h3/1027/npu4-multicore-ocm-fix.md` §4.8/§4.8.1、
`/data/lihongjie/minimax-h3/npu4_a2a_repro/`（纯 cmodel 复现，~20 min/case）。

## 板端运行

- **板端统一部署形态（venv + torch）**：
  `audio_vae_encoder_board_np.py --axmodel <m> --payload <dir> [--save-rows <dir>]`。
  经 `axera_air.runtime.npu_executor.NPUExecutor` 执行（numpy 进出），
  `axera_air` 从部署的 E2E 树 PYTHONPATH（`<repo>/torch_axera/third_party`）
  导入。图输入 = 波形 `[2, 1, 160000]` fp32 直进（conv_in 在图内），输出 =
  已归一化 latent，rows 只差一次视图 transpose/reshape——板上零 encoder
  数学。payload 为 build 入口 `--dump-payload` 写出的 `payload.npz`
  （`input_0` 波形 + `ref_rows_0` eager fp32 参考 rows）+ `meta.json`。
  `AXCL_LIB_PATH=/usr/local/axhelix/lib`（注意是 lib **目录**）、
  可写 CWD。AX8860P 对 AX8860 目标的 axmodel 逐位兼容。

## 已知限制与工具链备忘

- **yasched group-op 悬空引用（已修复）**：conv_in 的 7-tap 逐元素链留在
  图内时，2026-11-10 之前的工具链从 T≥64 起调度崩溃
  `KeyError: 'mul_1'`（group-op 融合后 tap 乘积的 compute job 消失但 tiled
  load 仍按 base 名读）。master 修复后全图 T=64/207 均通过——这正是当前
  交付全图配方成立的前提；历史拆分路径（`--host-conv-in`）因此存在、
  已随修复删除。
- **window-cat 的 bf16 cast 必须在拼接之前**（拼接后 cast 使 [K·C, tile]
  张量以 fp32 物化，OCM 放不下，T≥32 即 `ocm alloc with ddr_swap failed`）。
  已写入 `encoder_model.py` 的注释。
- **yasched 调度器递归深度随 T 线性增长**：build 入口已设大 recursionlimit
  规避；T 远超 200 时留意。

---

# 第二节: video VAE keyframe encoder

Vendored port of the H3 video VAE **encode** half for the keyframe (imgvid
condition) contract, following the audio VAE encoder/decoder axmodel recipe:
torch.compile the per-tile network with `backend="axera"`, native convs on
the conv engine (bf16 boundary / fp32 accumulate), fp32 activations between
convs, everything else on the host in exact fp32.

## Contract (GPU serving, verified bit-exact end to end)

```
PIL image [768x1344 RGB]
  -> uint8/255 + ImageNet normalize                (host, fp32, exact)
  -> 256px tiles / 64px min overlap                (host; serving encoder_tiling=1)
  -> per-tile NPU graph: [1,3,256,256] fp32 -> [1,48,16,16] fp32 moments
  -> blend-assemble [1,48,48,84]                   (host, exact)
  -> DiagonalGaussian sample with seed-42 noise    (host; noise is a CPU
     MT19937 constant — torch.randn(shape) in sample() is a CPU tensor)
  -> fp16 latent cast -> (z-mean)/std -> [1,2,2] patchify -> rows [1008, 96]
```

The T=1 degeneration is exact: causal zero temporal padding makes every 3D
conv reduce to its last temporal tap (a 2D conv); time strides (1 or 2)
both keep depth 1. The encoder becomes a pure 2D CNN (~26 convs, 13
GroupNorm(32, eps 1e-6), reflect pad 1 everywhere = edge-slice cat).

## Files

| file                            | role                                                                                                                                                                               |
| ------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `video_encoder_model.py`        | vendored network: `VideoKeyframeEncoder` (tile moments), `NativeConv2d`, `GroupNormSiLU` decomposition                                                                             |
| `video_encoder_common.py`       | checkpoint remap (sglang 3D -> 2D last-tap), latent stats from metadata, preprocessing, tile geometry/blend/assembly, host tail, scoring                                           |
| `video_vae_encoder_build.py`    | build entry: `build(canvas, ...)` takes the caller's normalized canvas; eager fp32 gate, REFERENCE/SIMULATOR/NPU whole-graph compile, axmodel/payload dump (CLI = synthetic smoke) |
| `video_vae_encoder_board_np.py` | numpy board runner (single axmodel; NPUExecutor via axera_air on the deployed venv)                                                                                                |

## Verified numbers (2026-11-11)

| comparison                                                         | value                                                                                                                     |
| ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------- |
| 184 GPU fp32-source weights vs GPU dump rows (serving env)         | **bit-exact** (max_abs 0.0)                                                                                               |
| 184 GPU fp16 checkpoint (this port's weights) vs dump              | 66.0 dB (fp16-weight ceiling)                                                                                             |
| 184 GPU true-fp32 vs dump                                          | 43.4 dB — the DUMP itself was produced with cudnn **TF32 convs on** (PyTorch default); this is the dump's own noise floor |
| dev eager fp32 port (2D degenerate, fp16 weights) vs 184 true-fp32 | **121.0 dB, corr 1.000000** — port exact                                                                                  |
| dev eager fp32 rows vs dump rows                                   | 43.4 dB (== 184 true-fp32 vs dump: pure TF32 noise)                                                                       |
| REFERENCE pyrun (bf16 conv boundaries) vs fp32 eager, 256 tile     | rel_rms 9.2e-3                                                                                                            |
| SIMULATOR cmodel 128x128 tile NPU1 vs fp32 eager                   | rel_rms 2.5e-3, 246 s compile                                                                                             |
| whole-graph 256 tile compile (184, 80c)                            | NPU4 792 s / NPU1 743 s, 246 MB                                                                                           |

**AX8860 silicon (x86 ai03, whole 28-tile keyframe encode 768x1344):**

| variant                        | per tile | per keyframe | moments vs 184 true-fp32             | rows vs GPU dump         |
| ------------------------------ | -------- | ------------ | ------------------------------------ | ------------------------ |
| whole-graph NPU4 (deliverable) | 124 ms   | 3.47 s       | 43.77 dB / corr 0.99996              | 30.44 dB / corr 0.99955  |
| whole-graph NPU1               | 122 ms   | 3.40 s       | 43.77 dB — **bit-identical to NPU4** | 30.44 dB — bit-identical |

The NPU4 multicore schedule is numerically identical to NPU1 on this conv
net (no collectives corruption class) at equal wall time — the graph is
DDR-bound, so 4 cores neither help nor hurt. aarch64 AX8860P (farm board
10.126.29.224) is **bit-identical** to x86 ai03 (same dB to every digit,
128 ms/tile, 3.58 s/keyframe). Board rows artifacts in dump schema:
`ref_work/outputs_board_ax8860_rows_npu4.pt`.

Weight provenance: `minimax_h3_video_vae_fp16.safetensors` (5.2 GB, sglang
naming, latents stats in safetensors metadata at full precision) — the
highest-precision file in `/data/lihongjie/MiniMax-H3/Comfy-Org/MiniMax-H3/vae`
on lihongjie@10.122.86.184. The GPU serving stack used the fp32
`source/model.safetensors` (10.4 GB); fp32-vs-fp16 weights differ by 131 dB
at moments level (negligible vs the 43.4 dB dump floor).

## Deployed artifacts (absolute paths, dev box)

| artifact                             | path                                                                                              | size / md5                                                                 |
| ------------------------------------ | ------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| **deliverable axmodel (whole NPU4)** | `/data/lihongjie/minimax-h3/video-vae-encoder/npu-codebase/output/video_enc_tile256_npu4.axmodel` | 246.2 MB / `65b46f540d651fe841bd36779ff9ef6c`                              |
| whole NPU1 (bit-identical output)    | `.../output/video_enc_tile256_npu1.axmodel`                                                       | 246.2 MB / `389401d5253f6f548b722399e3d3fdf6`                              |
| board payload                        | `.../output/board_payload/payload.npz` (+`meta.json`)                                             | canvas fp32, 28 tile boxes, latent overlaps, eps, stats, dev-eager moments |
| board rows (dump schema)             | `/data/lihongjie/minimax-h3/video-vae-encoder/ref_work/outputs_board_ax8860_rows_npu4.pt`         | rows [1008,96] + dump metadata verbatim                                    |
| checkpoint (compile source)          | `/data/lihongjie/minimax-h3/video-vae-encoder/weights/minimax_h3_video_vae_fp16.safetensors`      | md5 `1ee197be90b5ed2b684d1f65ad1d9aa1`                                     |

Copies: 184 `/data/lihongjie/video-vae-enc/out/`; aarch64 board 224 `/root/venc/`; ai03 `/home/ai03/h3_out/venc/`.

## Board deployment usage (the exact recipe used for the silicon runs)

Model interface: **one engine invocation per pixel tile** — input fp32
`[1,3,256,256]` (preprocessed: uint8/255, ImageNet-normalized), output fp32
`[1,48,16,16]` moments (`mean|logvar` 24+24 ch). A different canvas size
just changes the host-side tile count/geometry (`encoder_common.tile_geometry`);
other tile shapes need a recompile (graph is shape-specialized).

Board deployment is the unified venv + torch form: the runner executes
through `axera_air.runtime.npu_executor.NPUExecutor`, imported from the
deployed E2E tree (`PYTHONPATH=<repo>/torch_axera/third_party`). Stage next
to each other: the runner script, `payload.npz` + `meta.json` (from
`--dump-payload`), and the axmodel.
Runtime env: `AXCL_LIB_PATH=/usr/local/axhelix/lib` (the bridge also finds
`/usr/local/axhelix/lib/libaxcl_rt.so` by default).

```bash
cd <venc_dir> && AXCL_LIB_PATH=/usr/local/axhelix/lib \
  PYTHONPATH=<repo>/torch_axera/third_party <venv>/bin/python \
  video_vae_encoder_board_np.py --axmodel video_enc_tile256_npu4.axmodel \
  --payload payload.npz --save rows_out --runs 3
```

Output: `rows_out/board_out.npz` (moments + rows + per-tile ms) and
`board_metrics.json` (SNR/corr vs the payload's dev-eager moments).
Speed method: `--runs 3`, report the last warm run
(per-tile spread ≤1 ms observed).

## Typical commands

```bash
# dev: mechanism smoke on a synthetic canvas (REFERENCE pyrun + SIMULATOR cmodel)
python video_vae_encoder_build.py

# deliverable: whole-graph axmodel (NPU4), no NPU needed
python video_vae_encoder_build.py --simulator --compile-only \
    --dump-axmodel output/video_enc_tile256_npu4.axmodel \
    --dump-payload output/board_payload --npu-mode NPU4

# caller: build on a real canvas (the calling program prepares the input)
#   from video_encoder_common import prepare_keyframe_input
#   from video_vae_encoder_build import build
#   canvas = prepare_keyframe_input(pixels_uint8_hwc)   # [1,3,H,W] fp32
#   results = build(canvas, dump_axmodel=..., dump_payload=...)

# replay-score a dumped whole axmodel on cmodel
python video_vae_encoder_build.py \
    --load-axmodel output/video_enc_tile256_npu4.axmodel --simulator

# board (deployed venv: torch + axera_air via PYTHONPATH)
python3 video_vae_encoder_board_np.py --axmodel video_enc_tile256_npu4.axmodel \
    --payload payload.npz --save rows_out
```

## Recipe notes / gotchas

- **No matmul anywhere** — AX8860 has no fp16 matmul path (fp16 truncates
  to bf16 inside the engine); every conv runs natively (bf16 ifm boundary,
  fp32 accumulate/out). `aten::sqrt` converter ported (GroupNorm
  denominator); GroupNorm decomposes (reshape/mean/sub/mul/div/add —
  `aten::group_norm` has no converter); reflect pad 1 = edge-slice `cat`
  (width-1 mirrors need no flip; `aten::pad`/`aten::flip` have no
  converters).
- **The dump's 43.4 dB floor is TF32**: reproduce with
  `torch.backends.cudnn.allow_tf32 = True` (default) on 184; the true-fp32
  reference needs it OFF. All NPU numbers should be read against BOTH the
  dump (contract) and the true-fp32 184 reference (accuracy).
- Contract noise: `DiagonalGaussianDistribution.sample()` calls
  `torch.randn(mean.shape)` — a **CPU** tensor (MT19937, default generator
  freshly seeded 42 by the serving recipe) moved to device afterwards.
  `encoder_common.make_eps` reproduces it on any torch build.
- Compile stage graphs under `torch.no_grad()` (yasched sort_output breaks
  on autograd-added outputs — audio decoder lesson).
- `latents_mean/std` come from the checkpoint **metadata** (full fp32
  precision, identical to the serving component config); the fp16-rounded
  tensors in the file differ (~1e-3 rel on rows).

---

# 第三节: video VAE reference-video (multi-frame) encoder

REF2VA 任务的**参考视频**编码 port（与第二节的单帧 keyframe encoder 并列、
独立实现，按 serving 契约复刻 `reference_encoding.minimax_h3_encode_reference_video_rows`
→ `klvae.encode_videos` → `encode_temporal`）：

```
参考视频 uint8 [T, H, W, 3]
  -> /255 + ImageNet normalize（exact fp32，host）
  -> chunk 级 trim 对齐 + 17 帧分块（尾块末帧重复补齐，encode_temporal 原样）
  -> 每 (chunk, tile) 一次 NPU 图调用: [1, 3, 17, 256, 256] -> [1, 48, 5, 16, 16] moments
  -> 逐块 28 tile blend 装配（与 keyframe 同一 split_tiles/blend 几何）-> 逐块 cat
  -> 去掉最后 token_drop=3 个 latent 步（重复帧补齐伪影）
  -> seed-42 CPU 噪声一次性采样 -> fp16 latent -> (z-mean)/std -> [1,2,2] patchify
  -> rows [latent_t*24*42, 96]
```

38k REF2VA dump 几何：124 帧 → 8 块（尾块 5 真实帧 + 12 重复帧）→ 40 步 − 3 = latent
[1,24,37,48,84] → rows [37296, 96]。

## 分解（exact，非近似）

3D causal CNN 在 `[T, C, H, W]` 帧批张量上精确落成 2D 卷积：

- 网络里所有时间卷积都是 **k_t=3 因果**（`BaseConv3d` 左补 2 个零帧）：
  `y[t] = W2·x[t] + W1·x[t−1] + W0·x[t−2]` = 通道堆叠移位窗口
  `X[t] = cat(x[t−2], x[t−1], x[t])` 上的**一个** 2D 卷积
  （`W_cat = cat(W[:,:,0..2], dim=输入通道)`）；
- 时间 stride 2（L1/L2 下采样）= 偶数输出帧上同一构造（`T_out = ceil(T_in/2)`，
  17 → 9 → 5）；
- `k_t=1` 卷积（nin_shortcut / quant_conv）= 逐帧 2D 卷积（pointwise，直接吃
  `[T,C,H,W]`）；
- GroupNorm 时间隔离（`TemporalIsolatedGroupNorm` 把时间并入 batch）= T=1 port 的
  `GroupNormSiLU` 原语直接可用；
- 因果补零在图内以 `x[:, :1] * 0` 构造（`aten::zeros`/`constant_pad_nd` 无
  converter，slice/mul/cat 有）。

**一个 axmodel 服务所有 chunk 与所有 tile**（重复补齐让每个 chunk 恰好 17 帧；
tile 几何与 keyframe 相同的 256/64）。空间层级 256→128→64→32→16 与时间层级
17→17→9→5→5→5→5 的完整计划见 `video_encoder_mf_model.py` 模块 docstring。

## 验证状态

| 项                     | 结果                                                                                                                                                                                                         |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| chunk 计划             | 124→8 块/37 步、107→7/32、192→12/57；不可对齐长度拒绝（与 serving `get_suitable_video_length` 同步）                                                                                                         |
| 因果时间卷积分解       | 对拍真实 `BaseConv3d`：max_abs 2.2e-06（fp32 求和顺序噪声）                                                                                                                                                  |
| **全栈等价**           | 随机权重下对拍**真实 serving `EncoderFCN3D`+quant_conv**：`rel_rms 1.96e-06`（`test_video_encoder_mf.py`，无需 checkpoint）                                                                                  |
| host 尾部              | 40 步 − 3 → rows [37296, 96]；前缀（trim=False）模式精确                                                                                                                                                     |
| eager vs GPU dump rows | 调用方对分（build 在 payload 里携带同输入的 `eager_rows`）——待跑，需要 released checkpoint（`video_encoder_common.DEFAULT_CHECKPOINT`，本机不在）；dump 有 TF32 卷积地板，预期 ~40-50 dB（同 keyframe 口径） |
| axmodel 编译 / 板端    | 待跑——图 ≈ keyframe 单帧图的 ~9× 计算量（17 帧 L0 主导），编译时长与激活驻留需实测                                                                                                                           |

## 文件与运行

| file                           | role                                                                                                                             |
| ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------- |
| `video_encoder_mf_model.py`    | 帧批 2D 分解网络（chunk-tile 图 `[1,3,17,256,256] → [1,48,5,16,16]`）                                                            |
| `video_encoder_mf_common.py`   | 3D kernel remap（保留全部时间 tap）、chunk 计划、host 尾部                                                                       |
| `video_encoder_mf_build.py`    | build 入口：`build(frames, ...)` 调用方 uint8 帧输入；eager fp32 门 + REFERENCE/SIMULATOR/NPU 编译 + payload（CLI = 合成帧冒烟） |
| `video_encoder_mf_board_np.py` | 板端 runner（numpy 进出 NPUExecutor，torch 组装/尾部）                                                                           |
| `test_video_encoder_mf.py`     | 等价性测试（随机权重 vs 真实 serving 实现，无需 checkpoint）                                                                     |

```bash
# 机制冒烟（合成帧，REFERENCE pyrun + SIMULATOR cmodel）
python video_encoder_mf_build.py

# 编译交付 axmodel（--npu-mode NPU4 默认，bf16 conv 边界）+ 板端 payload
python video_encoder_mf_build.py --simulator --compile-only \
    --dump-axmodel video_enc_mf_npu4.axmodel --dump-payload board_payload

# 调用方：真实帧输入（uint8 [T,H,W,3]，长度需满足 chunk 计划）
#   from video_encoder_mf_build import build
#   results = build(frames, dump_axmodel=..., dump_payload=...)
# port 对分 GPU dump：比较 payload 的 eager_rows 与调用方手里的 GPU rows

# 板端（统一 venv + torch 部署形态）
python3 video_encoder_mf_board_np.py --axmodel video_enc_mf_npu4.axmodel \
    --payload board_payload/payload.npz --save rows_out
```

payload 说明：帧以 **uint8** 存（[124,768,1344,3] ≈ 380 MB，fp32 canvas 是 1.5 GB），
板端按 serving 配方在 numpy/torch 里精确归一化；meta.json 携带 chunk 计划、tile
几何参数、latent 维度与 seed；payload 另带构建时全链 eager fp32 的
`eager_rows` 供板端自评分（与 GPU dump rows 的对分由调用方完成）。
