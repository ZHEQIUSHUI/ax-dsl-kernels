# MiniMax-H3：在 AX8860 上运行四步 FL2VA 推理

本文以**单张首帧、1344×768、目标 5 秒、四步 turbo LoRA** 为例。第 1～3 节在开发主机执行，最后两节在目标板执行。每个环境都从本仓库根目录开始；示例把下载文件和生成物放在 `out/h3/` 下，不需要仓库外的请求脚本、配置文件或测试图片。

## 板端 host 内存占用与 CMM 峰值

**Host 和 CMM 的最低可运行容量均未测定。** 本地 AX8860 默认将权重直读到 CMM。Host 占用按整板 `MemTotal − MemAvailable` 统计，CMM 占用取驱动报告的整板已用量。两者是独立的内存池；采样峰值既不是模型独占内存，也不是部署容量下限。

下表是本文默认配置（DiT 权重常驻 CMM）完成一次首帧请求并导出音视频时的整板实测值。

| 内存池                          | 本次板测总量 | 整板占用峰值 |
| ------------------------------- | ------------ | ------------ |
| Host（Linux 可见的 `MemTotal`） | 27.40 GiB    | 4.40 GiB     |
| CMM                             | 100 GiB      | 57.50 GiB    |

## 1. 下载权重并准备板端文件

| 组件                      | 来源和文件                                                                                   | 在这条链路中的用途                                                                                                                                                                                                        |
| ------------------------- | -------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 流水线及音频编码器        | Hugging Face `MiniMaxAI/MiniMax-H3`，`FL2VA/` 分区；音频权重是 `audio_vae/model.safetensors` | 提供 `model_index.json`、各组件配置、tokenizer、processor 和音频 AIR 编译源。保留发布目录结构；用 FP8 payload 推理不等于可以删除加载器要枚举的文件。                                                                      |
| DiT                       | `Comfy-Org/MiniMax-H3`：`diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors`    | 打包 FP8 基础权重及共享权重；无需另外下载一个 BF16 DiT 用来打包。                                                                                                                                                         |
| 四步 LoRA                 | 同上：`loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors`                 | 与上述 DiT 成对打包；服务不要再用 `--lora-path` 重复加载。                                                                                                                                                                |
| Qwen3-VL 文本和视觉编码器 | 同上：`text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`                           | 同一文件含 LLM 和 ViT。服务读取折叠过 AWQ `pre_quant_scale` 的副本。Refiner 的权重来自 DiT 的 `shared.pt`，无需单独下载。                                                                                                 |
| 视频关键帧编码器          | 同上：`vae/minimax_h3_video_vae_fp16.safetensors`                                            | 视频 AIR 编译源，含脚本读取的 latent 统计元数据。                                                                                                                                                                         |
| 音频解码器                | 同上：`vae/minimax_h3_audio_vae_fp32.safetensors`                                            | BigVGAN 直接读取已合并 weight norm 的权重；与音频 AIR 的源文件分开指定。                                                                                                                                                  |
| Sol 视频解码器            | 同上：`vae/minimax_h3_sol_vae_fp16.safetensors`                                              | 用 `tools/minimax_h3/quantize_sol_vae_mxfp8.py` 做仅权重 MXFP8 离线量化，生成 `minimax_h3_sol_vae_mxfp8.safetensors`（与 `tools/minimax_h3/decoders_manifest.json` 中 `video_vae_decoder_sol.sha256_mxfp8` 逐字节一致）。 |

在有 AXERA 开发环境和 Hugging Face CLI（`hf`）的主机执行。完整 `FL2VA` 分区较大，若已有同版本完整分区，可复用，无需下载 `Ref2VA`。下面只把板端会用到的文件放入 `deploy/`；下载的原始 Comfy 权重保存在 `sources/`。

```bash
source script/npu_dev
export H3="$PWD/out/h3" T=tools/minimax_h3
export DEP="$H3/deploy" SRC="$H3/sources/comfy"
export BUNDLE="$DEP/release/FL2VA" CACHE="$DEP/cache" AIR="$DEP/air"
export PAYLOAD="$DEP/dit_fp8block_4step_bypass"
mkdir -p "$SRC" "$CACHE" "$AIR" "$DEP/weights"

hf download MiniMaxAI/MiniMax-H3 --include 'FL2VA/*' --local-dir "$DEP/release"
hf download Comfy-Org/MiniMax-H3 --local-dir "$SRC" \
  diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors \
  loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors \
  text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
  vae/minimax_h3_video_vae_fp16.safetensors vae/minimax_h3_audio_vae_fp32.safetensors \
  vae/minimax_h3_sol_vae_fp16.safetensors
```

在主机完成 Sol 视频解码器 MXFP8 量化、DiT 打包和 TE AWQ `pre_quant_scale` 折叠，并校验关键产物。

```bash
set -e
export SOL="$DEP/weights/minimax_h3_sol_vae_mxfp8.safetensors"
python "$T/quantize_sol_vae_mxfp8.py" \
  --input "$SRC/vae/minimax_h3_sol_vae_fp16.safetensors" --output "$SOL"
printf '%s  %s\n' 766e7d46b374c371725146b550004fe0e1ceb35b660d8cb8b5db962988448dcf "$SOL" | sha256sum -c -
test -s "$BUNDLE/model_index.json" && test -s "$BUNDLE/audio_vae/model.safetensors"

export H3_PACK_CKPT="$SRC/diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors"
export H3_PACK_LORA="$SRC/loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
export H3_PACK_OUT="$PAYLOAD"
python "$T/pack_dit_fp8block_4step_bypass.py"
test -s "$PAYLOAD/meta.json" && test -s "$PAYLOAD/shared.pt"
for i in {0..49}; do test -s "$PAYLOAD/blocks/block$i.pt"; done

# requant 会原位改写。每次只在全新的副本上执行一次，成功后才替换部署文件。
cp --reflink=auto "$SRC/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors" "$DEP/weights/te.tmp"
python "$T/requant_te_nvfp4_pqs.py" --ckpt "$DEP/weights/te.tmp"
mv "$DEP/weights/te.tmp" "$DEP/weights/te_pqs.safetensors"
cp --reflink=auto "$SRC/vae/minimax_h3_audio_vae_fp32.safetensors" "$DEP/weights/"
```

### 各模块实际使用的权重精度

下表对照同一四步 FL2VA 配置。**ComfyUI 列是参考检查点中的权重类型，板端列是实际部署的权重类型**，不是所有算子的计算精度。精度对照不要求把仅供 GPU 参考的权重部署到板上。CMM 直读和 DiT 逐层 offload 改变加载方式或驻留位置，不改变量化格式。

| 模块                      | ComfyUI 参考权重                                                | 板端实际权重及关键例外                                                                                                                                                         |
| ------------------------- | --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| TE 视觉塔（ViT）          | BF16                                                            | `vit.st`：patch、注意力、MLP 和 merger 投影为 BF16；归一化参数为 FP32。TE 文件名中的 NVFP4 不指视觉塔。                                                                        |
| TE 语言模型（Qwen3-VL）   | 主投影 NVFP4-AWQ；词嵌入 INT8                                   | `te-0.st` 至 `te-49.st`：主投影为 NVFP4 E2M1，配每 16 个输入通道的 E4M3 系数和 FP32 全局系数；词嵌入用 INT8 加每行 FP32 系数查表。层归一化权重为 BF16，Q/K 归一化权重为 FP32。 |
| 视频 VAE 编码（首帧）     | FP16                                                            | `video_enc_tile256_npu4.axmodel`（AIR）：卷积权重 BF16，归一化参数 FP32；卷积以 FP32 累加。                                                                                    |
| 音频 VAE 编码             | FP32                                                            | `audio_vae_encoder_npu1.axmodel`（AIR）：常规卷积和线性投影为 BF16，首层单通道卷积和归一化参数为 FP32。波形输入和 latent 输出是 FP32，不代表所有权重为 FP32。                  |
| 文本条件 Refiner          | DiT 检查点中的 BF16 权重                                        | `refiner.st`：条件投影、两层注意力和 MLP 投影、归一化均为 BF16。这部分在去噪前执行，不属于 NVFP4 语言模型。                                                                    |
| DiT 输入投影              | 音视频 patch 投影 FP32                                          | `shared.pt`：板端 packed embedding 使用 BF16 音视频投影。                                                                                                                      |
| DiT 主干（50 个块）       | QKV、注意力输出、MLP 两个投影为 FP8 E4M3，每张量缩放系数为 FP32 | `blocks/block*.pt` 保留原始 E4M3 码；缩放系数转为 BF16 并按内核布局展开。归一化权重为 BF16。此格式不同于 Sol 的 MXFP8。                                                        |
| DiT 主干的四步 Turbo LoRA | 低秩 A/B 矩阵 BF16，强度 1                                      | A/B 以 BF16 独立计算，结果加到基础投影输出；不合并进 FP8 权重，也不需要另传 `--lora-path`。                                                                                    |
| DiT 时间步调制（AdaLN）   | 低秩投影 FP16；时间步表 FP32                                    | 固定调度在预编译主机用 FP32 计算。板端按步直读 CMM：时间嵌入和各 block 调制结果以 BF16 存储，NPU final 调制也预存为 BF16，另保留 FP32 供 Host final 使用。                     |
| DiT 输出层（final）       | 音视频输出投影 FP32，归一化 BF16                                | 流式 final 的音视频输出投影和归一化权重均为 BF16，不使用主干的 FP8 格式。                                                                                                      |
| 视频 VAE 解码（Sol）      | FP16                                                            | `video-mxfp8.st`：注意力与前馈主投影为 MXFP8（E4M3 码，每 32 个输入通道共享 E8M0 系数）；输入、输出等小投影保留 FP16，归一化和残差缩放参数为 FP32。                            |
| 音频 VAE 解码（BigVGAN）  | FP32                                                            | `audio-bf16.st`：输入投影、卷积和转置卷积为 BF16，Snake 激活参数为 FP32。                                                                                                      |

本文的首帧请求没有参考音频：服务加载音频 AIR 编码器，但不执行编码；音频解码器仍会生成音轨。验收音频编码器精度时，需另给相同的参考波形，例如 5 秒、32 kHz 双声道输入。初始噪声、采样器更新和 MP4 封装没有独立学习权重。

## 2. 在主机预编译并生成 CMM 直读包

继续使用上一步的 shell。主机和板端须使用相同版本的代码、兼容的 AXERA 工具链及运行时。先将 DSL 图预编译到 `$CACHE`，再将两个 AIR 编码器编译到 `$AIR`，最后生成 `$DEP/cmm-weights`。前两步生成可执行模型；最后一步在 CPU 上整理权重，不编译图，但默认的板端 CMM 直读需要这套产物。

```bash
export RUN_MODE=BRUN TORCH_DEVICE_BACKEND_AUTOLOAD=0
export TE_SYNTH_CKPT="$H3/te_llm_synth_layer0.safetensors"
export PYTHONPATH="$PWD/sgl-kernel-axera/python:$PWD/ax-kernels:$PWD/axnn:$PWD/torch_axera/third_party${PYTHONPATH:+:$PYTHONPATH}"
export SGLANG_AXERA_DIT_EMBED_TEXT_CAP=4096

python "$T/compile_qwen_vit_host.py" "$CACHE"
python "$T/compile_te_llm_host.py" "$CACHE" --max-seq-len 8192
python "$T/compile_te_refiner_host.py" "$CACHE" "$PAYLOAD/shared.pt" --max-tokens 2560
python "$T/compile_te_refiner_host.py" "$CACHE" "$PAYLOAD/shared.pt" --max-tokens 2560 --audit-only
python "$T/compile_dit_fp8block_host.py" --cache "$CACHE" --lora --stream
python "$T/prepare_dit_adaln.py" --payload "$PAYLOAD" --steps 4 --video-shift 12 --audio-shift 3
test "$(cat "$PAYLOAD/adaln-5s/READY")" = 2

python "$T/compile_sol_vae_host.py" --cache "$CACHE" --weights "$SOL" \
  --weight-dtype mxfp8 --shape 37 48 84
python "$T/compile_audio_vae_host.py" --cache "$CACHE" \
  --checkpoint "$DEP/weights/minimax_h3_audio_vae_fp32.safetensors" --weight-dtype bf16 --steps 200 400 600
```

**哪些变化可以复用同一组缓存？**

这里预设 5 秒、4 步。主机将相应的文生音视频和首帧参考调度预计算到 `adaln-5s/`；它是权重数据，不是新 AXModel。打包时保留该目录，与源 DiT payload 成套部署。板端按实际 FP32 时间槽（含参考帧的默认条件时间 0.999）选择每步文件，直读 CMM，不在服务进程保留 50 层的低秩 AdaLN 矩阵。时长本身不是查找键；相同调度下改变时长不必重算 AdaLN，但仍须匹配其余模型的形状。若改变步数、音视频 shift 或参考条件，请重新生成匹配的表；缺失时间槽会报错，不会静默误用。没有部署 `adaln-5s/` 的 payload 仍走运行时计算。已存在的输出目录不会被覆盖。默认 CMM 模式也直接加载全部 DiT block Norm 和 final Norm；逐层 offload 不会把这些 Norm 再复制到 CPU 缓冲区。

| 模块                        | 示例的容量或形状                                                                                  | 换输入时的处理                                                                                                                                                                                                                                                                   |
| --------------------------- | ------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| TE LLM                      | 最大上下文 8192，256 行一块做 prefill                                                             | 有效长度和末块行数在运行时提供。不要为每个 prompt 预编译一个 prefill 图。                                                                                                                                                                                                        |
| TE Refiner                  | `--max-tokens 2560`，默认即 2560                                                                  | 1～2560 行复用同一组 **5 个**图（每种 kernel 一个，不是整个 Refiner 只有一个图）。板测出现过 1935、1938、2355 行；2560 覆盖这些输入且不用按 8192 分配 K/V。`--audit-only` 检查 key 和文件，不是精度测试。若改上限，须同步修改 serving 调用的容量并在主机重编；仅改编译命令不够。 |
| DiT attention / final layer | `--stream`，512 行一块；attention 每段最多 `100 × 512 = 51200` 行                                 | 有效总长度和尾块由运行时控制。两者均使用 streaming；`--lora` 生成本 payload 所需变体。保持媒体布局和 AdaLN 槽数不变时，改 prompt 不需要重编这两部分。                                                                                                                            |
| DiT embedding / ViT         | embedding 文本容量 4096；本例关键帧/音频/视频分别为 1008/414/37296 行                             | embedding 的同一对图覆盖该媒体布局下不同文本长度。更换首尾帧数量、画幅或时长，要核对 embedding 的 `--kf-rows`、`--aud-rows`、`--vid-rows` 和 ViT 的图像网格；不是整条流水线任意形状都通用。                                                                                      |
| VAE 解码                    | 视频 `--shape T H W` 是 **latent** 尺寸，本例 `[37,48,84]`，不是像素或输出帧数；音频按 200 步切块 | 新视频 latent 几何应在主机补齐 Sol 缓存。音频的 200/400/600 是预编译用例，覆盖带左右上下文的块，不是只接受这三种输出长度。                                                                                                                                                       |

**编译两路 AIR 编码器。** 视频脚本接受权重**文件**（`--checkpoint`）；音频脚本接受含 `audio_vae/` 的**父目录**（`--model-dir`）。官方文件名为 `model.safetensors`，脚本读取 `diffusion_pytorch_model.safetensors`，故在构建目录建立别名，不修改下载件。

音频构建时必须传 `--audio`：不传时脚本生成单声道输入，与板测模型不符。下面的 5 秒、32 kHz 双声道静音样本仅用于确定输入形状：左右声道分别作为一个 batch 项，输入 `[2, 1, 160000]`，输出 `[2, 32, 200]`。它不是权重，也不是精度基准。

```bash
mkdir -p "$H3/air-input/audio_vae"
ln -sfn "$BUNDLE/audio_vae/config.json" "$H3/air-input/audio_vae/config.json"
ln -sfn "$BUNDLE/audio_vae/model.safetensors" "$H3/air-input/audio_vae/diffusion_pytorch_model.safetensors"
ffmpeg -nostdin -hide_banner -loglevel error -y -f lavfi \
  -i 'anullsrc=r=32000:cl=stereo' -t 5 -c:a pcm_s16le "$H3/air-input/stereo-5s.wav"
python "$T/air/audio_vae_encoder_build.py" --model-dir "$H3/air-input" \
  --audio "$H3/air-input/stereo-5s.wav" \
  --chip-type AX8860 --npu-mode NPU1 --dtype bf16 --audio-steps 200 \
  --simulator --compile-only --dump-axmodel "$AIR/audio_vae_encoder_npu1.axmodel"
python "$T/air/video_vae_encoder_build.py" --checkpoint "$SRC/vae/minimax_h3_video_vae_fp16.safetensors" \
  --chip-type AX8860 --npu-mode NPU4 --tile-size 256 \
  --simulator --compile-only --dump-axmodel "$AIR/video_enc_tile256_npu4.axmodel"
```

### 生成并检查 CMM 直读包（默认板端路径必需）

直读包里放的是按板端内核要求排好布局的权重，加载时可以把这些权重直接读进 CMM，不必先在 Host 内存里构造一份完整副本。  
在主机使用第 1 节已折叠 AWQ 系数的 TE 副本、DiT 的 `shared.pt`、两个解码器权重，以及刚编译的两个 AIR 模型。输出目录必须不存在；脚本成功后才写入内容为 `1` 的 `READY`。若上次打包失败，改用新的输出目录，不要手工补 `READY`。

```bash
(
set -e
PYTHONPATH="$PWD/sglang_axera/python:$PYTHONPATH" python "$T/prepare_cmm_weights.py" \
  --output "$DEP/cmm-weights" --te "$DEP/weights/te_pqs.safetensors" \
  --refiner "$PAYLOAD/shared.pt" --audio "$DEP/weights/minimax_h3_audio_vae_fp32.safetensors" \
  --video "$SOL" --audio-air "$AIR/audio_vae_encoder_npu1.axmodel" \
  --video-air "$AIR/video_enc_tile256_npu4.axmodel"
pack="$DEP/cmm-weights"
test "$(cat "$pack/READY")" = 1
for i in {0..49}; do test -s "$pack/te-$i.st"; done
for file in vit.st refiner.st audio-bf16.st video-mxfp8.st audio-air.json video-air.json; do
  test -s "$pack/$file"
done
)
```

`.st` 文件保存 TE 各层、ViT、Refiner 和两个解码器按板端内核布局整理的权重。`audio-air.json` 和 `video-air.json` 只记录对应 AIR 模型的大小及输入输出规格，不能代替 `$AIR` 中的 `.axmodel`。DiT 主干直接读取 `$PAYLOAD/blocks/block*.pt`，不在 `cmm-weights/` 里另存一份；部署时必须保留完整的 `$PAYLOAD`。

只改变 prompt 或 seed 不需要重新打包；能否复用 DSL 图仍按本节的容量和形状表判断。若替换打包命令的任一输入（包括 AIR 模型），或更改权重布局，应重新生成匹配的直读包。已有同版本、同输入的完整直读包可以直接部署，不必重复运行打包命令。

## 3. 部署到目标板

按上述布局，`cmm-weights/` 与 DiT payload 位于 `$DEP` 下的同一级。将直读包、完整 DiT payload、两个 AIR 模型、DSL 缓存及其余部署文件一起生成相对路径的 SHA-256 清单，再整体同步。下面假设板端有同版本仓库及可用的 AArch64 `.venv`、AXCL 驱动和兼容的运行库。在开发主机设置 `BOARD_SSH` 为目标板的 SSH 别名或 `用户名@主机名`，设置 `BOARD_REPO` 为**板端**仓库根目录的绝对路径。请使用有写权限的账号和新的部署目录，不要覆盖其他进程正在用的制品。

```bash
(cd "$DEP" && find . -type f ! -path '*/.cache/*' ! -name SHA256SUMS -print0 \
  | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS)
: "${BOARD_SSH:?请先设置目标板 SSH 别名或 用户名@主机名}"
: "${BOARD_REPO:?请先设置板端仓库的绝对路径}"
ssh "$BOARD_SSH" "mkdir -p '$BOARD_REPO/out/h3/deploy'"
rsync -a --info=progress2 --exclude='.cache/' "$DEP/" "${BOARD_SSH}:$BOARD_REPO/out/h3/deploy/"
```

## 4. 板端启动：只加载主机产物

用 `ssh "$BOARD_SSH"` 登录目标板后，在板端仓库根目录执行。**不要沿用开发主机的 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`**。以下示例只监听本机；请选用空闲端口，并在板端另一个终端发请求。

```bash
set -e
source .venv/bin/activate
unset TORCH_DEVICE_BACKEND_AUTOLOAD
export PYTHONPATH="$PWD/sglang_axera/python:$PWD/sgl-kernel-axera/python:$PWD/ax-kernels:$PWD/axnn:$PWD/torch_axera/third_party${PYTHONPATH:+:$PYTHONPATH}"
export DEP="$PWD/out/h3/deploy"
(cd "$DEP" && sha256sum -c --quiet SHA256SUMS)
export RUN_MODE=BRUN H3_ALLOW_BOARD_COMPILE=0 H3_DEBUG_MISS=1
export MINIMAX_H3_BRUN_CACHE="$DEP/cache"
export SGLANG_AXERA_H3_TE=1 SGLANG_AXERA_H3_TE_CKPT="$DEP/weights/te_pqs.safetensors"
export SGLANG_AXERA_DIT_FP8BLOCK="$DEP/dit_fp8block_4step_bypass"
export SGLANG_AXERA_H3_REFINER=1 SGLANG_AXERA_H3_SHARED_PT="$SGLANG_AXERA_DIT_FP8BLOCK/shared.pt"
export SGLANG_AXERA_DIT_ATTN_IMPL=dense_stream SGLANG_AXERA_DIT_FINAL_LAYER=stream
export SGLANG_AXERA_DIT_EMBED_TEXT_CAP=4096
export SGLANG_AXERA_H3_AUDIO_VAE="$DEP/air/audio_vae_encoder_npu1.axmodel"
export SGLANG_AXERA_H3_VIDEO_VAE="$DEP/air/video_enc_tile256_npu4.axmodel"
export SGLANG_AXERA_H3_AUDIO_DECODER="$DEP/weights/minimax_h3_audio_vae_fp32.safetensors"
export SGLANG_AXERA_H3_AUDIO_DECODER_DTYPE=bf16
export SGLANG_AXERA_H3_VIDEO_DECODER="$DEP/weights/minimax_h3_sol_vae_mxfp8.safetensors"
export SGLANG_AXERA_H3_VIDEO_DECODER_DTYPE=mxfp8
export PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:256

python -m sglang.multimodal_gen.runtime.launch_server \
  --model-path "$DEP/release/FL2VA" \
  --host 127.0.0.1 --port 30010 \
  --dit-layerwise-offload false --dit-cpu-offload false
```

- `--model-path` 直接指向含 `model_index.json` 的本地 `FL2VA/` 目录。这里已经选好分区，不再传 `--model-variant`。`--host`、`--port` 指定监听地址和端口；若换端口，请求端也要改。
- 本地板卡按上述布局默认直读；日志可查 `H3 CMM direct:`。已有直读包在别处时，设置 `H3_CMM_WEIGHT_DIR` 指向含 `READY` 的目录；显式设置 `H3_CMM_DIRECT=0` 才切回主机中转。直读包缺失不会自动回退。
- DiT 逐层 offload 默认关闭；示例显式设置 `--dit-layerwise-offload false --dit-cpu-offload false`，使 DiT 权重常驻 CMM。若 CMM 空间有限，可改用 `--dit-layerwise-offload true`：非驻留层会在每个去噪步按需从文件直读到 CMM，可降低 CMM 占用，但可能增加延时。这个参数不控制 CMM 直读。
- **禁止板端编译的是环境变量 `H3_ALLOW_BOARD_COMPILE=0`，不是 CLI 参数。** `RUN_MODE=BRUN` 指定运行模式；`H3_DEBUG_MISS=1` 辅助记录缺失的 kernel/key。遇到 `BOARD-SIDE COMPILE FORBIDDEN`，保留日志，根据 kernel 回主机补编，重新部署；不要放开板端编译。
- 确认加载路径：日志应显示 DiT 从 FP8 payload 加载且未读 BF16 checkpoint、final 预热为 `impl=stream`、音频 `audio encoder axmodel loaded`。视频 AIR 不单独打印文件名；`VAE: skipping native weight load for video_vae` 在本版本要求**视频 AIR 编码器和 Sol 解码器均已启用**，对应 `sglang_axera/python/sglang/multimodal_gen/runtime/models/vaes/minimax_h3.py` 的判断。

## 5. 发起请求并验收

在板端第二个终端、同一仓库根目录执行。示例直接使用仓库中的猫图片，显式选择 16:9，避免测试图片的原始长宽比改变目标画幅。它用于验证接口，不是原板测输入的像素精度基准。

```bash
set -euo pipefail
API=http://127.0.0.1:30010/v1/videos
FRAME="$PWD/sglang_axera/examples/frontend_language/quick_start/images/cat.jpeg"
test -r "$FRAME"
URI=$(python3 -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).as_uri())' "$FRAME")
JOB=$(jq -n --arg uri "$URI" '{task:"fl2va",prompt:"镜头缓缓推近，猫抬头看向镜头。",
  conditions:[{type:"image",role:"keyframe",frame_index:0,uri:$uri}],
  target:{short_edge:768,aspect_ratio:"16:9",duration_seconds:5},
  seconds:5,num_outputs_per_prompt:1,num_inference_steps:4,guidance_scale:1.0,seed:0}' \
  | curl -fsS -H 'Content-Type: application/json' --data-binary @- "$API" | jq -er '.id')
while :; do
  RESULT=$(curl -fsS "$API/$JOB")
  case $(jq -er '.status' <<<"$RESULT") in
    completed) break ;;
    failed|cancelled|canceled) printf '%s\n' "$RESULT" >&2; exit 1 ;;
  esac
  sleep 5
done
curl -fSL "$API/$JOB/content" -o "out/h3/$JOB.mp4"
ffprobe -v error -show_entries stream=codec_type,codec_name,width,height,sample_rate -of compact "out/h3/$JOB.mp4"
```

`prompt` 是文本，`seed` 用于复现；`frame_index` 为 `0` 表示首帧、`-1` 表示尾帧，首尾两帧须按 `[0,-1]` 顺序提供。`target.short_edge`、`aspect_ratio`、`duration_seconds` 决定画布与时长；若同时给 `seconds`，保持一致。`num_inference_steps:4` 与本文 turbo 权重配套，`guidance_scale:1.0` 为本例引导系数。不要把请求字段加到启动命令。更改输入后，先按第 2 节判断哪些缓存仍适用。

**验收分三项：** 请求返回 `completed`，且 `ffprobe` 读到视频和音频流，才算导出成功。要验收精度，需固定图像、prompt、seed 和权重，单独与对应参考输出比较。要审计是否发生板端重编译，保持禁编译开关，并比较推理前后缓存清单（在无其他写入者的专用缓存目录执行）：

```bash
cache_manifest() { (cd "$PWD/out/h3/deploy/cache" && find . -name '*.compiled.axmodel' -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum); }
cache_manifest > out/h3/cache.before     # 启动服务、发请求前执行
# 请求结束后，在同一 shell 执行：
cache_manifest > out/h3/cache.after
diff -u out/h3/cache.before out/h3/cache.after
```

已知验证边界：`tools/minimax_h3/te_refiner.md` 记录了在 2560 容量上复用同组缓存的板测。1938 行与 GPU 对比平均余弦为 0.999900，热运行中位数 172.8 ms；其他所测长度检查了输出形状、有限值和缓存复用，未逐一与 GPU 比精度。该文记录的四步回放在解码后、输出校验时发生 Linux OOM，没有导出 MP4；这与缓存未命中是两个不同的问题。
