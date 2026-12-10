"""LTX-2.5 AudioVAE Encoder AX8860 DSL kernels and host Mel-spectrogram interface.

Implements Model 5 of the Sol-H3-Spark Stage 2 delta stack matching
``ltx_core.model.audio_vae.audio_vae.AudioEncoder``:

* ``ltx_audio_vae_attn_kernel``: 4-core Q-row-sharded single-head online-softmax
  self-attention (``ax.dsl.range`` over Q and KV tiles + static tails) for
  ``AttnBlock`` in mid/down blocks;
* ``ltx_audio_vae_finalize_norm_kernel``: 4-core ``double_z`` mean slice +
  ``(c, f)`` patchify + ``PerChannelStatistics.normalize``;
* 2D causal/symmetric convolutions lowered cleanly onto M0 ``run_conv3d_ndhwc``
  with ``D = 1`` (exact ``CausalityAxis`` asymmetric zero padding for both
  ``CausalConv2d`` and ``Downsample``);
* ``waveform_to_log_mel``: host STFT/Mel frontend matching ``AudioProcessor``
  (configurable ``sample_rate``, ``n_fft``, ``mel_hop_length``, ``mel_bins``).

All learned weights, biases, and normalization statistics are runtime ABI
inputs.  The DSL builders use ``assert`` for shape invariants, so tracing must
run with assertions enabled (never ``python -O``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Sequence

import torch

import axnn.dsl as ax

from .common import _require_bf16
from .conv3d_common import run_conv3d_ndhwc
from .conv3d_common import run_pointwise_conv3d_ndhwc
from .h3_upscaler import run_h3_upscaler_residual_add
from .ltx_dit.common import _ltx_range_indices
from .ltx_dit.common import _ltx_scalar_i32
from .norm3d_common import _check_same_device
from .norm3d_common import _row_shard
from .norm3d_common import _uniform_range_split
from .norm3d_common import run_groupnorm_ndhwc
from .norm3d_common import run_pixelnorm_ndhwc
from .runtime import ensure_brun_session

AUDIO_VAE_NORM_EPS = 1e-6
AUDIO_ATTN_Q_TILE = 32
AUDIO_ATTN_KV_TILE = 32
AUDIO_ONLINE_MAX_FLOOR = -1e30


def _causal_conv2d_padding_3d(causality_axis: str, kernel_size: int = 3) -> tuple[int, int, int, int, int, int]:
    """Return 3D ``(pf, pb, pt, pbot, pl, pr)`` matching ``CausalConv2d``."""
    pad = kernel_size - 1
    if causality_axis == "none":
        return (0, 0, pad // 2, pad - pad // 2, pad // 2, pad - pad // 2)
    if causality_axis in ("width", "width-compatibility"):
        return (0, 0, pad // 2, pad - pad // 2, pad, 0)
    if causality_axis == "height":
        return (0, 0, pad, 0, pad // 2, pad - pad // 2)
    raise ValueError(f"unsupported causality_axis: {causality_axis!r}")


def _downsample_2d_padding_3d(causality_axis: str) -> tuple[int, int, int, int, int, int]:
    """Return 3D ``(pf, pb, pt, pbot, pl, pr)`` matching ``audio_vae.downsample.Downsample``."""
    if causality_axis == "none":
        return (0, 0, 0, 1, 0, 1)
    if causality_axis == "width":
        return (0, 0, 0, 1, 2, 0)
    if causality_axis == "height":
        return (0, 0, 2, 0, 0, 1)
    if causality_axis == "width-compatibility":
        return (0, 0, 0, 1, 1, 0)
    raise ValueError(f"unsupported causality_axis: {causality_axis!r}")


def _conv2d_weight_to_3d(weight: torch.Tensor) -> torch.Tensor:
    if weight.ndim == 5:
        return weight.contiguous()
    if weight.ndim == 4:
        return weight.unsqueeze(2).contiguous()
    raise ValueError(f"expected rank-4 or rank-5 conv weight, got {tuple(weight.shape)}")


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_AUDIO_ATTN_DUMP_PATH", "/tmp/minimax_h3_audio_attn"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_audio_vae_attn_kernel(q, k, v, output, q_tile, kv_tile):
    """4-core Q-row-sharded single-head online-softmax attention for AudioVAE ``AttnBlock``.

    ``q, k, v, output`` have shape ``[N, C]`` BF16 (``N = H * W``).  4 cores
    shard ``N`` query rows disjointly using ``ax.dsl.range`` + static tails.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(q.shape) == 2 and q.shape == k.shape and q.shape == v.shape and q.shape == output.shape
    assert q.dtype == ax.bf16 and k.dtype == ax.bf16 and v.dtype == ax.bf16 and output.dtype == ax.bf16
    tokens, channels = q.shape
    row_start, local_rows = _row_shard(tokens, core_id, core_num)
    if local_rows == 0:
        return output

    inv_sqrt_c = ax.dsl.full((1,), dtype=ax.bf16, fill_value=float(channels**-0.5))
    k_full_tiles, k_tail = divmod(tokens, kv_tile)

    def _merge_kv(q_scaled, k_tile, v_tile, running_max, running_sum, acc):
        scores = ax.dsl.matmul(q_scaled, k_tile, transposed=True, output_dtype=ax.fp32)
        tile_max = ax.dsl.max(scores, dim=-1, keepdim=True)
        new_max = ax.dsl.maximum(running_max, tile_max, output_dtype=ax.fp32)
        old_scale = ax.dsl.exp(ax.dsl.sub(running_max, new_max, output_dtype=ax.fp32), output_dtype=ax.fp32)
        probs_f = ax.dsl.exp(ax.dsl.sub(scores, new_max, output_dtype=ax.fp32), output_dtype=ax.fp32)
        tile_sum = ax.dsl.sum(probs_f, dim=-1, keepdim=True, output_dtype=ax.fp32)
        ax.dsl.add(
            ax.dsl.mul(running_sum, old_scale, output_dtype=ax.fp32), tile_sum, output_dtype=ax.fp32, r=running_sum
        )
        pv = ax.dsl.matmul(ax.dsl.cast(probs_f, dtype=ax.bf16), v_tile, transposed=False, output_dtype=ax.fp32)
        ax.dsl.add(ax.dsl.mul(acc, old_scale, output_dtype=ax.fp32), pv, output_dtype=ax.fp32, r=acc)
        ax.dsl.move(new_max, r=running_max)
        return running_max, running_sum, acc

    def _attend_rows(q_raw, qt: int, prefix: str):
        q_scaled = ax.dsl.mul(q_raw, inv_sqrt_c, output_dtype=ax.bf16)
        running_max = ax.dsl.full((qt, 1), dtype=ax.fp32, fill_value=AUDIO_ONLINE_MAX_FLOOR)
        running_sum = ax.dsl.zeros((qt, 1), dtype=ax.fp32)
        acc = ax.dsl.zeros((qt, channels), dtype=ax.fp32)

        if k_full_tiles > 0:
            k_idx = _ltx_scalar_i32(0, f"{prefix}_ki")
            k_start = _ltx_scalar_i32(0, f"{prefix}_ks")
            k_stop = _ltx_scalar_i32(k_full_tiles, f"{prefix}_ke")
            k_step = _ltx_scalar_i32(1, f"{prefix}_kst")

            def kv_body(kt_i, running_max, running_sum, acc):
                k_rows = _ltx_range_indices(kt_i, start_offset=0, tile_size=kv_tile, prefix=f"{prefix}_kv")
                k_t = ax.dsl.index_select(k, k_rows, dim=0)
                v_t = ax.dsl.index_select(v, k_rows, dim=0)
                return _merge_kv(q_scaled, k_t, v_t, running_max, running_sum, acc)

            ax.dsl.range(k_idx, k_start, k_stop, k_step, kv_body, running_max, running_sum, acc)

        if k_tail > 0:
            k0 = k_full_tiles * kv_tile
            k1 = k0 + k_tail
            _merge_kv(q_scaled, ax.dsl.load(k[k0:k1, :]), ax.dsl.load(v[k0:k1, :]), running_max, running_sum, acc)

        return ax.dsl.div(acc, running_sum, output_dtype=ax.bf16)

    emit_q_range, q_full_tiles, q_tail = _uniform_range_split(tokens, local_rows, q_tile, core_num)
    if emit_q_range:
        q_idx = _ltx_scalar_i32(0, "aa_qi")
        q_start = _ltx_scalar_i32(0, "aa_qs")
        q_stop = _ltx_scalar_i32(q_full_tiles, "aa_qe")
        q_step = _ltx_scalar_i32(1, "aa_qst")

        def q_body(qt_i, output):
            q_rows = _ltx_range_indices(qt_i, start_offset=row_start, tile_size=q_tile, prefix="aa_q")
            out_t = _attend_rows(ax.dsl.index_select(q, q_rows, dim=0), q_tile, "aa_full")
            ax.dsl.select_scatter(out_t, q_rows, dim=0, r=output)
            return output

        ax.dsl.range(q_idx, q_start, q_stop, q_step, q_body, output)

    if q_tail > 0:
        r0 = row_start + q_full_tiles * q_tile
        r1 = r0 + q_tail
        out_t = _attend_rows(ax.dsl.load(q[r0:r1, :]), q_tail, "aa_tail")
        ax.dsl.store(out_t, r=output[r0:r1, :])
    return output


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_AUDIO_NORM_DUMP_PATH", "/tmp/minimax_h3_audio_norm"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_audio_vae_finalize_norm_kernel(x_nhwc, mean_cf, std_cf, output_nhwc, z_channels):
    """4-core ``double_z`` mean slice + ``(c, f)`` PerChannelStatistics normalization.

    Matches ``AudioEncoder._normalize_latents``: takes ``x_nhwc [1, T, F, C_out]``
    (where ``C_out == 2*z_channels`` or ``z_channels``), extracts ``[:z_channels]``,
    normalizes using ``mean_cf / std_cf [z_channels * F]`` in ``(c, f)`` layout,
    and writes ``output_nhwc [1, T, F, z_channels]`` BF16.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(x_nhwc.shape) == 4 and len(output_nhwc.shape) == 4
    n, t_frames, freq_bins, c_in = x_nhwc.shape
    assert n == 1 and c_in >= z_channels
    assert output_nhwc.shape == (1, t_frames, freq_bins, z_channels)
    assert mean_cf.shape == (z_channels * freq_bins,) and std_cf.shape == (z_channels * freq_bins,)

    # Load (c, f) stats and transpose to [1, F, Z] so normalization matches NHWC directly.
    mean_fz = ax.dsl.transpose(
        ax.dsl.cast(ax.dsl.load(mean_cf), dtype=ax.fp32).reshape(z_channels, freq_bins),
        perm=(1, 0),
    ).reshape(1, freq_bins, z_channels)
    std_fz = ax.dsl.transpose(
        ax.dsl.cast(ax.dsl.load(std_cf), dtype=ax.fp32).reshape(z_channels, freq_bins),
        perm=(1, 0),
    ).reshape(1, freq_bins, z_channels)
    inv_std_fz = ax.dsl.reciprocal(std_fz, output_dtype=ax.fp32)

    t_start, t_count = _row_shard(t_frames, core_id, core_num)
    if t_count == 0:
        return output_nhwc

    # Shard disjoint contiguous frame ranges per core and scatter along dim=0 so
    # all 4 cores write independent DDR slices without racing on output_nhwc.
    x_local = x_nhwc[0:1, t_start : t_start + t_count, :, :].reshape(t_count, freq_bins, c_in)
    out_local = output_nhwc[0:1, t_start : t_start + t_count, :, :].reshape(t_count, freq_bins, z_channels)
    t_idx = _ltx_scalar_i32(0, "afn_ti")
    t_s = _ltx_scalar_i32(0, "afn_ts")
    t_e = _ltx_scalar_i32(t_count, "afn_te")
    t_step = _ltx_scalar_i32(1, "afn_tst")

    def frame_body(ti, out_local):
        ti_u32 = ax.dsl.cast(ti, dtype=ax.uint32)
        tile = ax.dsl.index_select(x_local, ti_u32, dim=0)[:, :, :z_channels]  # [1, F, Z]
        tile_f = ax.dsl.cast(tile, dtype=ax.fp32)
        normed = ax.dsl.mul(ax.dsl.sub(tile_f, mean_fz, output_dtype=ax.fp32), inv_std_fz, output_dtype=ax.bf16)
        ax.dsl.select_scatter(normed, ti_u32, dim=0, r=out_local)
        return out_local

    ax.dsl.range(t_idx, t_s, t_e, t_step, frame_body, out_local)
    return output_nhwc


@dataclass
class LtxAudioResnetWeights:
    """Runtime BF16 weights for one 2D ``ResnetBlock`` in ``AudioEncoder``."""

    conv1_weight: torch.Tensor
    conv1_bias: torch.Tensor
    conv2_weight: torch.Tensor
    conv2_bias: torch.Tensor
    norm1_weight: Optional[torch.Tensor] = None
    norm1_bias: Optional[torch.Tensor] = None
    norm2_weight: Optional[torch.Tensor] = None
    norm2_bias: Optional[torch.Tensor] = None
    shortcut_weight: Optional[torch.Tensor] = None
    shortcut_bias: Optional[torch.Tensor] = None
    use_conv_shortcut: bool = False


@dataclass
class LtxAudioAttnWeights:
    """Runtime BF16 weights for one 2D ``AttnBlock`` in ``AudioEncoder``."""

    q_weight: torch.Tensor
    q_bias: torch.Tensor
    k_weight: torch.Tensor
    k_bias: torch.Tensor
    v_weight: torch.Tensor
    v_bias: torch.Tensor
    proj_out_weight: torch.Tensor
    proj_out_bias: torch.Tensor
    norm_weight: Optional[torch.Tensor] = None
    norm_bias: Optional[torch.Tensor] = None


@dataclass
class LtxAudioDownStageWeights:
    """Runtime BF16 weights for one resolution level of ``AudioEncoder.down``."""

    res_blocks: Sequence[LtxAudioResnetWeights]
    attn_blocks: Sequence[Optional[LtxAudioAttnWeights]]
    downsample_weight: Optional[torch.Tensor] = None
    downsample_bias: Optional[torch.Tensor] = None


def waveform_to_log_mel(
    waveform: torch.Tensor,
    sampling_rate: int,
    *,
    target_sample_rate: int = 16000,
    mel_bins: int = 64,
    mel_hop_length: int = 160,
    n_fft: int = 1024,
) -> torch.Tensor:
    """Host audio frontend matching ``ltx_core.model.audio_vae.ops.AudioProcessor``.

    Returns ``[B, C_audio, T_mel, mel_bins]`` log-mel spectrogram ready for
    conversion to ``NHWC`` BF16 input to ``run_ltx_audio_vae_encoder``.
    """
    import torchaudio

    wav = waveform
    if sampling_rate != target_sample_rate:
        wav = torchaudio.functional.resample(wav, sampling_rate, target_sample_rate).to(
            device=waveform.device, dtype=waveform.dtype
        )
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=target_sample_rate,
        n_fft=n_fft,
        win_length=n_fft,
        hop_length=mel_hop_length,
        f_min=0.0,
        f_max=target_sample_rate / 2.0,
        n_mels=mel_bins,
        window_fn=torch.hann_window,
        center=True,
        pad_mode="reflect",
        power=1.0,
        mel_scale="slaney",
        norm="slaney",
    ).to(device=wav.device)
    mel = torch.log(torch.clamp(mel_transform(wav.float()), min=1e-5))
    return mel.to(dtype=waveform.dtype).permute(0, 1, 3, 2).contiguous()


def _apply_audio_norm(
    x_ndhwc: torch.Tensor,
    *,
    norm_type: str,
    num_groups: int,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    apply_silu: bool,
    core_num: int,
) -> torch.Tensor:
    if norm_type == "pixel":
        return run_pixelnorm_ndhwc(x_ndhwc, eps=AUDIO_VAE_NORM_EPS, apply_silu=apply_silu, core_num=core_num)
    if norm_type == "group":
        if weight is None or bias is None:
            raise ValueError("group norm requires weight and bias")
        return run_groupnorm_ndhwc(
            x_ndhwc,
            weight,
            bias,
            num_groups=num_groups,
            eps=AUDIO_VAE_NORM_EPS,
            apply_silu=apply_silu,
            core_num=core_num,
        )
    raise ValueError(f"unsupported norm_type: {norm_type!r}")


def run_ltx_audio_resnet_block(
    x_ndhwc: torch.Tensor,
    weights: LtxAudioResnetWeights,
    *,
    causality_axis: str = "height",
    norm_type: str = "pixel",
    num_groups: int = 32,
    core_num: int = 4,
) -> torch.Tensor:
    """Execute one 2D AudioVAE ``ResnetBlock`` on ``[1, 1, H, W, C]`` BF16."""
    x_c = x_ndhwc.contiguous()
    pad3d = _causal_conv2d_padding_3d(causality_axis, kernel_size=3)
    in_ch = x_c.shape[-1]
    out_ch = weights.conv1_weight.shape[0]

    h = _apply_audio_norm(
        x_c,
        norm_type=norm_type,
        num_groups=num_groups,
        weight=weights.norm1_weight,
        bias=weights.norm1_bias,
        apply_silu=True,
        core_num=core_num,
    )
    h = run_conv3d_ndhwc(
        h,
        _conv2d_weight_to_3d(weights.conv1_weight),
        weights.conv1_bias,
        stride=(1, 1, 1),
        padding=pad3d,
        spatial_pad_mode="zeros",
        core_num=core_num,
    )
    h = _apply_audio_norm(
        h,
        norm_type=norm_type,
        num_groups=num_groups,
        weight=weights.norm2_weight,
        bias=weights.norm2_bias,
        apply_silu=True,
        core_num=core_num,
    )
    h = run_conv3d_ndhwc(
        h,
        _conv2d_weight_to_3d(weights.conv2_weight),
        weights.conv2_bias,
        stride=(1, 1, 1),
        padding=pad3d,
        spatial_pad_mode="zeros",
        core_num=core_num,
    )

    if in_ch != out_ch:
        if weights.shortcut_weight is None:
            raise ValueError("channel-changing AudioVAE ResnetBlock requires shortcut_weight")
        if weights.use_conv_shortcut:
            skip = run_conv3d_ndhwc(
                x_c,
                _conv2d_weight_to_3d(weights.shortcut_weight),
                weights.shortcut_bias,
                stride=(1, 1, 1),
                padding=pad3d,
                spatial_pad_mode="zeros",
                core_num=core_num,
            )
            return run_h3_upscaler_residual_add(skip, h, core_num=core_num)
        return run_pointwise_conv3d_ndhwc(
            x_c,
            _conv2d_weight_to_3d(weights.shortcut_weight),
            weights.shortcut_bias,
            residual=h,
            core_num=core_num,
        )
    return run_h3_upscaler_residual_add(x_c, h, core_num=core_num)


def run_ltx_audio_attn_block(
    x_ndhwc: torch.Tensor,
    weights: LtxAudioAttnWeights,
    *,
    norm_type: str = "pixel",
    num_groups: int = 32,
    core_num: int = 4,
    q_tile: int = AUDIO_ATTN_Q_TILE,
    kv_tile: int = AUDIO_ATTN_KV_TILE,
) -> torch.Tensor:
    """Execute one 2D AudioVAE ``AttnBlock`` on ``[1, 1, H, W, C]`` BF16."""
    x_c = x_ndhwc.contiguous()
    _, d, h_dim, w_dim, channels = x_c.shape
    assert d == 1
    tokens = h_dim * w_dim

    h = _apply_audio_norm(
        x_c,
        norm_type=norm_type,
        num_groups=num_groups,
        weight=weights.norm_weight,
        bias=weights.norm_bias,
        apply_silu=False,
        core_num=core_num,
    )
    q = run_pointwise_conv3d_ndhwc(h, _conv2d_weight_to_3d(weights.q_weight), weights.q_bias, core_num=core_num)
    k = run_pointwise_conv3d_ndhwc(h, _conv2d_weight_to_3d(weights.k_weight), weights.k_bias, core_num=core_num)
    v = run_pointwise_conv3d_ndhwc(h, _conv2d_weight_to_3d(weights.v_weight), weights.v_bias, core_num=core_num)

    attn_out = torch.empty((tokens, channels), dtype=torch.bfloat16, device=x_c.device)
    ensure_brun_session()
    ltx_audio_vae_attn_kernel[core_num](
        q.reshape(tokens, channels),
        k.reshape(tokens, channels),
        v.reshape(tokens, channels),
        attn_out,
        int(min(q_tile, tokens)),
        int(min(kv_tile, tokens)),
    )
    return run_pointwise_conv3d_ndhwc(
        attn_out.reshape(1, 1, h_dim, w_dim, channels),
        _conv2d_weight_to_3d(weights.proj_out_weight),
        weights.proj_out_bias,
        residual=x_c,
        core_num=core_num,
    )


def run_ltx_audio_vae_encoder(
    spec_nhwc: torch.Tensor,
    *,
    conv_in_weight: torch.Tensor,
    conv_in_bias: torch.Tensor,
    down_stages: Sequence[LtxAudioDownStageWeights],
    mid_block_1: LtxAudioResnetWeights,
    mid_attn_1: Optional[LtxAudioAttnWeights],
    mid_block_2: LtxAudioResnetWeights,
    norm_out_weight: Optional[torch.Tensor],
    norm_out_bias: Optional[torch.Tensor],
    conv_out_weight: torch.Tensor,
    conv_out_bias: torch.Tensor,
    mean_of_means: torch.Tensor,
    std_of_means: torch.Tensor,
    z_channels: int,
    causality_axis: str = "height",
    norm_type: str = "pixel",
    num_groups: int = 32,
    core_num: int = 4,
) -> torch.Tensor:
    """Execute full LTX-2.5 ``AudioEncoder`` on ``[1, T_mel, F_mel, C_in]`` BF16.

    Returns normalized audio latent ``[1, T_lat, F_lat, z_channels]`` BF16.
    """
    if spec_nhwc.ndim != 4 or spec_nhwc.shape[0] != 1 or spec_nhwc.dtype != torch.bfloat16:
        raise ValueError(f"spec_nhwc must be BF16 [1,T,F,C], got {tuple(spec_nhwc.shape)} {spec_nhwc.dtype}")
    h = spec_nhwc.contiguous().unsqueeze(1)  # [1, 1, T, F, C]
    pad3d = _causal_conv2d_padding_3d(causality_axis, kernel_size=3)
    ds_pad3d = _downsample_2d_padding_3d(causality_axis)

    h = run_conv3d_ndhwc(
        h,
        _conv2d_weight_to_3d(conv_in_weight),
        conv_in_bias,
        stride=(1, 1, 1),
        padding=pad3d,
        spatial_pad_mode="zeros",
        core_num=core_num,
    )

    for stage in down_stages:
        for res_w, attn_w in zip(stage.res_blocks, stage.attn_blocks, strict=True):
            h = run_ltx_audio_resnet_block(
                h,
                res_w,
                causality_axis=causality_axis,
                norm_type=norm_type,
                num_groups=num_groups,
                core_num=core_num,
            )
            if attn_w is not None:
                h = run_ltx_audio_attn_block(
                    h,
                    attn_w,
                    norm_type=norm_type,
                    num_groups=num_groups,
                    core_num=core_num,
                )
        if stage.downsample_weight is not None:
            h = run_conv3d_ndhwc(
                h,
                _conv2d_weight_to_3d(stage.downsample_weight),
                stage.downsample_bias,
                stride=(1, 2, 2),
                padding=ds_pad3d,
                spatial_pad_mode="zeros",
                core_num=core_num,
            )

    h = run_ltx_audio_resnet_block(
        h, mid_block_1, causality_axis=causality_axis, norm_type=norm_type, num_groups=num_groups, core_num=core_num
    )
    if mid_attn_1 is not None:
        h = run_ltx_audio_attn_block(h, mid_attn_1, norm_type=norm_type, num_groups=num_groups, core_num=core_num)
    h = run_ltx_audio_resnet_block(
        h, mid_block_2, causality_axis=causality_axis, norm_type=norm_type, num_groups=num_groups, core_num=core_num
    )

    h = _apply_audio_norm(
        h,
        norm_type=norm_type,
        num_groups=num_groups,
        weight=norm_out_weight,
        bias=norm_out_bias,
        apply_silu=True,
        core_num=core_num,
    )
    h = run_conv3d_ndhwc(
        h,
        _conv2d_weight_to_3d(conv_out_weight),
        conv_out_bias,
        stride=(1, 1, 1),
        padding=pad3d,
        spatial_pad_mode="zeros",
        core_num=core_num,
    )

    # Finalize: double_z mean slice + (c, f) PerChannelStatistics.normalize
    h_4d = h.squeeze(1).contiguous()  # [1, T_lat, F_lat, C_out]
    _, t_lat, f_lat, _ = h_4d.shape
    mean_c = mean_of_means.to(dtype=torch.bfloat16, device=h_4d.device).contiguous()
    std_c = std_of_means.to(dtype=torch.bfloat16, device=h_4d.device).contiguous()
    _require_bf16("mean_of_means", mean_c, (z_channels * f_lat,))
    _require_bf16("std_of_means", std_c, (z_channels * f_lat,))
    out = torch.empty((1, t_lat, f_lat, z_channels), dtype=torch.bfloat16, device=h_4d.device)
    _check_same_device(h_4d, mean_of_means=mean_c, std_of_means=std_c, output=out)
    ensure_brun_session()
    ltx_audio_vae_finalize_norm_kernel[core_num](h_4d, mean_c, std_c, out, int(z_channels))
    return out
