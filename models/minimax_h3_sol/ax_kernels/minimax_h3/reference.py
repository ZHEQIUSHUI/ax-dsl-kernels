"""Independent Torch references for MiniMax-H3 Sol-Attn.

The functions in this module implement the V1 kernel contract:

- batch 1;
- head dimension 128;
- non-causal attention;
- 64-token routing blocks;
- dense Q and K/V block axes padded to multiples of 64;
- runtime valid lengths for the final partial block.

Tensor comments use the aligned H3 default and treat the final query/KV blocks as full:

- `H=56`, `D=128`;
- `Qc` is the physical Q chunk size (`128` is the default for `component_reference`);
- `Qb = Qc / 64` and `G = Tk / 64` are full query and KV block counts;
- `Tk = Tk_cap`, and `R=32` is one full route group;
- compute tensors are FP32 unless an input is FP64.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

BLOCK_SIZE = 64
ROUTE_GROUP_SIZE = 32
HEAD_DIM = 128
ALLOWED_Q_CHUNKS = (64, 128, 256)
_LOG2E = math.log2(math.e)


@dataclass(frozen=True)
class ProducerReferenceResult:
    """Block summaries and global statistics produced from one K/V version."""

    kc: torch.Tensor  # [1,G,H,D], same dtype as K
    vc: torch.Tensor  # [1,G,H,D], same dtype as V
    kc_mean: torch.Tensor  # [1,H,D], FP32/FP64
    kc_var_diag: torch.Tensor  # [1,H,D], FP32/FP64


@dataclass(frozen=True)
class SolReferenceResult:
    """A Sol output plus route diagnostics for one Q range."""

    output: torch.Tensor  # [1,Qc,H,D], same dtype as Q
    qbar: torch.Tensor  # [1,Qb,H,D], FP32/FP64
    threshold: torch.Tensor  # [1,Qb,H], FP32/FP64
    route_mask: torch.Tensor  # [1,Qb,H,G], bool


def _as_int(value: int | torch.Tensor, name: str) -> int:
    # Tensor value: [1], INT32.
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{name} must contain exactly one element")
        value = int(value.item())
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int or one-element integer Tensor")
    return value


def _compute_dtype(*tensors: torch.Tensor) -> torch.dtype:
    return torch.float64 if any(tensor.dtype == torch.float64 for tensor in tensors) else torch.float32


def _validate_kv(k: torch.Tensor, v: torch.Tensor, kv_valid_len: int) -> int:
    # k/v: [1,Tk,H,D], input dtype.
    if k.ndim != 4 or v.shape != k.shape:
        raise ValueError(f"K/V must share shape [1,T,H,{HEAD_DIM}], got {tuple(k.shape)} and {tuple(v.shape)}")
    if k.shape[0] != 1:
        raise ValueError(f"B must be 1, got {k.shape[0]}")
    if k.shape[-1] != HEAD_DIM:
        raise ValueError(f"D must be {HEAD_DIM}, got {k.shape[-1]}")
    if k.shape[1] % BLOCK_SIZE:
        raise ValueError(f"Tk_cap must be divisible by {BLOCK_SIZE}, got {k.shape[1]}")
    if k.dtype != v.dtype:
        raise TypeError(f"K/V dtype mismatch: {k.dtype} and {v.dtype}")
    if not 0 < kv_valid_len <= k.shape[1]:
        raise ValueError(f"kv_valid_len must be in [1, {k.shape[1]}], got {kv_valid_len}")
    return kv_valid_len


def _validate_q_chunk(q: torch.Tensor, k: torch.Tensor, q_valid_rows: int) -> int:
    # q: [1,Qc,H,D], input dtype; k: [1,Tk,H,D], input dtype.
    if q.ndim != 4 or q.shape[0] != 1:
        raise ValueError(f"Q must be [1,Q_CHUNK,H,{HEAD_DIM}], got {tuple(q.shape)}")
    if q.shape[-1] != HEAD_DIM or q.shape[2] != k.shape[2]:
        raise ValueError(f"Q/K head shape mismatch: {tuple(q.shape)} and {tuple(k.shape)}")
    if q.shape[1] % BLOCK_SIZE:
        raise ValueError(f"Q_CHUNK must be divisible by {BLOCK_SIZE}, got {q.shape[1]}")
    if q.dtype != k.dtype:
        raise TypeError(f"Q/K dtype mismatch: {q.dtype} and {k.dtype}")
    if not 0 < q_valid_rows <= q.shape[1]:
        raise ValueError(f"q_valid_rows must be in [1, {q.shape[1]}], got {q_valid_rows}")
    return q_valid_rows


def _block_counts(kv_valid_len: int, valid_blocks: int, *, device, dtype) -> torch.Tensor:
    # counts: [G], compute dtype; default 64 per block, with the runtime tail count last.
    counts = torch.full((valid_blocks,), BLOCK_SIZE, dtype=dtype, device=device)
    counts[-1] = kv_valid_len - BLOCK_SIZE * (valid_blocks - 1)
    return counts


def _producer_core(k: torch.Tensor, v: torch.Tensor, kv_valid_len: int) -> ProducerReferenceResult:
    # k/v: [1,Tk,H,D], input dtype.
    compute_dtype = _compute_dtype(k, v)
    total_blocks = k.shape[1] // BLOCK_SIZE
    valid_blocks = (kv_valid_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    # kc/vc: [1,G,H,D], input dtype, initialized to zero.
    # With tails ignored, total_blocks == valid_blocks.
    kc = torch.zeros((1, total_blocks, *k.shape[2:]), dtype=k.dtype, device=k.device)
    vc = torch.zeros_like(kc)

    for block in range(valid_blocks):
        start = block * BLOCK_SIZE
        stop = min(start + BLOCK_SIZE, kv_valid_len)
        # K block [1,64,H,D] -> FP32/FP64 block mean [1,H,D] -> Kc slice [1,H,D].
        kc[:, block] = k[:, start:stop].to(compute_dtype).mean(dim=1).to(k.dtype)
        # V block [1,64,H,D] -> FP32/FP64 block sum [1,H,D] -> Vc slice [1,H,D].
        vc[:, block] = v[:, start:stop].to(compute_dtype).sum(dim=1).to(v.dtype)

    # valid_kc: [1,G,H,D], FP32/FP64.
    valid_kc = kc[:, :valid_blocks].to(compute_dtype)
    # kc_mean/kc_var_diag: [1,H,D], FP32/FP64.
    kc_mean = valid_kc.mean(dim=1)
    kc_var_diag = (valid_kc.square().mean(dim=1) - kc_mean.square()).clamp_min(0)
    return ProducerReferenceResult(kc=kc, vc=vc, kc_mean=kc_mean, kc_var_diag=kc_var_diag)


def producer_reference(
    k: torch.Tensor,
    v: torch.Tensor,
    kv_valid_len: int | torch.Tensor,
) -> ProducerReferenceResult:
    """Compute Kc/Vc and the per-head diagonal Kc statistics."""

    # k/v: [1,Tk,H,D], input dtype; kv_valid_len: scalar INT32.
    kv_valid_len = _as_int(kv_valid_len, "kv_valid_len")
    _validate_kv(k, v, kv_valid_len)
    return _producer_core(k, v, kv_valid_len)


def _route_masks(
    q: torch.Tensor,
    kc: torch.Tensor,
    kc_mean: torch.Tensor,
    kc_var_diag: torch.Tensor,
    q_valid_rows: int,
    q_block_start: int,
    kv_valid_len: int,
    tau: float,
    sink_start: int,
    sink_tokens: int,
    *,
    force_all_exact: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # q: [1,Qc,H,D], input dtype; kc: [1,G,H,D], input dtype;
    # kc_mean/kc_var_diag: [1,H,D], FP32/FP64.
    compute_dtype = _compute_dtype(q, kc, kc_mean, kc_var_diag)
    valid_blocks = (kv_valid_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    query_blocks = (q_valid_rows + BLOCK_SIZE - 1) // BLOCK_SIZE
    c = (q.shape[-1] ** -0.5) * _LOG2E

    # qbar: [1,Qb,H,D], FP32/FP64, uninitialized until each block is written.
    qbar = torch.empty(
        (1, query_blocks, q.shape[2], q.shape[3]),
        dtype=compute_dtype,
        device=q.device,
    )
    # threshold: [1,Qb,H], FP32/FP64, uninitialized until each block is written.
    threshold = torch.empty((1, query_blocks, q.shape[2]), dtype=compute_dtype, device=q.device)
    # route_mask: [1,Qb,H,G], bool, initialized to false.
    route_mask = torch.zeros(
        (1, query_blocks, q.shape[2], valid_blocks),
        dtype=torch.bool,
        device=q.device,
    )

    # block_ids: [G], INT64, initialized to [0, ..., G-1].
    block_ids = torch.arange(valid_blocks, device=q.device)
    if sink_tokens:
        sink_start_block = sink_start // BLOCK_SIZE
        sink_end_block = min(valid_blocks, (sink_start + sink_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE)
    else:
        sink_start_block = sink_end_block = 0

    for local_block in range(query_blocks):
        q_start = local_block * BLOCK_SIZE
        q_stop = min(q_start + BLOCK_SIZE, q_valid_rows)
        # Q block [1,64,H,D] -> centroid [1,H,D], FP32/FP64.
        centroid = q[:, q_start:q_stop].to(compute_dtype).mean(dim=1)
        qbar[:, local_block] = centroid

        # mean/variance: [1,H], FP32/FP64.
        mean = c * torch.sum(centroid * kc_mean.to(compute_dtype), dim=-1)
        variance = c * c * torch.sum(centroid.square() * kc_var_diag.to(compute_dtype), dim=-1)
        threshold[:, local_block] = mean + tau * torch.sqrt(variance.clamp_min(0) + 1e-6)

        # route_scores: [1,H,G], FP32/FP64.
        route_scores = c * torch.einsum(
            "bhd,bghd->bhg",
            centroid,
            kc[:, :valid_blocks].to(compute_dtype),
        )
        # exact: [1,H,G], bool.
        exact = route_scores > threshold[:, local_block, :, None]

        global_query_block = q_block_start + local_block
        # Adjacent mask [1,1,G] broadcasts into exact [1,H,G].
        exact |= ((block_ids - global_query_block).abs() <= 1)[None, None, :]
        if sink_tokens:
            exact[:, :, sink_start_block:sink_end_block] = True
        if force_all_exact:
            exact.fill_(True)
        route_mask[:, local_block] = exact

    return qbar, threshold, route_mask


def _online_update(
    maximum: torch.Tensor,
    normalizer: torch.Tensor,
    accumulator: torch.Tensor,
    logits: torch.Tensor,
    active: torch.Tensor,
    counts: torch.Tensor,
    values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merge one exact block or one approximate-block group."""

    # maximum/normalizer: [1,Qr,H,1], FP32/FP64; accumulator: [1,Qr,H,D], FP32/FP64.
    # logits: [1,Qr,H,K], FP32/FP64; active: [1,H,K], bool;
    # counts: [K], FP32/FP64; values: [1,K,H,D], FP32/FP64.
    # K=64 for an exact block and K=R=32 for a full approximate group.
    active_scores = active[:, None, :, :]
    # active_scores/masked_logits: [1,1,H,K] and [1,Qr,H,K].
    masked_logits = torch.where(active_scores, logits, -torch.inf)
    # new_maximum/safe_maximum: [1,Qr,H,1], FP32/FP64.
    new_maximum = torch.maximum(maximum, masked_logits.max(dim=-1, keepdim=True).values)
    safe_maximum = torch.where(torch.isneginf(new_maximum), torch.zeros_like(new_maximum), new_maximum)
    # probability: [1,Qr,H,K], FP32/FP64.
    probability = torch.where(
        active_scores,
        torch.exp2(masked_logits - safe_maximum),
        torch.zeros_like(masked_logits),
    )
    # old_scale/block_normalizer: [1,Qr,H,1], FP32/FP64.
    old_scale = torch.exp2(maximum - safe_maximum)
    block_normalizer = torch.sum(probability * counts[None, None, None, :], dim=-1, keepdim=True)
    # block_numerator: [1,Qr,H,D], FP32/FP64.
    block_numerator = torch.einsum("bqhk,bkhd->bqhd", probability, values)
    # Returned maximum/normalizer: [1,Qr,H,1]; accumulator: [1,Qr,H,D].
    return (
        new_maximum,
        old_scale * normalizer + block_normalizer,
        old_scale * accumulator + block_numerator,
    )


def _stream_mixed_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    route_mask: torch.Tensor,
    q_valid_rows: int,
    kv_valid_len: int,
) -> torch.Tensor:
    # q: [1,Qc,H,D], input dtype; k/v: [1,Tk,H,D], input dtype;
    # kc/vc: [1,G,H,D], input dtype; route_mask: [1,Qb,H,G], bool.
    compute_dtype = _compute_dtype(q, k, v, kc, vc)
    valid_blocks = (kv_valid_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    c = (q.shape[-1] ** -0.5) * _LOG2E
    # counts: [G], FP32/FP64.
    counts = _block_counts(kv_valid_len, valid_blocks, device=q.device, dtype=compute_dtype)
    # output: [1,Qc,H,D], Q dtype.
    output = torch.zeros_like(q)

    for local_block in range(route_mask.shape[1]):
        q_start = local_block * BLOCK_SIZE
        q_stop = min(q_start + BLOCK_SIZE, q_valid_rows)
        # q_rows: [1,64,H,D], FP32/FP64.
        q_rows = q[:, q_start:q_stop].to(compute_dtype)
        query_rows = q_rows.shape[1]
        # maximum [1,64,H,1] is -inf and normalizer [1,64,H,1] is zero;
        # accumulator [1,64,H,D] is zero; all use FP32/FP64.
        maximum = torch.full((1, query_rows, q.shape[2], 1), -torch.inf, dtype=compute_dtype, device=q.device)
        normalizer = torch.zeros_like(maximum)
        accumulator = torch.zeros(
            (1, query_rows, q.shape[2], q.shape[3]),
            dtype=compute_dtype,
            device=q.device,
        )

        for group_start in range(0, valid_blocks, ROUTE_GROUP_SIZE):
            group_stop = min(group_start + ROUTE_GROUP_SIZE, valid_blocks)
            exact = route_mask[:, local_block, :, group_start:group_stop]
            approximate = ~exact
            if approximate.any():
                # Kc group [1,R,H,D] and q_rows [1,64,H,D] -> logits [1,64,H,R].
                logits = c * torch.einsum(
                    "bqhd,bghd->bqhg",
                    q_rows,
                    kc[:, group_start:group_stop].to(compute_dtype),
                )
                maximum, normalizer, accumulator = _online_update(
                    maximum,
                    normalizer,
                    accumulator,
                    logits,
                    approximate,
                    counts[group_start:group_stop],
                    vc[:, group_start:group_stop].to(compute_dtype),
                )

            for block in range(group_start, group_stop):
                exact_heads = route_mask[:, local_block, :, block]
                if not exact_heads.any():
                    continue
                start = block * BLOCK_SIZE
                stop = min(start + BLOCK_SIZE, kv_valid_len)
                token_count = stop - start
                logits = c * torch.einsum(
                    "bqhd,bkhd->bqhk",
                    q_rows,
                    k[:, start:stop].to(compute_dtype),
                )
                active = exact_heads[:, :, None].expand(-1, -1, token_count)
                maximum, normalizer, accumulator = _online_update(
                    maximum,
                    normalizer,
                    accumulator,
                    logits,
                    active,
                    torch.ones((token_count,), dtype=compute_dtype, device=q.device),
                    v[:, start:stop].to(compute_dtype),
                )

        # safe_normalizer: [1,64,H,1], FP32/FP64; output block: [1,64,H,D], Q dtype.
        safe_normalizer = normalizer.clamp_min(torch.finfo(compute_dtype).tiny)
        output[:, q_start:q_stop] = (accumulator / safe_normalizer).to(q.dtype)
    return output


def sol_chunk_reference(
    q_chunk: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    kc_mean: torch.Tensor,
    kc_var_diag: torch.Tensor,
    q_valid_rows: int | torch.Tensor,
    q_block_start: int | torch.Tensor,
    kv_valid_len: int | torch.Tensor,
    tau: float,
    sink_start: int | torch.Tensor,
    sink_tokens: int | torch.Tensor,
    *,
    force_all_exact: bool = False,
) -> SolReferenceResult:
    """Run one Sol-Attn Q chunk using producer outputs."""

    # q_chunk: [1,Qc,H,D], input dtype; k/v: [1,Tk,H,D], input dtype;
    # kc/vc: [1,G,H,D], input dtype; kc_mean/kc_var_diag: [1,H,D], FP32/FP64.
    # Runtime scalars are one-element INT32 Tensors; tau is scalar FP32.
    q_valid_rows = _as_int(q_valid_rows, "q_valid_rows")
    q_block_start = _as_int(q_block_start, "q_block_start")
    kv_valid_len = _as_int(kv_valid_len, "kv_valid_len")
    sink_start = _as_int(sink_start, "sink_start")
    sink_tokens = _as_int(sink_tokens, "sink_tokens")
    _validate_kv(k, v, kv_valid_len)
    _validate_q_chunk(q_chunk, k, q_valid_rows)
    if q_chunk.shape[1] not in ALLOWED_Q_CHUNKS:
        raise ValueError(f"Q_CHUNK must be one of {ALLOWED_Q_CHUNKS}, got {q_chunk.shape[1]}")
    valid_blocks = (kv_valid_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    if kc.shape != (1, k.shape[1] // BLOCK_SIZE, k.shape[2], HEAD_DIM):
        raise ValueError(f"Kc shape mismatch: {tuple(kc.shape)}")
    if vc.shape != kc.shape:
        raise ValueError(f"Vc shape mismatch: {tuple(vc.shape)}")
    if kc_mean.shape != (1, k.shape[2], HEAD_DIM) or kc_var_diag.shape != kc_mean.shape:
        raise ValueError(f"Kc_stat shape mismatch: {tuple(kc_mean.shape)}")
    if q_block_start < 0:
        raise ValueError(f"q_block_start must be non-negative, got {q_block_start}")
    if sink_start < 0 or sink_tokens < 0 or sink_start + sink_tokens > kv_valid_len:
        raise ValueError("sink range must be inside the valid K/V prefix")
    del valid_blocks

    qbar, threshold, route_mask = _route_masks(
        q_chunk,
        kc,
        kc_mean,
        kc_var_diag,
        q_valid_rows,
        q_block_start,
        kv_valid_len,
        tau,
        sink_start,
        sink_tokens,
        force_all_exact=force_all_exact,
    )
    # qbar [1,Qb,H,D], threshold [1,Qb,H], route_mask [1,Qb,H,G].
    # output: [1,Qc,H,D], Q dtype, initialized to zero.
    output = _stream_mixed_attention(
        q_chunk,
        k,
        v,
        kc,
        vc,
        route_mask,
        q_valid_rows,
        kv_valid_len,
    )
    return SolReferenceResult(
        output=output,
        qbar=qbar,
        threshold=threshold,
        route_mask=route_mask,
    )


def _full_reference_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_valid_rows: int,
    kv_valid_len: int,
    tau: float,
    sink_start: int,
    sink_tokens: int,
    *,
    force_all_exact: bool,
) -> SolReferenceResult:
    # q: [1,Qc,H,D], input dtype; k/v: [1,Tk,H,D], input dtype.
    producer = _producer_core(k, v, kv_valid_len)
    qbar, threshold, route_mask = _route_masks(
        q,
        producer.kc,
        producer.kc_mean,
        producer.kc_var_diag,
        q_valid_rows,
        0,
        kv_valid_len,
        tau,
        sink_start,
        sink_tokens,
        force_all_exact=force_all_exact,
    )
    # qbar [1,Qb,H,D], threshold [1,Qb,H], route_mask [1,Qb,H,G].
    # output: [1,Qc,H,D], Q dtype, initialized to zero.
    output = _stream_mixed_attention(
        q,
        k,
        v,
        producer.kc,
        producer.vc,
        route_mask,
        q_valid_rows,
        kv_valid_len,
    )
    return SolReferenceResult(
        output=output,
        qbar=qbar,
        threshold=threshold,
        route_mask=route_mask,
    )


def full_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_valid_rows: int | torch.Tensor,
    kv_valid_len: int | torch.Tensor,
    tau: float,
    sink_start: int | torch.Tensor,
    sink_tokens: int | torch.Tensor,
    *,
    force_all_exact: bool = False,
) -> SolReferenceResult:
    """Run a full source-like reference without using the chunk APIs."""

    # q: [1,Qc,H,D], input dtype; k/v: [1,Tk,H,D], input dtype.
    q_valid_rows = _as_int(q_valid_rows, "q_valid_rows")
    kv_valid_len = _as_int(kv_valid_len, "kv_valid_len")
    sink_start = _as_int(sink_start, "sink_start")
    sink_tokens = _as_int(sink_tokens, "sink_tokens")
    _validate_kv(k, v, kv_valid_len)
    _validate_q_chunk(q, k, q_valid_rows)
    if q.shape[1] % BLOCK_SIZE:
        raise ValueError(f"Q capacity must be divisible by {BLOCK_SIZE}, got {q.shape[1]}")
    if sink_start < 0 or sink_tokens < 0 or sink_start + sink_tokens > kv_valid_len:
        raise ValueError("sink range must be inside the valid K/V prefix")
    return _full_reference_impl(
        q,
        k,
        v,
        q_valid_rows,
        kv_valid_len,
        tau,
        sink_start,
        sink_tokens,
        force_all_exact=force_all_exact,
    )


def component_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_valid_rows: int | torch.Tensor,
    kv_valid_len: int | torch.Tensor,
    tau: float,
    sink_start: int | torch.Tensor,
    sink_tokens: int | torch.Tensor,
    *,
    q_chunk: int = 128,
    force_all_exact: bool = False,
) -> SolReferenceResult:
    """Compose producer plus independently launched Q-chunk references."""

    # q: [1,Qc,H,D], input dtype; k/v: [1,Tk,H,D], input dtype.
    q_valid_rows = _as_int(q_valid_rows, "q_valid_rows")
    kv_valid_len = _as_int(kv_valid_len, "kv_valid_len")
    sink_start = _as_int(sink_start, "sink_start")
    sink_tokens = _as_int(sink_tokens, "sink_tokens")
    _validate_kv(k, v, kv_valid_len)
    _validate_q_chunk(q, k, q_valid_rows)
    if q_chunk not in ALLOWED_Q_CHUNKS:
        raise ValueError(f"q_chunk must be one of {ALLOWED_Q_CHUNKS}, got {q_chunk}")
    if sink_start < 0 or sink_tokens < 0 or sink_start + sink_tokens > kv_valid_len:
        raise ValueError("sink range must be inside the valid K/V prefix")

    producer = producer_reference(k, v, kv_valid_len)
    # output: [1,Qc,H,D], Q dtype.
    output = torch.zeros_like(q)
    # Per-chunk entries: qbar [1,q_chunk/64,H,D], threshold [1,q_chunk/64,H],
    # and route_mask [1,q_chunk/64,H,G].
    qbars = []
    thresholds = []
    route_masks = []
    for q_start in range(0, q_valid_rows, q_chunk):
        valid_rows = min(q_chunk, q_valid_rows - q_start)
        # padded_q: [1,q_chunk,H,D], Q dtype, initialized to zero;
        # q slice: [1,q_chunk,H,D] with aligned default.
        padded_q = q.new_zeros((1, q_chunk, q.shape[2], q.shape[3]))
        padded_q[:, :valid_rows] = q[:, q_start : q_start + valid_rows]
        result = sol_chunk_reference(
            padded_q,
            k,
            v,
            producer.kc,
            producer.vc,
            producer.kc_mean,
            producer.kc_var_diag,
            valid_rows,
            q_start // BLOCK_SIZE,
            kv_valid_len,
            tau,
            sink_start,
            sink_tokens,
            force_all_exact=force_all_exact,
        )
        # Output slice and qbar slice: [1,q_chunk,H,D]; threshold slice [1,q_chunk,H].
        output[:, q_start : q_start + valid_rows] = result.output[:, :valid_rows]
        local_blocks = (valid_rows + BLOCK_SIZE - 1) // BLOCK_SIZE
        qbars.append(result.qbar[:, :local_blocks])
        thresholds.append(result.threshold[:, :local_blocks])
        route_masks.append(result.route_mask[:, :local_blocks])

    # Concatenated qbar [1,Qb,H,D], threshold [1,Qb,H], route_mask [1,Qb,H,G].
    return SolReferenceResult(
        output=output,
        qbar=torch.cat(qbars, dim=1),
        threshold=torch.cat(thresholds, dim=1),
        route_mask=torch.cat(route_masks, dim=1),
    )


def _direct_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_valid_rows: int,
    kv_valid_len: int,
) -> torch.Tensor:
    # q: [1,Qc,H,D], input dtype; k/v: [1,Tk,H,D], input dtype.
    compute_dtype = _compute_dtype(q, k, v)
    # output: [1,Qc,H,D], Q dtype, initialized to zero.
    output = torch.zeros_like(q)
    scale = q.shape[-1] ** -0.5
    for block_start in range(0, q_valid_rows, BLOCK_SIZE):
        block_stop = min(block_start + BLOCK_SIZE, q_valid_rows)
        # Q block [1,64,H,D] and valid K [1,Tk,H,D] -> logits [1,64,H,Tk].
        logits = scale * torch.einsum(
            "bqhd,bkhd->bqhk",
            q[:, block_start:block_stop].to(compute_dtype),
            k[:, :kv_valid_len].to(compute_dtype),
        )
        # probability: [1,64,H,Tk], FP32/FP64.
        probability = torch.softmax(logits, dim=-1)
        # Output block [1,64,H,D], Q dtype.
        output[:, block_start:block_stop] = torch.einsum(
            "bqhk,bkhd->bqhd",
            probability,
            v[:, :kv_valid_len].to(compute_dtype),
        ).to(q.dtype)
    return output


def dense_attention_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_valid_rows: int | torch.Tensor,
    kv_valid_len: int | torch.Tensor,
) -> torch.Tensor:
    """Run ordinary non-causal dense attention over the valid prefixes."""

    # q: [1,Qc,H,D], input dtype; k/v: [1,Tk,H,D], input dtype.
    q_valid_rows = _as_int(q_valid_rows, "q_valid_rows")
    kv_valid_len = _as_int(kv_valid_len, "kv_valid_len")
    _validate_kv(k, v, kv_valid_len)
    _validate_q_chunk(q, k, q_valid_rows)
    return _direct_attention(q, k, v, q_valid_rows, kv_valid_len)


def _mixed_direct_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kc: torch.Tensor,
    route_mask: torch.Tensor,
    q_valid_rows: int,
    kv_valid_len: int,
) -> torch.Tensor:
    # q: [1,Qc,H,D], input dtype; k/v: [1,Tk,H,D], input dtype;
    # kc: [1,G,H,D], input dtype; route_mask: [1,Qb,H,G], bool.
    compute_dtype = _compute_dtype(q, k, v, kc)
    valid_blocks = (kv_valid_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    # output: [1,Qc,H,D], Q dtype, initialized to zero.
    output = torch.zeros_like(q)
    scale = q.shape[-1] ** -0.5

    for local_block in range(route_mask.shape[1]):
        block_start = local_block * BLOCK_SIZE
        block_stop = min(block_start + BLOCK_SIZE, q_valid_rows)
        # k_eff: [1,Tk,H,D], FP32/FP64, initialized as a copy of K.
        k_eff = k[:, : valid_blocks * BLOCK_SIZE].to(compute_dtype).clone()
        for kv_block in range(valid_blocks):
            start = kv_block * BLOCK_SIZE
            stop = min(start + BLOCK_SIZE, kv_valid_len)
            # approximate_heads: [1,H], bool; Kc block: [1,H,D] -> [1,1,H,D].
            approximate_heads = ~route_mask[:, local_block, :, kv_block]
            # k_eff block: [1,64,H,D], FP32/FP64.
            k_eff[:, start:stop] = torch.where(
                approximate_heads[:, None, :, None],
                kc[:, kv_block].to(compute_dtype)[:, None],
                k_eff[:, start:stop],
            )
        # Q block [1,64,H,D] and valid k_eff [1,Tk,H,D] -> logits [1,64,H,Tk].
        logits = scale * torch.einsum(
            "bqhd,bkhd->bqhk",
            q[:, block_start:block_stop].to(compute_dtype),
            k_eff[:, :kv_valid_len],
        )
        # probability: [1,64,H,Tk], FP32/FP64.
        probability = torch.softmax(logits, dim=-1)
        # Output block [1,64,H,D], Q dtype.
        output[:, block_start:block_stop] = torch.einsum(
            "bqhk,bkhd->bqhd",
            probability,
            v[:, :kv_valid_len].to(compute_dtype),
        ).to(q.dtype)
    return output


def mixed_direct_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_valid_rows: int | torch.Tensor,
    kv_valid_len: int | torch.Tensor,
    tau: float,
    sink_start: int | torch.Tensor,
    sink_tokens: int | torch.Tensor,
    *,
    force_all_exact: bool = False,
) -> SolReferenceResult:
    """Validate mixed Sol attention with an independent dense formulation."""

    # q: [1,Qc,H,D], input dtype; k/v: [1,Tk,H,D], input dtype.
    q_valid_rows = _as_int(q_valid_rows, "q_valid_rows")
    kv_valid_len = _as_int(kv_valid_len, "kv_valid_len")
    sink_start = _as_int(sink_start, "sink_start")
    sink_tokens = _as_int(sink_tokens, "sink_tokens")
    _validate_kv(k, v, kv_valid_len)
    _validate_q_chunk(q, k, q_valid_rows)
    if sink_start < 0 or sink_tokens < 0 or sink_start + sink_tokens > kv_valid_len:
        raise ValueError("sink range must be inside the valid K/V prefix")

    producer = _producer_core(k, v, kv_valid_len)
    qbar, threshold, route_mask = _route_masks(
        q,
        producer.kc,
        producer.kc_mean,
        producer.kc_var_diag,
        q_valid_rows,
        0,
        kv_valid_len,
        tau,
        sink_start,
        sink_tokens,
        force_all_exact=force_all_exact,
    )
    # qbar [1,Qb,H,D], threshold [1,Qb,H], route_mask [1,Qb,H,G].
    # output: [1,Qc,H,D], Q dtype.
    output = _mixed_direct_attention(
        q,
        k,
        v,
        producer.kc,
        route_mask,
        q_valid_rows,
        kv_valid_len,
    )
    return SolReferenceResult(
        output=output,
        qbar=qbar,
        threshold=threshold,
        route_mask=route_mask,
    )
