# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code adapted from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
#
# This module provides the RWKV7 epilogue operation (rwkv7_lnx_rkvres_xg)
# adapted for Ascend NPU using Triton.
#
# The operation computes:
#   output = (GroupNorm(recurrent_output) + recurrent_correction) * gating
#
# Where:
#   - GroupNorm is applied per-token per-head over head_v_dim
#   - recurrent_correction = sum(r * k * r_k, axis=-1, keepdim=True) * v
#   - gating is element-wise multiplication with g
# ruff: noqa: E501
# mypy: ignore-errors

from functools import lru_cache

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ops.triton.fast_launch import fast_launch
from vllm_ascend.ops.triton.triton_utils import (
    get_vectorcore_num,
    init_device_properties_triton,
)

MAX_GRID_DIM = 65535


@triton.jit(do_not_specialize=["eps"])
def rwkv7_lnx_rkvres_xg_fwd_kernel(
    recurrent_output,
    r,
    k,
    v,
    r_k,
    weight,
    bias,
    g,
    out,
    row_start,
    chunk_rows,
    num_heads,
    head_dim,
    head_v_dim,
    eps,
    ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """
    RWKV7 epilogue kernel: GroupNorm + RecurrentCorrection + Gating.

    Args:
        recurrent_output: [num_tokens, num_heads, head_v_dim] - recurrent hidden states
        r: [num_tokens, num_heads, head_dim] - reset gate
        k: [num_tokens, num_heads, head_dim] - key
        v: [num_tokens, num_heads, head_v_dim] - value
        r_k: [num_heads, head_dim] - recurrent correction weights
        weight: [num_heads * head_v_dim] - group norm weight
        bias: [num_heads * head_v_dim] - group norm bias
        g: [num_tokens, num_heads * head_v_dim] - gating
        out: [num_tokens, num_heads * head_v_dim] - output
        row_start: first global token-head row of this launch's chunk
        chunk_rows: number of token-head rows covered by this launch
    """
    pid = tl.program_id(0)
    k_offsets = tl.arange(0, BLOCK_K)
    v_offsets = tl.arange(0, BLOCK_V)
    mask_k = k_offsets < head_dim
    mask_v = v_offsets < head_v_dim

    row_base = row_start + pid * ROWS
    chunk_end = row_start + chunk_rows

    for i in tl.static_range(0, ROWS):
        row_head = (row_base + i).to(tl.int64)
        valid_row = row_head < chunk_end
        head_idx = row_head % num_heads
        token_idx = row_head // num_heads

        key_base = row_head * head_dim
        value_base = row_head * head_v_dim
        gate_base = token_idx * num_heads * head_v_dim + head_idx * head_v_dim
        r_k_base = head_idx * head_dim
        affine_base = head_idx * head_v_dim

        row_mask_k = valid_row & mask_k
        row_mask_v = valid_row & mask_v

        x_vals = tl.load(
            recurrent_output + value_base + v_offsets,
            mask=row_mask_v,
            other=0.0,
        ).to(tl.float32)
        mean = tl.sum(x_vals, axis=0) / head_v_dim
        centered = tl.where(mask_v, x_vals - mean, 0.0)
        var = tl.sum(centered * centered, axis=0) / head_v_dim
        rstd = tl.rsqrt(var + eps)

        r_vals = tl.load(r + key_base + k_offsets, mask=row_mask_k, other=0).to(tl.float32)
        k_vals = tl.load(k + key_base + k_offsets, mask=row_mask_k, other=0).to(tl.float32)
        r_k_vals = tl.load(r_k + r_k_base + k_offsets, mask=row_mask_k, other=0).to(tl.float32)
        correction_scale = tl.sum(r_vals * k_vals * r_k_vals, axis=0)

        v_vals = tl.load(v + value_base + v_offsets, mask=row_mask_v, other=0).to(tl.float32)
        weight_vals = tl.load(weight + affine_base + v_offsets, mask=row_mask_v, other=0).to(tl.float32)
        bias_vals = tl.load(bias + affine_base + v_offsets, mask=row_mask_v, other=0).to(tl.float32)
        g_vals = tl.load(g + gate_base + v_offsets, mask=row_mask_v, other=0).to(tl.float32)

        y = centered * rstd * weight_vals + bias_vals + correction_scale * v_vals
        tl.store(
            out + gate_base + v_offsets,
            (y * g_vals).to(out.dtype.element_ty),
            mask=row_mask_v,
        )


@triton.jit(do_not_specialize=["eps"])
def rwkv7_lnx_rkvres_xg_2d_kernel(
    recurrent_output,
    r,
    k,
    v,
    r_k,
    weight,
    bias,
    g,
    out,
    row_start,
    num_rows,
    num_heads,
    head_dim,
    eps,
    HEAD_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ROWS: tl.constexpr,
    NUM_ROWS: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
):
    """Row-grouped variant of the epilogue: ROWS token-head rows per tile.

    The scalar-row kernel below takes ONE token-head row per loop iteration
    and runs grid = num_tokens*num_heads programs. At B=128 that is 5120
    programs over 40 vector cores -> 128 serial iterations per core, each a
    separate 64-wide load/normalise/store, so the kernel is dominated by
    per-iteration scalar work rather than by the data it moves (175us for
    3.1MB = 18 GB/s on a ~800 GB/s part).

    This variant processes ROWS rows at once in a 2D tile, so the
    per-row normalisation becomes a vector reduction over axis 1 and the
    launch collapses to num_rows/ROWS tiles. Numerically identical: the same
    sum/rsqrt/affine order over the same 64 lanes.
    """
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    ncol = tl.arange(0, HEAD_V)
    kcol = tl.arange(0, BLOCK_K)
    lanes = tl.arange(0, ROWS)
    gate_stride = num_heads * HEAD_V

    for tile in tl.range(pid, NUM_ROWS // ROWS, stride):
        rows = row_start + tile * ROWS + lanes

        head = rows % num_heads
        tok = rows // num_heads

        head_v = head[:, None] * HEAD_V + ncol[None, :]
        head_k = head[:, None] * head_dim + kcol[None, :]
        value_base = rows[:, None] * HEAD_V + ncol[None, :]
        key_base = rows[:, None] * head_dim + kcol[None, :]
        gate_base = tok[:, None] * gate_stride + head_v

        x_vals = tl.load(recurrent_output + value_base).to(tl.float32)
        mean = tl.sum(x_vals, axis=1) / HEAD_V
        centered = x_vals - mean[:, None]
        var = tl.sum(centered * centered, axis=1) / HEAD_V
        rstd = tl.rsqrt(var + eps)

        r_vals = tl.load(r + key_base).to(tl.float32)
        k_vals = tl.load(k + key_base).to(tl.float32)
        r_k_vals = tl.load(r_k + head_k).to(tl.float32)
        correction_scale = tl.sum(r_vals * k_vals * r_k_vals, axis=1)

        v_vals = tl.load(v + value_base).to(tl.float32)
        weight_vals = tl.load(weight + head_v).to(tl.float32)
        bias_vals = tl.load(bias + head_v).to(tl.float32)
        g_vals = tl.load(g + gate_base).to(tl.float32)

        y = centered * rstd[:, None] * weight_vals + bias_vals + correction_scale[:, None] * v_vals
        tl.store(out + gate_base, (y * g_vals).to(out.dtype.element_ty))


@triton.jit(do_not_specialize=["eps"])
def rwkv7_lnx_rkvres_xg_corr_fwd_kernel(
    recurrent_output,
    v,
    corr_scale,
    weight,
    bias,
    g,
    out,
    row_start,
    chunk_rows,
    num_heads,
    head_v_dim,
    eps,
    ROWS: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Scalar-row epilogue fed a precomputed recurrent-correction scale.

    ``correction_scale = sum(r * k * r_k)`` is one scalar per token-head row and
    only its product with ``v`` reaches the output, so a caller that already had
    ``r`` and ``k`` in registers -- the fused prefill scan does -- can hand the
    scale over and skip streaming both fp32 ``[T, H, K]`` buffers through this
    kernel.

    The loop/expression structure is deliberately the scalar-row one of
    ``rwkv7_lnx_rkvres_xg_fwd_kernel`` rather than the row-grouped tile form: the
    last fp32 bit before the output cast depends on how the compiler contracts
    ``centered * rstd * weight + bias + corr * v``, and matching the kernel the
    two-buffer path runs is what keeps this a bit-exact rewrite.
    """
    pid = tl.program_id(0)
    v_offsets = tl.arange(0, BLOCK_V)
    mask_v = v_offsets < head_v_dim

    row_base = row_start + pid * ROWS
    chunk_end = row_start + chunk_rows

    for i in tl.static_range(0, ROWS):
        row_head = (row_base + i).to(tl.int64)
        valid_row = row_head < chunk_end
        head_idx = row_head % num_heads
        token_idx = row_head // num_heads

        value_base = row_head * head_v_dim
        gate_base = token_idx * num_heads * head_v_dim + head_idx * head_v_dim
        affine_base = head_idx * head_v_dim

        row_mask_v = valid_row & mask_v

        x_vals = tl.load(
            recurrent_output + value_base + v_offsets,
            mask=row_mask_v,
            other=0.0,
        ).to(tl.float32)
        mean = tl.sum(x_vals, axis=0) / head_v_dim
        centered = tl.where(mask_v, x_vals - mean, 0.0)
        var = tl.sum(centered * centered, axis=0) / head_v_dim
        rstd = tl.rsqrt(var + eps)

        correction_scale = tl.load(
            corr_scale + row_head, mask=valid_row, other=0.0
        ).to(tl.float32)

        v_vals = tl.load(v + value_base + v_offsets, mask=row_mask_v, other=0).to(tl.float32)
        weight_vals = tl.load(weight + affine_base + v_offsets, mask=row_mask_v, other=0).to(tl.float32)
        bias_vals = tl.load(bias + affine_base + v_offsets, mask=row_mask_v, other=0).to(tl.float32)
        g_vals = tl.load(g + gate_base + v_offsets, mask=row_mask_v, other=0).to(tl.float32)

        y = centered * rstd * weight_vals + bias_vals + correction_scale * v_vals
        tl.store(
            out + gate_base + v_offsets,
            (y * g_vals).to(out.dtype.element_ty),
            mask=row_mask_v,
        )


def rwkv7_lnx_rkvres_xg_with_corr(
    recurrent_output: torch.Tensor,
    v: torch.Tensor,
    corr_scale: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    g: torch.Tensor,
    *,
    eps: float,
    output_dtype: torch.dtype | None = None,
    rows: int | None = None,
) -> torch.Tensor:
    """Epilogue variant that consumes ``corr_scale`` instead of ``r``/``k``.

    ``rows`` must be the same value the two-buffer path passes, so both forms
    tile the rows identically; ``corr_scale`` is the flat
    ``[num_tokens * num_heads]`` fp32 buffer the fused prefill scan writes.
    """
    num_tokens, num_heads, head_v_dim = recurrent_output.shape
    total_rows = num_tokens * num_heads
    effective_rows = 1 if rows is None else rows
    if output_dtype is None:
        output_dtype = g.dtype
    if effective_rows not in (1, 2, 4, 8, 16):
        raise ValueError(f"`rows` must be one of 1, 2, 4, 8, or 16, got {effective_rows}.")
    block_v = _next_pow2_cached(head_v_dim)
    if block_v > 1024:
        raise ValueError(f"head_v_dim too large for the corr epilogue: {head_v_dim}.")
    out = torch.empty(
        (num_tokens, num_heads * head_v_dim), device=g.device, dtype=output_dtype
    )
    init_device_properties_triton()
    grid_rows = triton.cdiv(total_rows, effective_rows)
    grid = (min(grid_rows, MAX_GRID_DIM),)
    fast_launch(
        rwkv7_lnx_rkvres_xg_corr_fwd_kernel,
        grid,
        (
            recurrent_output,
            v,
            corr_scale,
            weight,
            bias,
            g,
            out,
            0,
            total_rows,
            num_heads,
            head_v_dim,
            eps,
            effective_rows,
            block_v,
        ),
        num_warps=4,
    )
    return out


@lru_cache(maxsize=512)
def _next_pow2_cached(value: int) -> int:
    return triton.next_power_of_2(value)


def _epilogue_rows_per_tile(total_rows: int) -> int:
    """Pick a token-head rows-per-program tile for the 2D epilogue kernel."""
    for tile in (8, 4, 2):
        if total_rows % tile == 0:
            return tile
    return 1


def rwkv7_lnx_rkvres_xg(
    recurrent_output: torch.Tensor,
    r: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r_k: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    g: torch.Tensor,
    *,
    eps: float,
    output_dtype: torch.dtype | None = None,
    rows: int | None = None,
) -> torch.Tensor:
    """
    RWKV7 epilogue: GroupNorm + RecurrentCorrection + Gating.

    This is the standalone Ascend Triton implementation that mirrors the upstream
    vLLM `rwkv7_lnx_rkvres_xg` operation semantics.

    Args:
        recurrent_output: [num_tokens, num_heads, head_v_dim] - recurrent hidden states
        r: [num_tokens, num_heads, head_dim] - reset gate
        k: [num_tokens, num_heads, head_dim] - key
        v: [num_tokens, num_heads, head_v_dim] - value
        r_k: [num_heads, head_dim] - recurrent correction weights
        weight: [num_heads * head_v_dim] - group norm weight
        bias: [num_heads * head_v_dim] - group norm bias
        g: [num_tokens, num_heads * head_v_dim] - gating
        eps: GroupNorm epsilon
        output_dtype: Output dtype (defaults to g.dtype)
        rows: Token-head rows per program; must be one of the supported variants.

    Returns:
        out: [num_tokens, num_heads * head_v_dim]
    """
    effective_rows = 1 if rows is None else rows
    if effective_rows not in (1, 2, 4, 8, 16):
        raise ValueError(f"`rows` must be one of 1, 2, 4, 8, or 16, got {effective_rows}.")

    # Input validation (mirrors upstream)
    if recurrent_output.ndim != 3:
        raise ValueError(f"`recurrent_output` must be 3D, got {recurrent_output.ndim}.")
    if r.shape != k.shape:
        raise ValueError(f"`r` and `k` must match, got {r.shape} and {k.shape}.")
    if recurrent_output.shape != v.shape:
        raise ValueError(f"`recurrent_output` and `v` must match, got {recurrent_output.shape} and {v.shape}.")
    if recurrent_output.shape[:2] != r.shape[:2]:
        raise ValueError(
            "`recurrent_output` and `r` must share token/head dimensions, got "
            f"{recurrent_output.shape[:2]} and {r.shape[:2]}."
        )
    if r_k.shape != r.shape[1:]:
        raise ValueError(f"`r_k` must have shape {r.shape[1:]}, got {r_k.shape}.")

    num_tokens, num_heads, head_v_dim = recurrent_output.shape
    head_dim = r.shape[-1]
    local_value_dim = num_heads * head_v_dim

    if weight.shape != (local_value_dim,) or bias.shape != (local_value_dim,):
        raise ValueError(
            "`weight` and `bias` must match the flattened local value dimension "
            f"{local_value_dim}, got {weight.shape} and {bias.shape}."
        )
    if g.shape != (num_tokens, local_value_dim):
        raise ValueError(f"`g` must have shape {(num_tokens, local_value_dim)}, got {g.shape}.")

    if output_dtype is None:
        output_dtype = g.dtype

    # Fallback guards: check Triton availability, device type, empty inputs, and contiguity
    # These guards are consistent with existing vllm-ascend patterns (see rwkv7_mix6.py)
    if (
        not HAS_TRITON
        or recurrent_output.device.type not in ("npu", "cuda")
        or recurrent_output.numel() == 0
        or not recurrent_output.is_contiguous()
        or not r.is_contiguous()
        or not k.is_contiguous()
        or not v.is_contiguous()
        or not r_k.is_contiguous()
        or not weight.is_contiguous()
        or not bias.is_contiguous()
        or not g.is_contiguous()
    ):
        return rwkv7_lnx_rkvres_xg_reference(
            recurrent_output=recurrent_output,
            r=r,
            k=k,
            v=v,
            r_k=r_k,
            weight=weight,
            bias=bias,
            g=g,
            eps=eps,
            output_dtype=output_dtype,
        )

    # Compute block sizes. ``triton.next_power_of_2`` costs ~3.5us per call on
    # this stack, and this wrapper runs once per layer per decode step, so the
    # lookup is memoised; head_dim/head_v_dim take a handful of distinct
    # values per model.
    block_k = _next_pow2_cached(head_dim)
    block_v = _next_pow2_cached(head_v_dim)

    # Fallback for large block sizes (same threshold as upstream: 1024)
    if block_k > 1024 or block_v > 1024:
        return rwkv7_lnx_rkvres_xg_reference(
            recurrent_output=recurrent_output,
            r=r,
            k=k,
            v=v,
            r_k=r_k,
            weight=weight,
            bias=bias,
            g=g,
            eps=eps,
            output_dtype=output_dtype,
        )

    # Allocate output
    out = torch.empty(
        (num_tokens, local_value_dim),
        device=g.device,
        dtype=output_dtype,
    )

    total_rows = num_tokens * num_heads

    # Vector-core-friendly path: group several token-head rows per program.
    # Only when the row count divides evenly into tiles and the head geometry
    # matches the [64, 64] decode shape the kernel is tuned for.
    if (
        head_dim == 64
        and head_v_dim == 64
        and effective_rows == 1
        and num_heads > 0
        and num_heads <= (1 << 20)
        and recurrent_output.device.type == "npu"
    ):
        tile_rows = _epilogue_rows_per_tile(total_rows)
        if tile_rows > 0 and total_rows % tile_rows == 0:
            init_device_properties_triton()
            grid = (min(total_rows // tile_rows, get_vectorcore_num()),)
            fast_launch(
                rwkv7_lnx_rkvres_xg_2d_kernel,
                grid,
                (
                    recurrent_output,
                    r,
                    k,
                    v,
                    r_k,
                    weight,
                    bias,
                    g,
                    out,
                    0,
                    total_rows,
                    num_heads,
                    head_dim,
                    eps,
                    head_v_dim,
                    block_k,
                    tile_rows,
                    total_rows,
                    local_value_dim,
                ),
                num_warps=4,
            )
            return out

    # Launch kernel
    num_warps = 2 if effective_rows >= 8 and max(block_k, block_v) <= 64 else 4 if max(block_k, block_v) <= 64 else 8
    for row_start in range(0, total_rows, MAX_GRID_DIM):
        chunk_rows = min(MAX_GRID_DIM, total_rows - row_start)
        grid_rows = (chunk_rows + effective_rows - 1) // effective_rows
        fast_launch(
            rwkv7_lnx_rkvres_xg_fwd_kernel,
            (grid_rows,),
            (
                recurrent_output,
                r,
                k,
                v,
                r_k,
                weight,
                bias,
                g,
                out,
                row_start,
                chunk_rows,
                num_heads,
                head_dim,
                head_v_dim,
                eps,
                effective_rows,
                block_k,
                block_v,
            ),
            num_warps=num_warps,
        )
    return out


def rwkv7_lnx_rkvres_xg_reference(
    recurrent_output: torch.Tensor,
    r: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r_k: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    g: torch.Tensor,
    *,
    eps: float,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """
    Reference implementation of rwkv7_lnx_rkvres_xg using PyTorch ops.

    This is the pure PyTorch fallback that preserves exact semantics.
    """
    if output_dtype is None:
        output_dtype = g.dtype

    num_heads = recurrent_output.shape[1]
    local_value_dim = recurrent_output.shape[1] * recurrent_output.shape[2]

    # GroupNorm via torch.nn.functional.group_norm
    output = torch.nn.functional.group_norm(
        recurrent_output.reshape(-1, local_value_dim).to(torch.float32).unsqueeze(-1),
        num_groups=num_heads,
        weight=weight.to(torch.float32),
        bias=bias.to(torch.float32),
        eps=eps,
    ).squeeze(-1)

    # Recurrent correction: ((r * k * r_k.unsqueeze(0)).sum(dim=-1, keepdim=True) * v).reshape(...)
    correction = ((r * k * r_k.unsqueeze(0)).sum(dim=-1, keepdim=True) * v).reshape(-1, local_value_dim)

    return ((output + correction) * g.to(torch.float32)).to(output_dtype)
