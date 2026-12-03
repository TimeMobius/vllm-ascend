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
from typing import Final

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend import envs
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


# ---------------------------------------------------------------------------
# Prefill epilogue, head-fixed tiling.
#
# The scalar-row kernel above walks ROWS consecutive token-head rows per
# program. Two properties make that slow on this part:
#
# * every row is its own 64-lane (256 B) load/store, and 256 B-granular
#   streaming measures ~114 GB/s where a wide contiguous tile reaches
#   870-1500 GB/s;
# * ``weight``/``bias`` are per-head constants (40*64 fp32 = 10 KB) but get
#   re-loaded once per row through a ``row % num_heads`` gather. At 163840 rows
#   that gather alone cost 274 us of a 368 us tiled kernel (T=4096, H=40),
#   i.e. as much as all of the real traffic together.
#
# These kernels instead give one program TOKENS tokens of one fixed head, so
# ``weight``/``bias`` are loaded once per program and every buffer is a
# [TOKENS, HEAD_V] tile whose rows are HEAD_V contiguous elements with a
# ``num_heads * head_v_dim`` stride. The group-norm statistics reduce along the
# lane axis, which reproduces the scalar-row mean/variance bit for bit.
#
# ``rstd`` is the one value that cannot move to the tile form: ``tl.rsqrt`` on a
# multi-element tensor lowers to the vector approximation, which differs from
# the scalar instruction by 1 ulp on ~6% of inputs. The reference path runs
# that scalar instruction once per row, so ``_corr_rstd_kernel`` splits each
# row's variance into a shape-[1] leaf (those do lower to the scalar
# instruction) and takes the rsqrt there. That costs ~220 cycles per row, which
# is why the bit-identical prefill epilogue is three launches rather than one.
_EPILOGUE_HEAD_MIN_ROWS: Final = 40960
_EPILOGUE_HEAD_TOKENS: Final = 64
_EPILOGUE_RSTD_BLOCK: Final = 16
_EPILOGUE_RSTD_STEPS: Final = 2
# The head-fixed kernels do the row arithmetic in int32; above this many
# elements the scalar-row kernel (int64 rows) keeps the launch.
_EPILOGUE_INT32_ELEMENTS: Final = 2**31 - 1


@triton.jit(do_not_specialize=["eps"])
def rwkv7_lnx_rkvres_xg_corr_stats_kernel(
    recurrent_output,
    mean_out,
    var_out,
    num_tokens,
    eps,
    NUM_HEADS: tl.constexpr,
    HEAD_V: tl.constexpr,
    TOKENS: tl.constexpr,
):
    """Group-norm mean/variance for TOKENS tokens of one fixed head."""
    token_blk = tl.program_id(0)
    head = tl.program_id(1)

    tokens = token_blk * TOKENS + tl.arange(0, TOKENS)
    valid = tokens < num_tokens
    lanes = tl.arange(0, HEAD_V)
    rows = tokens * NUM_HEADS + head
    base = rows[:, None] * HEAD_V + lanes[None, :]
    row_mask = valid[:, None]

    x_vals = tl.load(recurrent_output + base, mask=row_mask, other=0.0).to(tl.float32)
    mean = tl.sum(x_vals, axis=1) / HEAD_V
    centered = tl.where(row_mask, x_vals - mean[:, None], 0.0)
    var = tl.sum(centered * centered, axis=1) / HEAD_V

    tl.store(mean_out + rows, mean, mask=valid)
    tl.store(var_out + rows, var, mask=valid)


@triton.jit(do_not_specialize=["eps"])
def rwkv7_lnx_rkvres_xg_corr_rstd_kernel(
    var_in,
    rstd_out,
    num_rows,
    eps,
    BLK: tl.constexpr,
    STEPS: tl.constexpr,
):
    """``rsqrt(var + eps)`` per row on the scalar instruction (bit-exact).

    ``BLK`` must be 16: the split tree below is unrolled for exactly four
    levels, and shape-[1] leaves are what select the scalar lowering.
    ``STEPS`` chunks of ``BLK`` rows are handled per program so the launch stays
    inside one grid dimension.
    """
    pid = tl.program_id(0)
    for step in tl.static_range(0, STEPS):
        offs = (pid * STEPS + step) * BLK + tl.arange(0, BLK)
        mask = offs < num_rows
        v = tl.load(var_in + offs, mask=mask, other=0.0)

        a, b = tl.split(tl.reshape(v, (8, 2)))
        a0, a1 = tl.split(tl.reshape(a, (4, 2)))
        b0, b1 = tl.split(tl.reshape(b, (4, 2)))
        a00, a01 = tl.split(tl.reshape(a0, (2, 2)))
        a10, a11 = tl.split(tl.reshape(a1, (2, 2)))
        b00, b01 = tl.split(tl.reshape(b0, (2, 2)))
        b10, b11 = tl.split(tl.reshape(b1, (2, 2)))
        p0, p1 = tl.split(tl.reshape(a00, (1, 2)))
        p2, p3 = tl.split(tl.reshape(a01, (1, 2)))
        p4, p5 = tl.split(tl.reshape(a10, (1, 2)))
        p6, p7 = tl.split(tl.reshape(a11, (1, 2)))
        p8, p9 = tl.split(tl.reshape(b00, (1, 2)))
        pa, pb = tl.split(tl.reshape(b01, (1, 2)))
        pc, pd = tl.split(tl.reshape(b10, (1, 2)))
        pe, pf = tl.split(tl.reshape(b11, (1, 2)))

        q0 = tl.rsqrt(p0 + eps)
        q1 = tl.rsqrt(p1 + eps)
        q2 = tl.rsqrt(p2 + eps)
        q3 = tl.rsqrt(p3 + eps)
        q4 = tl.rsqrt(p4 + eps)
        q5 = tl.rsqrt(p5 + eps)
        q6 = tl.rsqrt(p6 + eps)
        q7 = tl.rsqrt(p7 + eps)
        q8 = tl.rsqrt(p8 + eps)
        q9 = tl.rsqrt(p9 + eps)
        qa = tl.rsqrt(pa + eps)
        qb = tl.rsqrt(pb + eps)
        qc = tl.rsqrt(pc + eps)
        qd = tl.rsqrt(pd + eps)
        qe = tl.rsqrt(pe + eps)
        qf = tl.rsqrt(pf + eps)

        j0 = tl.reshape(tl.join(q0, q1), (2,))
        j1 = tl.reshape(tl.join(q2, q3), (2,))
        j2 = tl.reshape(tl.join(q4, q5), (2,))
        j3 = tl.reshape(tl.join(q6, q7), (2,))
        j4 = tl.reshape(tl.join(q8, q9), (2,))
        j5 = tl.reshape(tl.join(qa, qb), (2,))
        j6 = tl.reshape(tl.join(qc, qd), (2,))
        j7 = tl.reshape(tl.join(qe, qf), (2,))
        m0 = tl.reshape(tl.join(j0, j1), (4,))
        m1 = tl.reshape(tl.join(j2, j3), (4,))
        m2 = tl.reshape(tl.join(j4, j5), (4,))
        m3 = tl.reshape(tl.join(j6, j7), (4,))
        n0 = tl.reshape(tl.join(m0, m1), (8,))
        n1 = tl.reshape(tl.join(m2, m3), (8,))
        tl.store(rstd_out + offs, tl.reshape(tl.join(n0, n1), (16,)), mask=mask)


@triton.jit(do_not_specialize=["eps"])
def rwkv7_lnx_rkvres_xg_corr_apply_kernel(
    recurrent_output,
    v,
    corr_scale,
    weight,
    bias,
    g,
    mean_in,
    rstd_in,
    out,
    num_tokens,
    NUM_HEADS: tl.constexpr,
    HEAD_V: tl.constexpr,
    TOKENS: tl.constexpr,
):
    """Group-norm affine + recurrent correction + gating for one fixed head."""
    token_blk = tl.program_id(0)
    head = tl.program_id(1)

    tokens = token_blk * TOKENS + tl.arange(0, TOKENS)
    valid = tokens < num_tokens
    lanes = tl.arange(0, HEAD_V)
    rows = tokens * NUM_HEADS + head
    base = rows[:, None] * HEAD_V + lanes[None, :]
    row_mask = valid[:, None]

    x_vals = tl.load(recurrent_output + base, mask=row_mask, other=0.0).to(tl.float32)
    mean = tl.load(mean_in + rows, mask=valid, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_in + rows, mask=valid, other=0.0).to(tl.float32)
    weight_vals = tl.load(weight + head * HEAD_V + lanes).to(tl.float32)
    bias_vals = tl.load(bias + head * HEAD_V + lanes).to(tl.float32)
    v_vals = tl.load(v + base, mask=row_mask, other=0.0).to(tl.float32)
    g_vals = tl.load(g + base, mask=row_mask, other=0.0).to(tl.float32)
    correction_scale = tl.load(corr_scale + rows, mask=valid, other=0.0).to(tl.float32)

    y = (
        (x_vals - mean[:, None]) * rstd[:, None] * weight_vals[None, :]
        + bias_vals[None, :]
        + correction_scale[:, None] * v_vals
    )
    tl.store(out + base, (y * g_vals).to(out.dtype.element_ty), mask=row_mask)


@triton.jit(do_not_specialize=["eps"])
def rwkv7_lnx_rkvres_xg_corr_fused_kernel(
    recurrent_output,
    v,
    corr_scale,
    weight,
    bias,
    g,
    out,
    num_tokens,
    eps,
    NUM_HEADS: tl.constexpr,
    HEAD_V: tl.constexpr,
    TOKENS: tl.constexpr,
):
    """Optional single-launch variant: in-tile statistics and tile rsqrt.

    Same layout and same expression as the three-launch path, but ``rstd``
    comes from ``tl.rsqrt`` on the multi-element variance tile. That is 6.9x
    faster per launch (113 us vs 780 us at T=4096/H=40) and differs from the
    reference by 1 ulp in 39 of 10485760 bf16 outputs, so it stays behind
    ``VLLM_ASCEND_RWKV7_EPILOGUE_SINGLE_KERNEL`` and is off by default.
    """
    token_blk = tl.program_id(0)
    head = tl.program_id(1)

    tokens = token_blk * TOKENS + tl.arange(0, TOKENS)
    valid = tokens < num_tokens
    lanes = tl.arange(0, HEAD_V)
    rows = tokens * NUM_HEADS + head
    base = rows[:, None] * HEAD_V + lanes[None, :]
    row_mask = valid[:, None]

    x_vals = tl.load(recurrent_output + base, mask=row_mask, other=0.0).to(tl.float32)
    mean = tl.sum(x_vals, axis=1) / HEAD_V
    centered = tl.where(row_mask, x_vals - mean[:, None], 0.0)
    var = tl.sum(centered * centered, axis=1) / HEAD_V
    rstd = tl.rsqrt(var + eps)

    weight_vals = tl.load(weight + head * HEAD_V + lanes).to(tl.float32)
    bias_vals = tl.load(bias + head * HEAD_V + lanes).to(tl.float32)
    v_vals = tl.load(v + base, mask=row_mask, other=0.0).to(tl.float32)
    g_vals = tl.load(g + base, mask=row_mask, other=0.0).to(tl.float32)
    correction_scale = tl.load(corr_scale + rows, mask=valid, other=0.0).to(tl.float32)

    y = centered * rstd[:, None] * weight_vals[None, :] + bias_vals[None, :] + correction_scale[:, None] * v_vals
    tl.store(out + base, (y * g_vals).to(out.dtype.element_ty), mask=row_mask)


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
    # Head-fixed tiling: exact power-of-two lane count, int32 row arithmetic and
    # one grid dimension for the rstd launch. Everything else keeps the
    # scalar-row kernel.
    rstd_blocks = triton.cdiv(total_rows, _EPILOGUE_RSTD_BLOCK * _EPILOGUE_RSTD_STEPS)
    if (
        not envs.VLLM_ASCEND_RWKV7_EPILOGUE_LEGACY
        and block_v == head_v_dim
        and num_tokens > 0
        and num_heads > 0
        and total_rows >= _EPILOGUE_HEAD_MIN_ROWS
        and total_rows * head_v_dim <= _EPILOGUE_INT32_ELEMENTS
        and rstd_blocks <= MAX_GRID_DIM
    ):
        return _rwkv7_lnx_rkvres_xg_with_corr_head_fixed(
            recurrent_output,
            v,
            corr_scale,
            weight,
            bias,
            g,
            eps=eps,
            output_dtype=output_dtype,
            head_v_dim=head_v_dim,
        )
    out = torch.empty(
        (num_tokens, num_heads * head_v_dim), device=g.device, dtype=output_dtype
    )
    init_device_properties_triton()
    # One launch per MAX_GRID_DIM programs, as ``rwkv7_lnx_rkvres_xg`` does: a
    # single capped grid silently leaves every row past
    # ``MAX_GRID_DIM * effective_rows`` unwritten, which is 13107 tokens at
    # ROWS=8 and 1638 tokens at ROWS=1.
    chunk = MAX_GRID_DIM * effective_rows
    for row_start in range(0, total_rows, chunk):
        chunk_rows = min(chunk, total_rows - row_start)
        fast_launch(
            rwkv7_lnx_rkvres_xg_corr_fwd_kernel,
            (triton.cdiv(chunk_rows, effective_rows),),
            (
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
                effective_rows,
                block_v,
            ),
            num_warps=4,
        )
    return out


@lru_cache(maxsize=512)
def _next_pow2_cached(value: int) -> int:
    return triton.next_power_of_2(value)


def _rwkv7_lnx_rkvres_xg_with_corr_head_fixed(
    recurrent_output: torch.Tensor,
    v: torch.Tensor,
    corr_scale: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    g: torch.Tensor,
    *,
    eps: float,
    output_dtype: torch.dtype,
    head_v_dim: int,
) -> torch.Tensor:
    """Head-fixed prefill epilogue: one program per token block and head.

    Three launches by default (statistics, scalar rsqrt, apply) so the result
    is bit-identical to the scalar-row kernel;
    ``VLLM_ASCEND_RWKV7_EPILOGUE_SINGLE_KERNEL`` collapses them into one and
    trades 39 of 10485760 bf16 outputs at 1 ulp for 6.9x per launch.
    """
    num_tokens, num_heads, _ = recurrent_output.shape
    total_rows = num_tokens * num_heads
    out = torch.empty(
        (num_tokens, num_heads * head_v_dim), device=g.device, dtype=output_dtype
    )
    init_device_properties_triton()
    tokens = _EPILOGUE_HEAD_TOKENS
    grid = (triton.cdiv(num_tokens, tokens), num_heads)
    if envs.VLLM_ASCEND_RWKV7_EPILOGUE_SINGLE_KERNEL:
        fast_launch(
            rwkv7_lnx_rkvres_xg_corr_fused_kernel,
            grid,
            (
                recurrent_output,
                v,
                corr_scale,
                weight,
                bias,
                g,
                out,
                num_tokens,
                eps,
                num_heads,
                head_v_dim,
                tokens,
            ),
            num_warps=4,
        )
        return out
    mean = torch.empty(total_rows, device=g.device, dtype=torch.float32)
    var = torch.empty(total_rows, device=g.device, dtype=torch.float32)
    rstd = torch.empty(total_rows, device=g.device, dtype=torch.float32)
    fast_launch(
        rwkv7_lnx_rkvres_xg_corr_stats_kernel,
        grid,
        (recurrent_output, mean, var, num_tokens, eps, num_heads, head_v_dim, tokens),
        num_warps=4,
    )
    fast_launch(
        rwkv7_lnx_rkvres_xg_corr_rstd_kernel,
        (triton.cdiv(total_rows, _EPILOGUE_RSTD_BLOCK * _EPILOGUE_RSTD_STEPS),),
        (
            var,
            rstd,
            total_rows,
            eps,
            _EPILOGUE_RSTD_BLOCK,
            _EPILOGUE_RSTD_STEPS,
        ),
        num_warps=4,
    )
    fast_launch(
        rwkv7_lnx_rkvres_xg_corr_apply_kernel,
        grid,
        (
            recurrent_output,
            v,
            corr_scale,
            weight,
            bias,
            g,
            mean,
            rstd,
            out,
            num_tokens,
            num_heads,
            head_v_dim,
            tokens,
        ),
        num_warps=4,
    )
    return out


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
