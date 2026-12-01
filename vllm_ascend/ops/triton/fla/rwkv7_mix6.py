# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code adapted from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

# ruff: noqa: E501
# mypy: ignore-errors

"""
RWKV7 mix6 operation for triton-ascend.

This module provides the rwkv7_mix6 operation that fuses:
    xr = hidden_states + delta * x_r
    xw = hidden_states + delta * x_w
    xk = hidden_states + delta * x_k
    xv = hidden_states + delta * x_v
    xa = hidden_states + delta * x_a
    xg = hidden_states + delta * x_g

The triton kernel provides acceleration on NPU via the triton-ascend backend.
When triton-ascend is unavailable, falls back to the pure torch reference.
"""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ops.triton.fast_launch import fast_launch
from vllm_ascend.ops.triton.triton_utils import (
    get_vectorcore_num,
    init_device_properties_triton,
)


@triton.jit
def rwkv7_mix6_fwd_kernel(
    x,
    delta,
    x_r,
    x_w,
    x_k,
    x_v,
    x_a,
    x_g,
    xr,
    xw,
    xk,
    xv,
    xa,
    xg,
    numel,
    hidden_size,
    num_blocks,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused RWKV7 mix6 kernel.

    Computes 6 output tensors where each is: x + delta * x_i
    for i in {r, w, k, v, a, g}.

    The kernel is launched with a physical grid bounded by the number of
    programs available on the device; a grid-stride loop over `num_blocks`
    covers every logical block regardless of the physical grid size.

    Args:
        x: hidden_states tensor of shape [numel]
        delta: delta tensor of shape [numel]
        x_r/x_w/x_k/x_v/x_a/x_g: mixing tensors of shape [hidden_size]
        xr/xw/xk/xv/xa/xg: output tensors of shape [numel]
        numel: total number of elements (batch * seq * hidden_size)
        hidden_size: last dimension size
        num_blocks: total number of logical blocks (ceil(numel / BLOCK_SIZE))
        BLOCK_SIZE: triton block size
    """
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0)
    for block in tl.range(pid, num_blocks, stride):
        offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < numel
        cols = offsets % hidden_size

        x_vals = tl.load(x + offsets, mask=mask, other=0).to(tl.float32)
        delta_vals = tl.load(delta + offsets, mask=mask, other=0).to(tl.float32)

        x_r_vals = tl.load(x_r + cols, mask=mask, other=0).to(tl.float32)
        x_w_vals = tl.load(x_w + cols, mask=mask, other=0).to(tl.float32)
        x_k_vals = tl.load(x_k + cols, mask=mask, other=0).to(tl.float32)
        x_v_vals = tl.load(x_v + cols, mask=mask, other=0).to(tl.float32)
        x_a_vals = tl.load(x_a + cols, mask=mask, other=0).to(tl.float32)
        x_g_vals = tl.load(x_g + cols, mask=mask, other=0).to(tl.float32)

        tl.store(xr + offsets, x_vals + delta_vals * x_r_vals, mask=mask)
        tl.store(xw + offsets, x_vals + delta_vals * x_w_vals, mask=mask)
        tl.store(xk + offsets, x_vals + delta_vals * x_k_vals, mask=mask)
        tl.store(xv + offsets, x_vals + delta_vals * x_v_vals, mask=mask)
        tl.store(xa + offsets, x_vals + delta_vals * x_a_vals, mask=mask)
        tl.store(xg + offsets, x_vals + delta_vals * x_g_vals, mask=mask)


@triton.jit
def rwkv7_mix6_tiled_fwd_kernel(
    x,
    delta,
    cached,
    x_r,
    x_w,
    x_k,
    x_v,
    x_a,
    x_g,
    xr,
    xw,
    xk,
    xv,
    xa,
    xg,
    num_blocks,
    HIDDEN_SIZE: tl.constexpr,
    BLOCKS_PER_ROW: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    FUSE_DELTA: tl.constexpr,
):
    """Row-tiled variant for any HIDDEN_SIZE that is a multiple of BLOCK_SIZE.

    The generic kernel recovers the mixing-vector column with an integer
    modulo of the flat element index (``offsets % hidden_size``). That modulo
    is a per-element vector integer division on the vector core and on
    910B/A2 it dominates the kernel: measured for H=2560 at B=128, one layer
    launch costs 671us on the modulo path versus 87us here, i.e. ~11x. When
    HIDDEN_SIZE % BLOCK_SIZE == 0 the column of a flat index collapses to
    ``(block % BLOCKS_PER_ROW) * BLOCK_SIZE + arange`` -- two scalar ops.
    """
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0)
    cols_in_block = tl.arange(0, BLOCK_SIZE)
    for block in tl.range(pid, num_blocks, stride):
        row = block // BLOCKS_PER_ROW
        column_start = (block % BLOCKS_PER_ROW) * BLOCK_SIZE
        offsets = row * HIDDEN_SIZE + column_start + cols_in_block
        cols = column_start + cols_in_block

        x_vals = tl.load(x + offsets).to(tl.float32)
        if FUSE_DELTA:
            # rwkv7_delta in-register, rounding points included: the standalone
            # kernel rounds the fp32 state to the hidden dtype *before* the
            # subtraction and rounds the difference again on the way out.
            cached_vals = tl.load(cached + offsets).to(tl.float32)
            cached_vals = cached_vals.to(x.dtype.element_ty).to(tl.float32)
            delta_vals = (cached_vals - x_vals).to(x.dtype.element_ty).to(tl.float32)
        else:
            delta_vals = tl.load(delta + offsets).to(tl.float32)

        x_r_vals = tl.load(x_r + cols).to(tl.float32)
        x_w_vals = tl.load(x_w + cols).to(tl.float32)
        x_k_vals = tl.load(x_k + cols).to(tl.float32)
        x_v_vals = tl.load(x_v + cols).to(tl.float32)
        x_a_vals = tl.load(x_a + cols).to(tl.float32)
        x_g_vals = tl.load(x_g + cols).to(tl.float32)

        tl.store(xr + offsets, x_vals + delta_vals * x_r_vals)
        tl.store(xw + offsets, x_vals + delta_vals * x_w_vals)
        tl.store(xk + offsets, x_vals + delta_vals * x_k_vals)
        tl.store(xv + offsets, x_vals + delta_vals * x_v_vals)
        tl.store(xa + offsets, x_vals + delta_vals * x_a_vals)
        tl.store(xg + offsets, x_vals + delta_vals * x_g_vals)


@triton.jit
def rwkv7_mix6_row_fwd_kernel(
    x,
    delta,
    x_r,
    x_w,
    x_k,
    x_v,
    x_a,
    x_g,
    xr,
    xw,
    xk,
    xv,
    xa,
    xg,
    num_blocks,
    HIDDEN_SIZE: tl.constexpr,
    BLOCKS_PER_ROW: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Use compile-time row geometry for aligned 1024-element blocks."""
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0)
    cols_in_block = tl.arange(0, BLOCK_SIZE)
    for block in tl.range(pid, num_blocks, stride):
        row = block // BLOCKS_PER_ROW
        column_start = (block % BLOCKS_PER_ROW) * BLOCK_SIZE
        offsets = row * HIDDEN_SIZE + column_start + cols_in_block
        cols = column_start + cols_in_block

        x_vals = tl.load(x + offsets).to(tl.float32)
        delta_vals = tl.load(delta + offsets).to(tl.float32)
        x_r_vals = tl.load(x_r + cols).to(tl.float32)
        x_w_vals = tl.load(x_w + cols).to(tl.float32)
        x_k_vals = tl.load(x_k + cols).to(tl.float32)
        x_v_vals = tl.load(x_v + cols).to(tl.float32)
        x_a_vals = tl.load(x_a + cols).to(tl.float32)
        x_g_vals = tl.load(x_g + cols).to(tl.float32)

        tl.store(xr + offsets, x_vals + delta_vals * x_r_vals)
        tl.store(xw + offsets, x_vals + delta_vals * x_w_vals)
        tl.store(xk + offsets, x_vals + delta_vals * x_k_vals)
        tl.store(xv + offsets, x_vals + delta_vals * x_v_vals)
        tl.store(xa + offsets, x_vals + delta_vals * x_a_vals)
        tl.store(xg + offsets, x_vals + delta_vals * x_g_vals)


def _pick_tile_size(hidden_size: int) -> int:
    """Largest power-of-two tile (<=1024) that divides ``hidden_size``.

    Returns 0 when no tile of at least 128 elements divides the row width, in
    which case the caller keeps the masked generic kernel.
    """
    tile = 1024
    while tile >= 128:
        if hidden_size % tile == 0:
            return tile
        tile //= 2
    return 0


def rwkv7_mix6_reference(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    x_r: torch.Tensor,
    x_w: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    x_a: torch.Tensor,
    x_g: torch.Tensor,
    cached: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """
    Pure torch reference implementation of RWKV7 mix6.

    Computes: xr = hidden_states + delta * x_r (same for other tensors)
    """
    xr = hidden_states.addcmul(delta, x_r)
    xw = hidden_states.addcmul(delta, x_w)
    xk = hidden_states.addcmul(delta, x_k)
    xv = hidden_states.addcmul(delta, x_v)
    xa = hidden_states.addcmul(delta, x_a)
    xg = hidden_states.addcmul(delta, x_g)
    return xr, xw, xk, xv, xa, xg


def rwkv7_mix6(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    x_r: torch.Tensor,
    x_w: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    x_a: torch.Tensor,
    x_g: torch.Tensor,
    cached: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """
    RWKV7 mix6 operation.

    Fuses 6 mixing operations: xr = hidden_states + delta * x_r (and similar).

    This function provides acceleration via triton-ascend kernel on NPU.
    When triton-ascend is unavailable or conditions are not met, falls back
    to the pure torch reference implementation.

    Args:
        hidden_states: Tensor of shape [batch, seq, hidden_size] (3D) or
                       [batch*seq, hidden_size] (2D, flattened)
        delta: Tensor of same shape as hidden_states
        x_r, x_w, x_k, x_v, x_a, x_g: Mixing vectors of shape [hidden_size]

    Returns:
        Tuple of 6 tensors, each of same shape as hidden_states:
        (xr, xw, xk, xv, xa, xg)
    """
    shift_source = delta if delta is not None else cached
    if shift_source is None:
        raise ValueError("one of `delta` or `cached` must be provided.")
    if hidden_states.shape != shift_source.shape:
        raise ValueError(
            "`hidden_states` and the shift source must have the same shape, got "
            f"{hidden_states.shape} and {shift_source.shape}."
        )
    if cached is not None and cached.dtype not in (
        torch.float32,
        torch.bfloat16,
        torch.float16,
    ):
        raise ValueError(f"`cached` must be a float tensor, got {cached.dtype}.")

    # Store original shape for 3D restoration after triton kernel
    original_shape = hidden_states.shape
    is_3d = hidden_states.ndim == 3

    # Flatten 3D to 2D for triton kernel (which expects [batch*seq, hidden])
    if is_3d:
        hidden_states = hidden_states.flatten(0, 1)
        if cached is not None:
            cached = cached.flatten(0, 1)
        delta = delta.flatten(0, 1) if delta is not None else None

    # Fall back to reference when triton-ascend is unavailable or device is not suitable
    if (
        not HAS_TRITON
        or hidden_states.device.type not in ("npu", "cuda")
        or hidden_states.numel() == 0
        or not hidden_states.is_contiguous()
        or (cached is None and (delta is None or not delta.is_contiguous()))
        or (cached is not None and not cached.is_contiguous())
    ):
        ref_delta = (
            delta
            if cached is None
            else cached.to(hidden_states.dtype) - hidden_states
        )
        xr, xw, xk, xv, xa, xg = rwkv7_mix6_reference(
            hidden_states=hidden_states,
            delta=ref_delta,
            x_r=x_r,
            x_w=x_w,
            x_k=x_k,
            x_v=x_v,
            x_a=x_a,
            x_g=x_g,
        )
        # Restore 3D shape if input was 3D (consistent with triton path)
        if is_3d:
            xr = xr.view(original_shape)
            xw = xw.view(original_shape)
            xk = xk.view(original_shape)
            xv = xv.view(original_shape)
            xa = xa.view(original_shape)
            xg = xg.view(original_shape)
        return xr, xw, xk, xv, xa, xg

    numel = hidden_states.numel()
    hidden_size = hidden_states.shape[-1]
    # Only the row-tiled kernel below carries the fused shift-delta branch; on
    # every other launch path materialise `delta` so the arithmetic (and the
    # bf16 rounding of the standalone `rwkv7_delta`) stays identical.
    row_path = (
        hidden_states.device.type == "npu"
        and hidden_size >= 1024
        and hidden_size % 1024 == 0
    )
    tiled_path = (
        hidden_states.device.type == "npu" and _pick_tile_size(hidden_size) > 0
    )
    if cached is not None and (row_path or not tiled_path):
        delta = cached.to(hidden_states.dtype) - hidden_states
        cached = None
    output_dtype = hidden_states.dtype
    xr = torch.empty_like(hidden_states, dtype=output_dtype)
    xw = torch.empty_like(hidden_states, dtype=output_dtype)
    xk = torch.empty_like(hidden_states, dtype=output_dtype)
    xv = torch.empty_like(hidden_states, dtype=output_dtype)
    xa = torch.empty_like(hidden_states, dtype=output_dtype)
    xg = torch.empty_like(hidden_states, dtype=output_dtype)

    block_size = min(2048, triton.next_power_of_2(hidden_size))
    num_warps = 4 if block_size <= 1024 else 8
    num_blocks = triton.cdiv(numel, block_size)

    # Bound the physical launch grid on NPU by the device vector-core count and
    # cover the remaining logical blocks with a kernel-internal grid-stride
    # loop. CUDA keeps a one-program-per-block grid, which the stride loop
    # degenerates to when stride == num_blocks.
    if hidden_states.device.type == "npu":
        init_device_properties_triton()
        grid_size = min(num_blocks, get_vectorcore_num())
    else:
        grid_size = num_blocks
    grid = (grid_size,)

    if (
        hidden_states.device.type == "npu"
        and hidden_size >= 1024
        and hidden_size % 1024 == 0
    ):
        row_block_size = 1024
        row_num_blocks = triton.cdiv(numel, row_block_size)
        row_grid = (min(row_num_blocks, get_vectorcore_num()),)
        fast_launch(
            rwkv7_mix6_row_fwd_kernel,
            row_grid,
            (
                hidden_states,
                delta,
                x_r,
                x_w,
                x_k,
                x_v,
                x_a,
                x_g,
                xr,
                xw,
                xk,
                xv,
                xa,
                xg,
                row_num_blocks,
                hidden_size,
                hidden_size // row_block_size,
                row_block_size,
            ),
            num_warps=4,
        )
    elif (
        hidden_states.device.type == "npu"
        and _pick_tile_size(hidden_size) > 0
        and (cached is not None or delta is not None)
    ):
        # Generic row-tiled path: any hidden_size that is a multiple of a
        # reasonably sized power of two. This covers the model widths the
        # 1024-only branch above misses (H=2560 -> BLOCK=512), where the
        # fall-through generic kernel pays a per-element integer modulo and
        # runs an order of magnitude slower.
        tile = _pick_tile_size(hidden_size)
        tiled_num_blocks = numel // tile
        tiled_grid = (min(tiled_num_blocks, get_vectorcore_num()),)
        fast_launch(
            rwkv7_mix6_tiled_fwd_kernel,
            tiled_grid,
            (
                hidden_states,
                hidden_states if delta is None else delta,
                hidden_states if cached is None else cached,
                x_r,
                x_w,
                x_k,
                x_v,
                x_a,
                x_g,
                xr,
                xw,
                xk,
                xv,
                xa,
                xg,
                tiled_num_blocks,
                hidden_size,
                hidden_size // tile,
                tile,
                cached is not None,
            ),
            num_warps=4,
        )
    else:
        fast_launch(
            rwkv7_mix6_fwd_kernel,
            grid,
            (
                hidden_states,
                delta,
                x_r,
                x_w,
                x_k,
                x_v,
                x_a,
                x_g,
                xr,
                xw,
                xk,
                xv,
                xa,
                xg,
                numel,
                hidden_size,
                num_blocks,
                block_size,
            ),
            num_warps=num_warps,
        )
    if is_3d:
        xr = xr.view(original_shape)
        xw = xw.view(original_shape)
        xk = xk.view(original_shape)
        xv = xv.view(original_shape)
        xa = xa.view(original_shape)
        xg = xg.view(original_shape)
    return xr, xw, xk, xv, xa, xg
