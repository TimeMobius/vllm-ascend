# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Batched LayerNorm (optionally fused with the residual add) for RWKV7 decode.

Upstream the decode block runs, once per layer,

    hidden = residual + attn_out
    ffn_input = ffn_norm(hidden)

and

    attn_input = attn_norm(residual)

On Ascend each ``nn.LayerNorm`` call is four device kernels (input dtype
cast, the norm itself and the two mean/rstd side outputs) plus a separate
residual add, so the norm chain costs nine launches per layer even though the
tensors are tiny.  The kernel here performs the residual add, the fp32
normalisation and the bf16 store in a single launch and, when the residual is
fused, also emits the bf16 sum that the next residual add needs.

The arithmetic mirrors the eager chain: the residual sum is rounded to the
hidden dtype before normalisation, mean/variance are accumulated in fp32 and
the affine transform is applied in fp32 before the single bf16 rounding.
"""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

_NORM_MAX_BLOCK = 8192


@triton.jit
def rwkv7_norm_fwd_kernel(
    x1,
    x2,
    weight,
    bias,
    y_out,
    sum_out,
    eps,
    n_rows,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_ADD: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    offsets = tl.arange(0, BLOCK)
    mask = offsets < H
    base = row * H

    if HAS_ADD:
        v1 = tl.load(x1 + base + offsets, mask=mask, other=0.0).to(tl.float32)
        v2 = tl.load(x2 + base + offsets, mask=mask, other=0.0).to(tl.float32)
        # Round the residual sum to the activation dtype first: the eager path
        # materialises it as a separate tensor that the norm consumes.
        summed = (v1 + v2).to(x1.dtype.element_ty).to(tl.float32)
        tl.store(sum_out + base + offsets, summed.to(y_out.dtype.element_ty), mask=mask)
    else:
        summed = tl.load(x1 + base + offsets, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(tl.where(mask, summed, 0.0), axis=0) / H
    centered = tl.where(mask, summed - mean, 0.0)
    var = tl.sum(centered * centered, axis=0) / H
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight + offsets, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(bias + offsets, mask=mask, other=0.0).to(tl.float32)
    out = (centered * rstd) * w + b
    tl.store(y_out + base + offsets, out, mask=mask)


def _norm_usable(x1: torch.Tensor) -> bool:
    if not HAS_TRITON:
        return False
    if x1.device.type not in ("npu", "cuda"):
        return False
    if not x1.is_contiguous() or x1.dim() != 2:
        return False
    if x1.dtype not in (torch.bfloat16, torch.float16):
        return False
    if x1.shape[0] == 0:
        return False
    size = x1.shape[-1]
    return 0 < size <= _NORM_MAX_BLOCK


def rwkv7_norm_reference(
    x1: torch.Tensor,
    x2: torch.Tensor | None,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if x2 is None:
        hidden = x1
    else:
        hidden = x1 + x2
    norm = torch.nn.functional.layer_norm(
        hidden,
        normalized_shape=hidden.shape[-1:],
        weight=weight,
        bias=bias,
        eps=eps,
    )
    return norm, hidden


def rwkv7_norm(
    x1: torch.Tensor,
    x2: torch.Tensor | None,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``layer_norm(x1 + x2)`` (add fused when ``x2`` is given).

    Returns ``(normalised, hidden)`` where ``hidden`` is the bf16 residual sum
    (``None`` when no add was requested).
    """
    has_add = x2 is not None
    if not _norm_usable(x1) or weight.dtype != x1.dtype or bias.dtype != x1.dtype:
        return rwkv7_norm_reference(x1, x2, weight, bias, eps)
    if has_add and (
        x2.shape != x1.shape
        or x2.dtype != x1.dtype
        or not x2.is_contiguous()
        or not _norm_usable(x2)
    ):
        return rwkv7_norm_reference(x1, x2, weight, bias, eps)
    if weight.numel() != x1.shape[-1] or bias.numel() != x1.shape[-1]:
        return rwkv7_norm_reference(x1, x2, weight, bias, eps)

    n_rows, hidden_size = x1.shape
    y_out = torch.empty_like(x1)
    sum_out = torch.empty_like(x1) if has_add else y_out
    block = triton.next_power_of_2(hidden_size)
    rwkv7_norm_fwd_kernel[(n_rows,)](
        x1=x1,
        x2=x2 if has_add else x1,
        weight=weight,
        bias=bias,
        y_out=y_out,
        sum_out=sum_out,
        eps=eps,
        n_rows=n_rows,
        H=hidden_size,
        BLOCK=block,
        HAS_ADD=has_add,
        num_warps=8 if block > 512 else 4,
    )
    return y_out, (sum_out if has_add else None)
