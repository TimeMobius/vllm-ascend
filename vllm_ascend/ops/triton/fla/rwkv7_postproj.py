# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Fused RWKV7 decode post-projection elementwise kernels.

The decode projection path computes, once per layer,

    w = LOG_DECAY_SCALE * sigmoid(w_lora(xw))          # bf16
    a = sigmoid(a_lora(xa))                            # bf16
    v = lerp(v_proj, v_first, sigmoid(v_lora(xv)))     # bf16, layers > 0

and then upcasts ``r``, ``w``, ``k``, ``a`` and ``v`` to fp32 because the
recurrent and epilogue kernels consume fp32 activations.  On Ascend that is
five elementwise launches plus five cast launches per layer, and at decode
batch sizes each of them is dispatch-bound.

``rwkv7_gates`` folds the activation chain into one launch and
``rwkv7_cast4`` folds four of the casts into one launch.  Both kernels keep
every rounding point of the reference chain (the sigmoid result is rounded
to bf16 before the decay scale / lerp arithmetic, exactly like the eager
chain) so the tensors handed to the fused kernels are bit-identical to the
unfused path.

``rwkv7_sqrelu`` fuses the FFN activation ``relu(x) ** 2``, which upstream
emits as two launches.

``rwkv7_delta`` and ``rwkv7_shift_addcmul`` fold the per-layer token-shift
arithmetic: ``delta = bf16(cached) - hidden`` is two launches, and the FFN
variant adds ``hidden + delta * x_k`` on top of it for three.  Both keep the
bf16 rounding point of the eager chain, so ``mix6`` and the FFN keep seeing
the same delta values.
"""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ops.triton.triton_utils import (
    get_vectorcore_num,
    init_device_properties_triton,
)

_ELEMENTWISE_BLOCK = 1024
# The FFN activation is a pure 1-read/1-write pass over [tokens, intermediate]
# (85 MiB per launch at 4096 tokens), so its throughput is a vector width
# question, not an arithmetic one. 8192 elements per program loop iteration
# measured 1587 GB/s against 544 GB/s at 1024; 16384 does not compile (the
# kernel needs 2.64 Mbit of UB while 1.57 Mbit are available, because the fp32
# load buffer, the store buffer and the compiler's multi-buffering all scale
# with the block). It is deliberately not the shared _ELEMENTWISE_BLOCK: the
# gates/cast4 kernels carry up to six tensors per program and would overflow
# UB at this width.
_SQRELU_BLOCK = 8192


@triton.jit
def rwkv7_gates_fwd_kernel(
    w_pre,
    a_pre,
    v_pre,
    v,
    v_first,
    w_out,
    a_out,
    v_out,
    numel,
    scale,
    HAS_V: tl.constexpr,
    OUT_FP32: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """w = scale * sigmoid(w_pre); a = sigmoid(a_pre); v = lerp(v, v_first, sigmoid(v_pre)).

    All inputs/outputs are flat contiguous tensors of ``numel`` elements.
    The bf16 output pointers reproduce the reference dtype rounding; the
    sigmoid result is rounded to bf16 before the scaling/lerp arithmetic so
    the fused chain matches the eager chain bit for bit.
    """
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0)
    num_blocks = (numel + BLOCK_SIZE - 1) // BLOCK_SIZE
    for block in tl.range(pid, num_blocks, stride):
        offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < numel

        w_vals = tl.load(w_pre + offsets, mask=mask, other=0.0).to(tl.float32)
        a_vals = tl.load(a_pre + offsets, mask=mask, other=0.0).to(tl.float32)
        w_sig = 1.0 / (1.0 + tl.exp(-w_vals))
        w_sig = w_sig.to(tl.bfloat16).to(tl.float32)
        a_sig = 1.0 / (1.0 + tl.exp(-a_vals))
        if OUT_FP32:
            # fp32 outputs keep the bf16 rounding the bf16 buffers used to
            # apply, so the values match the two-kernel chain exactly while the
            # bf16 write + fp32 re-read (rwkv7_cast4) disappear.
            tl.store(
                w_out + offsets,
                (w_sig * scale).to(tl.bfloat16).to(tl.float32),
                mask=mask,
            )
            tl.store(a_out + offsets, a_sig.to(tl.bfloat16).to(tl.float32), mask=mask)
        else:
            tl.store(w_out + offsets, w_sig * scale, mask=mask)
            tl.store(a_out + offsets, a_sig, mask=mask)

        if HAS_V:
            p_vals = tl.load(v_pre + offsets, mask=mask, other=0.0).to(tl.float32)
            v_vals = tl.load(v + offsets, mask=mask, other=0.0).to(tl.float32)
            f_vals = tl.load(v_first + offsets, mask=mask, other=0.0).to(tl.float32)
            v_sig = 1.0 / (1.0 + tl.exp(-p_vals))
            v_sig = v_sig.to(tl.bfloat16).to(tl.float32)
            b_lerp = v_vals + v_sig * (f_vals - v_vals)
            if OUT_FP32:
                b_lerp = b_lerp.to(tl.bfloat16).to(tl.float32)
            tl.store(v_out + offsets, b_lerp, mask=mask)


@triton.jit
def rwkv7_cast4_fwd_kernel(
    r,
    w,
    a,
    v,
    r_out,
    w_out,
    a_out,
    v_out,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    """Upcast four same-shape activations to fp32 in one launch."""
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0)
    num_blocks = (numel + BLOCK_SIZE - 1) // BLOCK_SIZE
    for block in tl.range(pid, num_blocks, stride):
        offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < numel
        tl.store(
            r_out + offsets,
            tl.load(r + offsets, mask=mask, other=0.0).to(tl.float32),
            mask=mask,
        )
        tl.store(
            w_out + offsets,
            tl.load(w + offsets, mask=mask, other=0.0).to(tl.float32),
            mask=mask,
        )
        tl.store(
            a_out + offsets,
            tl.load(a + offsets, mask=mask, other=0.0).to(tl.float32),
            mask=mask,
        )
        tl.store(
            v_out + offsets,
            tl.load(v + offsets, mask=mask, other=0.0).to(tl.float32),
            mask=mask,
        )


@triton.jit
def rwkv7_sqrelu_fwd_kernel(x, out, numel, BLOCK_SIZE: tl.constexpr):
    """y = relu(x) ** 2 for a flat contiguous tensor."""
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0)
    num_blocks = (numel + BLOCK_SIZE - 1) // BLOCK_SIZE
    for block in tl.range(pid, num_blocks, stride):
        offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < numel
        vals = tl.load(x + offsets, mask=mask, other=0.0).to(tl.float32)
        vals = tl.maximum(vals, 0.0)
        tl.store(out + offsets, vals * vals, mask=mask)


@triton.jit
def rwkv7_delta_fwd_kernel(cached, hidden, out, numel, BLOCK_SIZE: tl.constexpr):
    """delta = round_hidden_dtype(cached_fp32 - hidden)."""
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0)
    num_blocks = (numel + BLOCK_SIZE - 1) // BLOCK_SIZE
    for block in tl.range(pid, num_blocks, stride):
        offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < numel
        cached_vals = tl.load(cached + offsets, mask=mask, other=0.0).to(tl.float32)
        # The eager chain rounds the fp32 state to the hidden dtype before the
        # subtraction; keep that rounding so delta matches bit for bit.
        cached_vals = cached_vals.to(hidden.dtype.element_ty).to(tl.float32)
        hidden_vals = tl.load(hidden + offsets, mask=mask, other=0.0).to(tl.float32)
        delta = (cached_vals - hidden_vals).to(hidden.dtype.element_ty)
        tl.store(out + offsets, delta, mask=mask)


@triton.jit
def rwkv7_shift_addcmul_fwd_kernel(
    cached,
    hidden,
    x_k,
    out,
    num_blocks,
    HIDDEN_SIZE: tl.constexpr,
    BLOCKS_PER_ROW: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """mixed = hidden + round_hidden_dtype(cached_fp32 - hidden) * x_k."""
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0)
    cols_in_block = tl.arange(0, BLOCK_SIZE)
    for block in tl.range(pid, num_blocks, stride):
        row = block // BLOCKS_PER_ROW
        column_start = (block % BLOCKS_PER_ROW) * BLOCK_SIZE
        offsets = row * HIDDEN_SIZE + column_start + cols_in_block
        cols = column_start + cols_in_block
        cached_vals = tl.load(cached + offsets).to(tl.float32)
        cached_vals = cached_vals.to(hidden.dtype.element_ty).to(tl.float32)
        hidden_vals = tl.load(hidden + offsets).to(tl.float32)
        xk_vals = tl.load(x_k + cols).to(tl.float32)
        delta = (cached_vals - hidden_vals).to(hidden.dtype.element_ty).to(tl.float32)
        tl.store(out + offsets, hidden_vals + delta * xk_vals)


def _triton_usable(*tensors: torch.Tensor | None) -> bool:
    if not HAS_TRITON:
        return False
    for tensor in tensors:
        if tensor is None:
            continue
        if tensor.device.type not in ("npu", "cuda"):
            return False
        if not tensor.is_contiguous():
            return False
        if tensor.numel() == 0:
            return False
        if tensor.dtype not in (torch.bfloat16, torch.float16):
            return False
    return True


def _pick_row_tile(hidden_size: int) -> int:
    """Largest power-of-two tile (<=1024) that divides ``hidden_size``.

    The FFN shift kernel broadcasts ``x_k`` per column; a row-tiled geometry
    keeps the column index free of the per-element integer modulo that
    dominates the flat kernel on Ascend (see ``rwkv7_mix6``).  Returns 0 when
    no tile of at least 128 elements divides the row width.
    """
    tile = 1024
    while tile >= 128:
        if hidden_size % tile == 0:
            return tile
        tile //= 2
    return 0


def _launch_grid(numel: int, block: int = _ELEMENTWISE_BLOCK) -> tuple[int, int]:
    num_blocks = (numel + block - 1) // block
    init_device_properties_triton()
    return min(num_blocks, get_vectorcore_num()), num_blocks


def rwkv7_gates_reference(
    w_pre: torch.Tensor,
    a_pre: torch.Tensor,
    v_pre: torch.Tensor | None,
    v: torch.Tensor | None,
    v_first: torch.Tensor | None,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    w = w_pre.sigmoid() * scale
    a = a_pre.sigmoid()
    v_out = None if v_pre is None else torch.lerp(v, v_first, v_pre.sigmoid())
    return w, a, v_out


def rwkv7_gates(
    w_pre: torch.Tensor,
    a_pre: torch.Tensor,
    v_pre: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    v_first: torch.Tensor | None = None,
    scale: float = 1.0,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fused LoRA gate activation chain for one decoder layer.

    ``out_dtype=torch.float32`` emits the same values (the bf16 rounding the
    bf16 buffers apply is reproduced in-kernel) so a caller that only feeds
    fp32 consumers -- the fused decode kernel -- can skip ``rwkv7_cast4``.
    """
    has_v = v_pre is not None
    usable = _triton_usable(w_pre, a_pre)
    if has_v:
        usable = usable and _triton_usable(v_pre, v, v_first)
        usable = usable and v_pre.shape == w_pre.shape == v.shape == v_first.shape
    if not usable:
        return rwkv7_gates_reference(w_pre, a_pre, v_pre, v, v_first, scale)

    w_out = torch.empty_like(w_pre, dtype=out_dtype)
    a_out = torch.empty_like(a_pre, dtype=out_dtype)
    v_out = torch.empty_like(v, dtype=out_dtype) if has_v else None

    numel = w_pre.numel()
    grid, _ = _launch_grid(numel)
    rwkv7_gates_fwd_kernel[(grid,)](
        w_pre=w_pre,
        a_pre=a_pre,
        v_pre=v_pre if has_v else w_pre,
        v=v if has_v else w_pre,
        v_first=v_first if has_v else w_pre,
        w_out=w_out,
        a_out=a_out,
        v_out=v_out if has_v else w_out,
        numel=numel,
        scale=scale,
        HAS_V=has_v,
        OUT_FP32=out_dtype == torch.float32,
        BLOCK_SIZE=_ELEMENTWISE_BLOCK,
        num_warps=4,
    )
    return w_out, a_out, v_out


def rwkv7_cast4_reference(
    r: torch.Tensor,
    w: torch.Tensor,
    a: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    return (
        r.to(torch.float32),
        w.to(torch.float32),
        a.to(torch.float32),
        v.to(torch.float32),
    )


def rwkv7_cast4(
    r: torch.Tensor,
    w: torch.Tensor,
    a: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Upcast four same-shape decoder activations to fp32 in one launch."""
    numel = r.numel()
    if (
        not _triton_usable(r, w, a, v)
        or w.numel() != numel
        or a.numel() != numel
        or v.numel() != numel
    ):
        return rwkv7_cast4_reference(r, w, a, v)

    out = tuple(torch.empty_like(r, dtype=torch.float32) for _ in range(4))
    grid, _ = _launch_grid(numel)
    rwkv7_cast4_fwd_kernel[(grid,)](
        r=r,
        w=w,
        a=a,
        v=v,
        r_out=out[0],
        w_out=out[1],
        a_out=out[2],
        v_out=out[3],
        numel=numel,
        BLOCK_SIZE=_ELEMENTWISE_BLOCK,
        num_warps=4,
    )
    return out


def rwkv7_sqrelu_reference(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x).square()


def rwkv7_sqrelu(x: torch.Tensor) -> torch.Tensor:
    """Fused ``relu(x) ** 2`` used by the RWKV7 FFN."""
    if not _triton_usable(x):
        return rwkv7_sqrelu_reference(x)
    flat = x.reshape(-1)
    out = torch.empty_like(flat)
    grid, _ = _launch_grid(flat.numel(), _SQRELU_BLOCK)
    rwkv7_sqrelu_fwd_kernel[(grid,)](
        x=flat,
        out=out,
        numel=flat.numel(),
        BLOCK_SIZE=_SQRELU_BLOCK,
        num_warps=4,
    )
    return out.view(x.shape)


def rwkv7_delta_reference(cached: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
    return cached.to(hidden.dtype) - hidden


def rwkv7_delta(cached: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
    """Fused ``cached.to(hidden.dtype) - hidden`` for the token shift."""
    if (
        not _triton_usable(hidden)
        or cached.device != hidden.device
        or cached.dtype != torch.float32
        or not cached.is_contiguous()
        or cached.numel() != hidden.numel()
    ):
        return rwkv7_delta_reference(cached, hidden)
    out = torch.empty_like(hidden)
    numel = hidden.numel()
    grid, _ = _launch_grid(numel)
    rwkv7_delta_fwd_kernel[(grid,)](
        cached=cached,
        hidden=hidden,
        out=out,
        numel=numel,
        BLOCK_SIZE=_ELEMENTWISE_BLOCK,
        num_warps=4,
    )
    return out


def rwkv7_shift_addcmul_reference(
    cached: torch.Tensor, hidden: torch.Tensor, x_k: torch.Tensor
) -> torch.Tensor:
    delta = cached.to(hidden.dtype) - hidden
    return hidden.addcmul(delta, x_k)


def rwkv7_shift_addcmul(
    cached: torch.Tensor, hidden: torch.Tensor, x_k: torch.Tensor
) -> torch.Tensor:
    """Fused ``hidden + (cached.to(dtype) - hidden) * x_k`` (FFN token shift)."""
    hidden_size = hidden.shape[-1]
    tile = _pick_row_tile(hidden_size)
    if (
        hidden.dim() != 2
        or tile == 0
        or not _triton_usable(hidden, x_k)
        or x_k.numel() != hidden_size
        or cached.device != hidden.device
        or cached.dtype != torch.float32
        or not cached.is_contiguous()
        or cached.numel() != hidden.numel()
        or hidden.numel() % tile != 0
    ):
        return rwkv7_shift_addcmul_reference(cached, hidden, x_k)
    out = torch.empty_like(hidden)
    num_blocks = hidden.numel() // tile
    init_device_properties_triton()
    grid = (min(num_blocks, get_vectorcore_num()),)
    rwkv7_shift_addcmul_fwd_kernel[grid](
        cached=cached,
        hidden=hidden,
        x_k=x_k,
        out=out,
        num_blocks=num_blocks,
        HIDDEN_SIZE=hidden_size,
        BLOCKS_PER_ROW=hidden_size // tile,
        BLOCK_SIZE=tile,
        num_warps=4,
    )
    return out
