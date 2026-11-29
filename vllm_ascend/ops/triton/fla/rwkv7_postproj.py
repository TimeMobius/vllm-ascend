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
"""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ops.triton.triton_utils import (
    get_vectorcore_num,
    init_device_properties_triton,
)

_ELEMENTWISE_BLOCK = 1024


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
        tl.store(w_out + offsets, w_sig * scale, mask=mask)
        tl.store(a_out + offsets, a_sig, mask=mask)

        if HAS_V:
            p_vals = tl.load(v_pre + offsets, mask=mask, other=0.0).to(tl.float32)
            v_vals = tl.load(v + offsets, mask=mask, other=0.0).to(tl.float32)
            f_vals = tl.load(v_first + offsets, mask=mask, other=0.0).to(tl.float32)
            v_sig = 1.0 / (1.0 + tl.exp(-p_vals))
            v_sig = v_sig.to(tl.bfloat16).to(tl.float32)
            tl.store(
                v_out + offsets,
                v_vals + v_sig * (f_vals - v_vals),
                mask=mask,
            )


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


def _launch_grid(numel: int) -> tuple[int, int]:
    num_blocks = (numel + _ELEMENTWISE_BLOCK - 1) // _ELEMENTWISE_BLOCK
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fused LoRA gate activation chain for one decoder layer."""
    has_v = v_pre is not None
    usable = _triton_usable(w_pre, a_pre)
    if has_v:
        usable = usable and _triton_usable(v_pre, v, v_first)
        usable = usable and v_pre.shape == w_pre.shape == v.shape == v_first.shape
    if not usable:
        return rwkv7_gates_reference(w_pre, a_pre, v_pre, v, v_first, scale)

    w_out = torch.empty_like(w_pre)
    a_out = torch.empty_like(a_pre)
    v_out = torch.empty_like(v) if has_v else None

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
    grid, _ = _launch_grid(flat.numel())
    rwkv7_sqrelu_fwd_kernel[(grid,)](
        x=flat,
        out=out,
        numel=flat.numel(),
        BLOCK_SIZE=_ELEMENTWISE_BLOCK,
        num_warps=4,
    )
    return out.view(x.shape)
