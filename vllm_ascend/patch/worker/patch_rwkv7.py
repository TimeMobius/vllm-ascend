#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""
RWKV7 Ascend patch — integrates Triton-Ascend kernels into upstream RWKV7.

This patch wires the Ascend Triton kernels into the current upstream RWKV7
implementation via the following integration points:

1. Module-level `_rwkv7_recurrent_scan` and `_rwkv7_recurrent_scan_varlen`
   are replaced with versions that dispatch to `fused_recurrent_rwkv7`
   when safe (NPU device, contiguous tensors, valid shapes).

2. `RWKV7Attention._finalize_attention_output` is replaced with a version
   that dispatches to `rwkv7_lnx_rkvres_xg` when safe.

The patch is idempotent and safe:
- When Triton/NPU is unavailable, falls back to exact upstream behavior
- When kernel shapes/dtypes don't match, falls back to exact upstream behavior
- Can be applied multiple times without effect
"""

from __future__ import annotations

import importlib
import os

import torch
import torch.nn.functional as F
from vllm.logger import init_logger

from vllm_ascend import envs as envs_ascend
from vllm_ascend import rwkv7_prefill_graph
from vllm_ascend.profiler.rwkv7_counters import (
    DispatchKind,
    dispatch_fallback,
    dispatch_hit,
)

#: Slot id a captured graph's padding request rows carry: negative marks a row
#: no request occupies, which the SSM scatter skips.
PADDING_SLOT_ID = -1

# Snapshot the resolved RWKV7 config once per process; the dispatch guards read
# this snapshot instead of re-parsing environment variables on each call.
_RWKV7_CONFIG = envs_ascend.resolve_rwkv7_config()

logger = init_logger(__name__)

# Lazy import to avoid hard dependency on Triton when not available
_ascend_ops: object | None = None


def _get_ascend_ops():
    """Lazily import ascend ops to avoid hard dependency."""
    global _ascend_ops
    if _ascend_ops is None:
        try:
            from vllm_ascend.ops.triton.fla import (
                fused_recurrent_rwkv7,
                rwkv7_cast4,
                rwkv7_gates,
                rwkv7_kk_pre,
                rwkv7_kk_recurrent_fused,
                rwkv7_kk_recurrent_matches_kk_pre,
                rwkv7_lnx_rkvres_xg,
                rwkv7_lnx_rkvres_xg_reference,
                rwkv7_lnx_rkvres_xg_with_corr,
                rwkv7_mix6,
            )

            # Use staticmethod to prevent functions from becoming bound methods
            # when accessed via instance. Without this, Python's descriptor
            # protocol would inject an implicit self, causing TypeError like:
            # "got multiple values for argument 'recurrent_output'"
            _ascend_ops = type(
                "AscendOps",
                (),
                {
                    "fused_recurrent_rwkv7": staticmethod(fused_recurrent_rwkv7),
                    "rwkv7_lnx_rkvres_xg": staticmethod(rwkv7_lnx_rkvres_xg),
                    "rwkv7_lnx_rkvres_xg_reference": staticmethod(
                        rwkv7_lnx_rkvres_xg_reference
                    ),
                    "rwkv7_lnx_rkvres_xg_with_corr": staticmethod(
                        rwkv7_lnx_rkvres_xg_with_corr
                    ),
                    "rwkv7_mix6": staticmethod(rwkv7_mix6),
                    "rwkv7_kk_pre": staticmethod(rwkv7_kk_pre),
                    "rwkv7_kk_recurrent_fused": staticmethod(rwkv7_kk_recurrent_fused),
                    "rwkv7_kk_recurrent_matches_kk_pre": staticmethod(
                        rwkv7_kk_recurrent_matches_kk_pre
                    ),
                    "rwkv7_cast4": staticmethod(rwkv7_cast4),
                    "rwkv7_gates": staticmethod(rwkv7_gates),
                    "HAS_TRITON": True,
                },
            )()
        except ImportError:
            _ascend_ops = type(
                "AscendOps",
                (),
                {
                    "fused_recurrent_rwkv7": None,
                    "rwkv7_lnx_rkvres_xg": None,
                    "rwkv7_lnx_rkvres_xg_reference": None,
                    "rwkv7_lnx_rkvres_xg_with_corr": None,
                    "rwkv7_mix6": None,
                    "rwkv7_kk_pre": None,
                    "rwkv7_kk_recurrent_fused": None,
                    "rwkv7_kk_recurrent_matches_kk_pre": None,
                    "rwkv7_cast4": None,
                    "rwkv7_gates": None,
                    "HAS_TRITON": False,
                },
            )()
    return _ascend_ops


def _is_npu_available() -> bool:
    """Check if NPU is available for compute."""
    try:
        return torch.npu.is_available()
    except Exception:
        return False


def _as_fp32(tensor: torch.Tensor) -> torch.Tensor:
    """Return `tensor` as fp32 (no copy when it already is fp32)."""
    return tensor if tensor.dtype == torch.float32 else tensor.float()


def _scan_args_fp32(
    r: torch.Tensor,
    w: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kk: torch.Tensor,
    a: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Operands for the exact PyTorch scan reference.

    The Triton scans upcast every operand in-register, so the fast path may pass
    the hidden dtype through; the reference performs real arithmetic in the
    operand dtype (``torch.exp`` on bf16 rounds), so it must see the upstream
    fp32 operands to stay bit-identical.
    """
    return (
        _as_fp32(r),
        _as_fp32(w),
        _as_fp32(k),
        _as_fp32(v),
        _as_fp32(kk),
        _as_fp32(a),
    )


def _can_use_fused_recurrent(
    r: torch.Tensor,
    w: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kk: torch.Tensor,
    a: torch.Tensor,
) -> bool:
    """Check if fused_recurrent_rwkv7 can be used safely."""
    if (
        envs_ascend.VLLM_ASCEND_RWKV7_DISABLE_TRITON
        or not _RWKV7_CONFIG.recurrent_enabled()
    ):
        return False
    ops = _get_ascend_ops()
    if not ops.HAS_TRITON:
        return False
    if not _is_npu_available():
        return False
    # All inputs must be on NPU
    if r.device.type != "npu":
        return False
    # All inputs must be non-empty and contiguous
    if r.numel() == 0:
        return False
    if not all(t.is_contiguous() for t in [r, w, k, v, kk, a]):
        return False
    # Inputs must be 3D tensors (T, H, K) for single-sequence recurrent scan
    if r.ndim != 3 or w.ndim != 3 or k.ndim != 3 or v.ndim != 3 or kk.ndim != 3 or a.ndim != 3:
        return False
    # Skip Triton for decode path (T=1) where kernel launch overhead dominates
    if r.shape[0] < 4:
        return False
    return True


def _can_use_epilogue_kernel(
    recurrent_output: torch.Tensor,
    r: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r_k: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    g: torch.Tensor,
) -> bool:
    """Check if rwkv7_lnx_rkvres_xg can be used safely."""
    if (
        envs_ascend.VLLM_ASCEND_RWKV7_DISABLE_TRITON
        or not _RWKV7_CONFIG.operator_enabled("epilogue")
    ):
        return False
    ops = _get_ascend_ops()
    if not ops.HAS_TRITON:
        return False
    if not _is_npu_available():
        return False
    # All inputs must be on NPU
    if recurrent_output.device.type != "npu":
        return False
    # Must be non-empty
    if recurrent_output.numel() == 0:
        return False
    # All must be contiguous
    if not all(
        t.is_contiguous()
        for t in [recurrent_output, r, k, v, r_k, weight, bias, g]
    ):
        return False
    # Check shape constraints for epilogue kernel
    # recurrent_output: [num_tokens, num_heads, head_v_dim]
    # r: [num_tokens, num_heads, head_dim]
    # k: [num_tokens, num_heads, head_dim]
    # v: [num_tokens, num_heads, head_v_dim]
    # r_k: [num_heads, head_dim]
    if recurrent_output.ndim != 3 or r.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        return False
    if recurrent_output.shape[:2] != r.shape[:2]:
        return False
    # r_k must have same number of heads as recurrent_output
    if r_k.shape[0] != recurrent_output.shape[1]:
        return False
    return True


def _can_use_mix6_kernel(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    x_r: torch.Tensor,
    x_w: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    x_a: torch.Tensor,
    x_g: torch.Tensor,
) -> bool:
    """Check if rwkv7_mix6 can be used safely."""
    if (
        envs_ascend.VLLM_ASCEND_RWKV7_DISABLE_TRITON
        or not _RWKV7_CONFIG.operator_enabled("mix6")
    ):
        return False
    ops = _get_ascend_ops()
    if not ops.HAS_TRITON:
        return False
    if not _is_npu_available():
        return False
    # All inputs must be on NPU
    if hidden_states.device.type != "npu":
        return False
    # Must be non-empty
    if hidden_states.numel() == 0:
        return False
    # All must be contiguous
    if not all(
        t.is_contiguous()
        for t in [hidden_states, delta, x_r, x_w, x_k, x_v, x_a, x_g]
    ):
        return False
    # hidden_states and delta must have same shape
    if hidden_states.shape != delta.shape:
        return False
    # Skip Triton kernel for small tensors (decode T=1) where
    # kernel launch overhead dominates; use PyTorch reference instead.
    # For T >= 4 the fused kernel starts to benefit from parallelism.
    if hidden_states.ndim == 2 and hidden_states.shape[0] < 4:
        return False
    if hidden_states.ndim == 3 and hidden_states.shape[0] < 4:
        return False
    return True


def _can_use_kk_pre_kernel(
    k: torch.Tensor,
    k_k: torch.Tensor,
    a: torch.Tensor,
    k_a: torch.Tensor,
) -> bool:
    """Check if rwkv7_kk_pre can be used safely."""
    if (
        envs_ascend.VLLM_ASCEND_RWKV7_DISABLE_TRITON
        or not _RWKV7_CONFIG.operator_enabled("kk_pre")
    ):
        return False
    ops = _get_ascend_ops()
    if not ops.HAS_TRITON:
        return False
    if not _is_npu_available():
        return False
    # All inputs must be on NPU
    if k.device.type != "npu":
        return False
    # Must be non-empty and contiguous
    if k.numel() == 0:
        return False
    if not all(t.is_contiguous() for t in [k, k_k, a, k_a]):
        return False
    # k and a must be 3D [T, H, K], k_k and k_a must be 2D [H, K]
    if k.ndim != 3 or a.ndim != 3:
        return False
    if k_k.ndim != 2 or k_a.ndim != 2:
        return False
    # Shape constraints: k_k and k_a must match head layout of k
    if k.shape[1:] != k_k.shape:
        return False
    if k.shape != a.shape:
        return False
    if k_k.shape != k_a.shape:
        return False
    # Small-T decode used to fall back here because the launch overhead
    # dominated. Decode now replays a captured graph, where an extra node costs
    # ~0.02 us, while the fused kernel replaces several elementwise launches --
    # so the fused path wins at every batch size.
    return True


def _can_use_kk_recurrent_kernel(
    k: torch.Tensor,
    a: torch.Tensor,
    v: torch.Tensor,
    k_k: torch.Tensor,
    k_a: torch.Tensor,
) -> bool:
    """Check if ``rwkv7_kk_recurrent_fused`` can run on these prefill inputs.

    The fused scan takes over the ``rwkv7_kk_pre`` work, so it is gated by the
    same ``kk_pre`` switch; on top of that it needs the shapes the prefill
    epilogue reads (``k``/``a`` per-head 64 lanes, fp32 ``v``).
    """
    if (
        envs_ascend.VLLM_ASCEND_RWKV7_DISABLE_TRITON
        or not _RWKV7_CONFIG.operator_enabled("kk_pre")
    ):
        return False
    ops = _get_ascend_ops()
    if not ops.HAS_TRITON or ops.rwkv7_kk_recurrent_fused is None:
        return False
    if not _is_npu_available():
        return False
    if k.device.type != "npu" or k.numel() == 0:
        return False
    if k.ndim != 3 or k.shape != a.shape:
        return False
    if v.ndim != 3 or v.device.type != "npu" or v.dtype != torch.float32:
        return False
    if v.shape[0] != k.shape[0] or v.shape[1] != k.shape[1]:
        return False
    if k_k.ndim != 2 or k_k.shape != k.shape[1:] or k_k.shape != k_a.shape:
        return False
    if k.dtype not in (torch.bfloat16, torch.float32) or a.dtype != k.dtype:
        return False
    if not all(t.is_contiguous() for t in (k, a, v, k_k, k_a)):
        return False
    # Bit-exactness contract: only fuse where ``rwkv7_kk_pre`` runs its legacy
    # one-row kernel, whose 64-lane reduction order this scan reproduces.  Its
    # token-head tiled variant (D=64 with 8/16/32/64 heads) lowers the same sum
    # with a different tree and would move the last bit of kk, so those shapes
    # keep the two-kernel form.
    if not ops.rwkv7_kk_recurrent_matches_kk_pre(k.shape[0], k.shape[1], k.shape[2]):
        return False
    return True


def _can_use_postproj_kernel(
    r: torch.Tensor,
    k: torch.Tensor,
    w_pre: torch.Tensor,
    a_pre: torch.Tensor,
    v_pre: torch.Tensor | None,
    v: torch.Tensor | None,
    v_first: torch.Tensor | None,
) -> bool:
    """Check if the fused decode gate kernel can be used safely."""
    if (
        envs_ascend.VLLM_ASCEND_RWKV7_DISABLE_TRITON
        or not _is_npu_available()
    ):
        return False
    ops = _get_ascend_ops()
    if not ops.HAS_TRITON or ops.rwkv7_gates is None:
        return False
    tensors = [r, k, w_pre, a_pre]
    if v_pre is not None:
        tensors.extend([v_pre, v, v_first])
    if any(t is None for t in tensors):
        return False
    if any(t.device.type != "npu" or not t.is_contiguous() for t in tensors):
        return False
    if any(t.dtype not in (torch.bfloat16, torch.float16) for t in tensors):
        return False
    numel = r.numel()
    if numel == 0:
        return False
    if k.numel() != numel or w_pre.numel() != numel or a_pre.numel() != numel:
        return False
    if v_pre is None:
        return True
    return all(t.numel() == numel for t in (v_pre, v, v_first))


def _can_use_cast4_kernel(
    r: torch.Tensor,
    w: torch.Tensor,
    a: torch.Tensor,
    v: torch.Tensor,
) -> bool:
    """Check if the fused four-way fp32 upcast kernel can be used safely."""
    if envs_ascend.VLLM_ASCEND_RWKV7_DISABLE_TRITON or not _is_npu_available():
        return False
    ops = _get_ascend_ops()
    if not ops.HAS_TRITON or ops.rwkv7_cast4 is None:
        return False
    tensors = [r, w, a, v]
    if any(
        t.device.type != "npu"
        or not t.is_contiguous()
        or t.dtype not in (torch.bfloat16, torch.float16)
        for t in tensors
    ):
        return False
    numel = r.numel()
    return numel > 0 and all(t.numel() == numel for t in tensors)


def _can_use_alt_recurrent(
    r: torch.Tensor,
    w: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kk: torch.Tensor,
    a: torch.Tensor,
    initial_state: torch.Tensor | None,
) -> bool:
    if not _RWKV7_CONFIG.recurrent_enabled():
        return False
    if not _RWKV7_CONFIG.recurrent_backend.uses_ascendc:
        return False
    if not _is_npu_available() or r.device.type != "npu" or r.numel() == 0:
        return False
    if r.shape[-1] != 64 or v.shape[-1] != 64:
        return False
    tensors = (r, w, k, v, kk, a)
    if not all(t.dtype == torch.float32 and t.is_contiguous() for t in tensors):
        return False
    if initial_state is not None:
        if initial_state.shape != (r.shape[1], 64, 64):
            return False
        if initial_state.dtype != torch.float32 or not initial_state.is_contiguous():
            return False
    return hasattr(torch.ops._C_ascend, "npu_rwkv7_alt_recurrent")


def _can_use_direct_linear(linear, hidden_states: torch.Tensor) -> bool:
    quant_method = getattr(linear, "quant_method", None)
    return (
        envs_ascend.RWKV7_USE_DIRECT_LINEAR
        and hidden_states.device.type == "npu"
        and getattr(linear, "tp_size", 1) == 1
        and getattr(quant_method, "__class__", type(None)).__name__
        == "UnquantizedLinearMethod"
    )


def _direct_linear(linear, hidden_states: torch.Tensor) -> torch.Tensor:
    bias = None
    if getattr(linear, "bias", None) is not None and not linear.skip_bias_add:
        bias = linear.bias
    return F.linear(hidden_states, linear.weight, bias)


def _patch_rwkv7_recurrent_scan():
    """
    Patch _rwkv7_recurrent_scan to use fused_recurrent_rwkv7 when safe.

    The upstream function performs a sequential Python loop over the time
    dimension, which is slow on NPU. The fused kernel performs the same
    computation in a single kernel launch.
    """
    ops = _get_ascend_ops()

    # Import the upstream module
    try:
        rwkv7_module = importlib.import_module("vllm_ascend.models.rwkv7")
    except ImportError:
        # Upstream module not available, nothing to patch
        return

    # Check if already patched
    if getattr(rwkv7_module, "_RWKV7_ASCEND_PATCHED", False):
        return

    # Save the original function
    original_recurrent_scan = rwkv7_module._rwkv7_recurrent_scan

    def _rwkv7_recurrent_scan_ascend(
        r: torch.Tensor,
        w: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kk: torch.Tensor,
        a: torch.Tensor,
        initial_state: torch.Tensor | None,
    ):
        """
        Ascend-optimized recurrent scan that dispatches to fused kernel when safe.

        When conditions aren't met (non-NPU, wrong shapes, Triton unavailable),
        falls back to the exact upstream reference implementation.
        """
        if _can_use_alt_recurrent(r, w, k, v, kk, a, initial_state):
            try:
                initial_state_npu = (
                    None
                    if initial_state is None
                    else initial_state.unsqueeze(0).contiguous()
                )
                output, final_state = torch.ops._C_ascend.npu_rwkv7_alt_recurrent(
                    r.unsqueeze(0),
                    w.unsqueeze(0),
                    k.unsqueeze(0),
                    v.unsqueeze(0),
                    kk.unsqueeze(0),
                    a.unsqueeze(0),
                    initial_state_npu,
                )
                dispatch_hit(DispatchKind.RECURRENT_SCAN)
                # AscendC returns final_state in [B, H, D, V]-semantic
                # layout already (verified against the FP32 torch
                # reference); do not transpose here.  Earlier
                # versions transposed assuming [B, H, V, D] native
                # layout, which silently corrupted the state.
                return output.squeeze(0), final_state.squeeze(0)
            except Exception:
                dispatch_fallback(DispatchKind.RECURRENT_SCAN, "alt_kernel_exception")

        if not _can_use_fused_recurrent(r, w, k, v, kk, a):
            dispatch_fallback(DispatchKind.RECURRENT_SCAN, "guard_false")
            return original_recurrent_scan(
                *_scan_args_fp32(r, w, k, v, kk, a), initial_state
            )

        # Compute output using fused kernel
        # fused_recurrent_rwkv7 expects 4D [B, T, H, K] but we have 3D [T, H, K]
        # Add batch dimension
        B = 1
        T, H, K = r.shape
        V = v.shape[-1]

        # Reshape to 4D
        r_4d = r.unsqueeze(0)  # [1, T, H, K]
        w_4d = w.unsqueeze(0)
        k_4d = k.unsqueeze(0)
        v_4d = v.unsqueeze(0)  # [1, T, H, V]
        kk_4d = kk.unsqueeze(0)
        a_4d = a.unsqueeze(0)

        # Prepare initial state
        h0 = None
        if initial_state is not None:
            # initial_state: [H, K, V] -> [1, H, K, V]
            h0 = initial_state.unsqueeze(0)

        # Call fused kernel
        try:
            o, ht, _ = ops.fused_recurrent_rwkv7(
                r=r_4d,
                w=w_4d,
                k=k_4d,
                v=v_4d,
                kk=kk_4d,
                a=a_4d,
                scale=1.0,
                initial_state=h0,
                output_final_state=True,
            )
            # o: [1, T, H, V]
            # ht: [1, H, K, V] or None
            dispatch_hit(DispatchKind.RECURRENT_SCAN)
            output = o.squeeze(0)  # [T, H, V]
            final_state = ht.squeeze(0) if ht is not None else None

            return output, final_state
        except Exception:
            dispatch_fallback(DispatchKind.RECURRENT_SCAN, "kernel_exception")
            return original_recurrent_scan(
                *_scan_args_fp32(r, w, k, v, kk, a), initial_state
            )

    # Install the patched function
    rwkv7_module._rwkv7_recurrent_scan = _rwkv7_recurrent_scan_ascend
    rwkv7_module._RWKV7_ASCEND_PATCHED = True


def _patch_rwkv7_recurrent_scan_varlen():
    """
    Patch _rwkv7_recurrent_scan_varlen to use fused_recurrent_rwkv7 when safe.

    The varlen version handles multiple sequences of different lengths using
    cu_seqlens (cumulative sequence lengths). The fused kernel supports this
    via its cu_seqlens parameter.
    """
    ops = _get_ascend_ops()

    try:
        rwkv7_module = importlib.import_module("vllm_ascend.models.rwkv7")
    except ImportError:
        return

    if getattr(rwkv7_module, "_RWKV7_ASCEND_PATCHED_VARLEN", False):
        return

    original_recurrent_scan_varlen = rwkv7_module._rwkv7_recurrent_scan_varlen

    def _rwkv7_recurrent_scan_varlen_ascend(
        r: torch.Tensor,
        w: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kk: torch.Tensor,
        a: torch.Tensor,
        query_start_loc: torch.Tensor,
        initial_state: torch.Tensor | None,
    ):
        """
        Ascend-optimized varlen recurrent scan.

        Uses fused kernel with cu_seqlens for variable-length sequence handling.
        Falls back to reference when conditions aren't met.
        """
        if not _can_use_fused_recurrent(r, w, k, v, kk, a):
            dispatch_fallback(DispatchKind.RECURRENT_SCAN_VARLEN, "guard_false")
            return original_recurrent_scan_varlen(
                *_scan_args_fp32(r, w, k, v, kk, a),
                query_start_loc,
                initial_state,
            )

        # fused kernel expects cu_seqlens and B=1 in 4D; unsqueeze(0) gives [1, T, H, K]
        # where B=1 satisfies the cu_seqlens constraint. The 3D r.shape[0] is total_tokens,
        # not batch size, so it can be > 1 for multi-token varlen.

        # fused kernel expects cu_seqlens as tensor
        # query_start_loc is already the cumulative sequence lengths
        cu_seqlens = query_start_loc

        # Reshape to 4D [1, T, H, K]
        B = 1
        T, H, K = r.shape
        V = v.shape[-1]

        r_4d = r.unsqueeze(0)
        w_4d = w.unsqueeze(0)
        k_4d = k.unsqueeze(0)
        v_4d = v.unsqueeze(0)
        kk_4d = kk.unsqueeze(0)
        a_4d = a.unsqueeze(0)

        # initial_state: [N, H, K, V] where N is num_sequences
        h0 = initial_state

        try:
            o, ht, _ = ops.fused_recurrent_rwkv7(
                r=r_4d,
                w=w_4d,
                k=k_4d,
                v=v_4d,
                kk=kk_4d,
                a=a_4d,
                scale=1.0,
                initial_state=h0,
                output_final_state=True,
                cu_seqlens=cu_seqlens,
            )
            dispatch_hit(DispatchKind.RECURRENT_SCAN_VARLEN)
            output = o.squeeze(0)  # [T, H, V]
            # ht: [N, H, K, V]
            final_state = ht

            return output, final_state
        except Exception:
            dispatch_fallback(DispatchKind.RECURRENT_SCAN_VARLEN, "kernel_exception")
            return original_recurrent_scan_varlen(
                *_scan_args_fp32(r, w, k, v, kk, a),
                query_start_loc,
                initial_state,
            )

    rwkv7_module._rwkv7_recurrent_scan_varlen = _rwkv7_recurrent_scan_varlen_ascend
    rwkv7_module._RWKV7_ASCEND_PATCHED_VARLEN = True


def _patch_finalize_attention_output():
    """
    Patch RWKV7Attention._finalize_attention_output to use rwkv7_lnx_rkvres_xg when safe.

    The epilogue operation performs:
    1. GroupNorm on recurrent_output
    2. Recurrent correction: ((r * k * r_k).sum(-1, keepdim=True) * v).reshape(...)
    3. Gating: (output + correction) * g

    The Triton kernel fuses these operations.
    """
    ops = _get_ascend_ops()

    try:
        rwkv7_module = importlib.import_module("vllm_ascend.models.rwkv7")
        RWKV7Attention = rwkv7_module.RWKV7Attention
    except ImportError:
        return

    if getattr(RWKV7Attention, "_ASCEND_EPILOGUE_PATCHED", False):
        return

    select_epilogue_rows = rwkv7_module.select_epilogue_rows
    original_finalize = RWKV7Attention._finalize_attention_output

    def _finalize_attention_output_ascend(
        self,
        recurrent_output: torch.Tensor,
        r: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        hidden_dtype: torch.dtype,
        corr_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Ascend-optimized attention output finalization.

        Dispatches to rwkv7_lnx_rkvres_xg when safe, otherwise falls back
        to exact upstream reference implementation.
        """
        # Prepare parameters needed for the kernel
        # From upstream: recurrent_output is [T, H, V], r/k are [T, H, K]
        # We need local slices of r_k, weight, bias from self
        num_tokens, num_heads, head_v_dim = recurrent_output.shape
        head_dim = r.shape[-1]
        local_value_dim = num_heads * head_v_dim

        # Get local r_k slice: [tp_rank * local_num_heads : (tp_rank+1) * local_num_heads, head_dim]
        _r_k_fp32 = getattr(self, "_ascend_r_k_fp32", None)
        if _r_k_fp32 is None:
            _r_k_fp32 = self.r_k[
                self.tp_rank
                * self.local_num_heads : (self.tp_rank + 1)
                * self.local_num_heads
            ].to(torch.float32).contiguous()
            self._ascend_r_k_fp32 = _r_k_fp32
        local_r_k = _r_k_fp32

        # Get local weight/bias slices for group norm
        _gnorm_w_fp32 = getattr(self, "_ascend_gnorm_w_fp32", None)
        if _gnorm_w_fp32 is None:
            _gnorm_w_fp32 = self.g_norm.weight[
                self.value_start : self.value_end
            ].to(torch.float32).contiguous()
            self._ascend_gnorm_w_fp32 = _gnorm_w_fp32
        _gnorm_b_fp32 = getattr(self, "_ascend_gnorm_b_fp32", None)
        if _gnorm_b_fp32 is None:
            _gnorm_b_fp32 = self.g_norm.bias[
                self.value_start : self.value_end
            ].to(torch.float32).contiguous()
            self._ascend_gnorm_b_fp32 = _gnorm_b_fp32
        local_weight = _gnorm_w_fp32
        local_bias = _gnorm_b_fp32

        # Check if we can use the kernel
        if not _can_use_epilogue_kernel(
            recurrent_output=recurrent_output,
            r=r,
            k=k,
            v=v,
            r_k=local_r_k,
            weight=local_weight,
            bias=local_bias,
            g=g,
        ):
            dispatch_fallback(DispatchKind.EPILOGUE, "guard_false")
            return original_finalize(
                self,
                recurrent_output,
                _as_fp32(r),
                _as_fp32(k),
                _as_fp32(v),
                g,
                hidden_dtype,
            )

        try:
            rows = select_epilogue_rows(
                num_tokens,
                recurrent_output.shape[1],
            )
            # Emit the hidden dtype straight from the kernel: the fp32 store
            # plus the follow-up `.to(hidden_dtype)` copy are both redundant.
            if corr_scale is not None and ops.rwkv7_lnx_rkvres_xg_with_corr is not None:
                # The caller already had r and k in registers, so the only
                # thing this kernel needs from them is one scalar per row.
                output = ops.rwkv7_lnx_rkvres_xg_with_corr(
                    recurrent_output,
                    v,
                    corr_scale,
                    local_weight,
                    local_bias,
                    g,
                    eps=self.g_norm.eps,
                    output_dtype=hidden_dtype,
                    rows=rows,
                )
            else:
                output = ops.rwkv7_lnx_rkvres_xg(
                    recurrent_output=recurrent_output,
                    r=r,
                    k=k,
                    v=v,
                    r_k=local_r_k,
                    weight=local_weight,
                    bias=local_bias,
                    g=g,
                    eps=self.g_norm.eps,
                    output_dtype=hidden_dtype,
                    rows=rows,
                )
            dispatch_hit(DispatchKind.EPILOGUE)
            if _can_use_direct_linear(self.o_proj, output):
                output = _direct_linear(self.o_proj, output)
            else:
                output, _ = self.o_proj(output)
            return output
        except Exception:
            dispatch_fallback(DispatchKind.EPILOGUE, "kernel_exception")
            return original_finalize(
                self,
                recurrent_output,
                _as_fp32(r),
                _as_fp32(k),
                _as_fp32(v),
                g,
                hidden_dtype,
            )

    _finalize_attention_output_ascend._ascend_accepts_corr = True
    RWKV7Attention._finalize_attention_output = _finalize_attention_output_ascend
    RWKV7Attention._ASCEND_EPILOGUE_PATCHED = True


def _patch_recurrent_inputs():
    """
    Patch RWKV7Attention._project_recurrent_inputs to use mix6 and kk_pre kernels when safe.

    The projection path performs:
    1. Mixing: xr = hidden_states + delta * x_r (6 mixed states)
    2. Linear projections: r, w, k, v via r_proj, k_proj, v_proj
    3. LoRA projections: w via w_lora, a via a_lora, g via g_lora
    4. v_first handling for layer_idx != 0
    5. Reshapes to [T, H, K] and [T, H, V]
    6. kk = normalize(k * k_k) and k = k * (1 + (a-1) * k_a)

    mix6 fuses the 6 mixing operations.
    kk_pre fuses the kk normalization and k adjustment.
    """
    ops = _get_ascend_ops()

    try:
        rwkv7_module = importlib.import_module("vllm_ascend.models.rwkv7")
        RWKV7Attention = rwkv7_module.RWKV7Attention
    except ImportError:
        return

    if getattr(RWKV7Attention, "_ASCEND_PROJECTION_PATCHED", False):
        return

    original_project = RWKV7Attention._project_recurrent_inputs

    # LOG_DECAY_SCALE constant from upstream
    LOG_DECAY_SCALE = rwkv7_module.LOG_DECAY_SCALE

    def _project_recurrent_inputs_ascend(
        self,
        hidden_states: torch.Tensor,
        delta: torch.Tensor | None,
        v_first: torch.Tensor | None,
        shift_cache: torch.Tensor | None = None,
    ):
        # The six mix vectors are constant parameters; their squeezed views are
        # cached once instead of rebuilding twelve aten view ops per layer.
        mix_vectors = getattr(self, "_ascend_mix_vectors", None)
        if mix_vectors is None:
            mix_vectors = (
                self.x_r.reshape(-1),
                self.x_w.reshape(-1),
                self.x_k.reshape(-1),
                self.x_v.reshape(-1),
                self.x_a.reshape(-1),
                self.x_g.reshape(-1),
            )
            self._ascend_mix_vectors = mix_vectors
        x_r, x_w, x_k, x_v, x_a, x_g = mix_vectors

        # Try mix6 kernel first for the 6 mixing operations
        mix6_guard_passed = False
        mix6_used = False
        if _can_use_mix6_kernel(
            hidden_states,
            delta if delta is not None else shift_cache,
            x_r,
            x_w,
            x_k,
            x_v,
            x_a,
            x_g,
        ):
            mix6_guard_passed = True
            try:
                xr, xw, xk, xv, xa, xg = ops.rwkv7_mix6(
                    hidden_states=hidden_states,
                    delta=delta,
                    x_r=x_r,
                    x_w=x_w,
                    x_k=x_k,
                    x_v=x_v,
                    x_a=x_a,
                    x_g=x_g,
                    cached=shift_cache,
                )
                mix6_used = True
                dispatch_hit(DispatchKind.MIX6)
            except Exception:
                dispatch_fallback(DispatchKind.MIX6, "kernel_exception")
                mix6_used = False

        if not mix6_used:
            if delta is None:
                delta = shift_cache.to(hidden_states.dtype) - hidden_states
            xr = hidden_states.addcmul(delta, x_r)
            xw = hidden_states.addcmul(delta, x_w)
            xk = hidden_states.addcmul(delta, x_k)
            xv = hidden_states.addcmul(delta, x_v)
            xa = hidden_states.addcmul(delta, x_a)
            xg = hidden_states.addcmul(delta, x_g)
            if not mix6_guard_passed:
                dispatch_fallback(DispatchKind.MIX6, "guard_false")

        if _can_use_direct_linear(self.r_proj, xr):
            r = _direct_linear(self.r_proj, xr)
        else:
            r, _ = self.r_proj(xr)
        w_pre = self.w_lora(xw)
        if _can_use_direct_linear(self.k_proj, xk):
            k = _direct_linear(self.k_proj, xk)
        else:
            k, _ = self.k_proj(xk)
        if _can_use_direct_linear(self.v_proj, xv):
            v = _direct_linear(self.v_proj, xv)
        else:
            v, _ = self.v_proj(xv)

        if self.layer_idx == 0:
            v_first_out = v
            v_pre = None
            gates_v = None
            gates_v_first = None
        else:
            if v_first is None:
                raise ValueError("RWKV7 layers after layer 0 require `v_first`.")
            v_pre = self.v_lora(xv)
            v_first_out = v_first
            gates_v = v
            gates_v_first = v_first

        a_pre = self.a_lora(xa)
        g = self.g_lora(xg)

        # F2: ask the gate kernel for fp32 outputs, so the bf16 write + fp32
        # re-read of `rwkv7_cast4` disappears (the gate kernel keeps the same
        # bf16 rounding in-register). Only the decode fused path consumes these.
        fp32_gates = (
            getattr(self, "_ascend_decode_gates_fp32_scope", False)
            and _can_use_decode_fp32_gates(r, w_pre, a_pre, k, v)
        )

        # Fold sigmoid(w_pre)*scale, sigmoid(a_pre) and the v lerp into one
        # launch. The unfused form is five elementwise launches per layer and
        # each of them is dispatch-bound at decode batch sizes.
        gates_used = False
        if fp32_gates:
            try:
                w, a, v_gate = ops.rwkv7_gates(
                    w_pre,
                    a_pre,
                    v_pre,
                    gates_v,
                    gates_v_first,
                    LOG_DECAY_SCALE,
                    out_dtype=torch.float32,
                )
                if v_gate is not None:
                    v = v_gate
                gates_used = True
            except Exception:
                gates_used = False
                fp32_gates = False
        if not gates_used and _can_use_postproj_kernel(
            r, k, w_pre, a_pre, v_pre, gates_v, gates_v_first
        ):
            try:
                w, a, v_gate = ops.rwkv7_gates(
                    w_pre,
                    a_pre,
                    v_pre,
                    gates_v,
                    gates_v_first,
                    LOG_DECAY_SCALE,
                )
                if v_gate is not None:
                    v = v_gate
                gates_used = True
            except Exception:
                gates_used = False
        if not gates_used:
            w = LOG_DECAY_SCALE * w_pre.sigmoid()
            a = a_pre.sigmoid()
            if v_pre is not None:
                v = torch.lerp(v, v_first, v_pre.sigmoid())

        # Prefill kernels upcast bf16 in-register, so the fp32 casts upstream
        # performs before dispatching are redundant there; decode kernels demand
        # fp32 and keep them. `v` stays fp32 in both paths because the recurrent
        # kernel allocates its output with `v`'s dtype and the epilogue group
        # norm must see the unrounded accumulator.
        bf16_prefill = (
            hidden_states.dtype == torch.bfloat16
            and getattr(self, "_ascend_bf16_prefill", False)
        )
        if fp32_gates:
            # w/a/v are already fp32 and `r` stays in the model dtype (the
            # fused decode kernel upcasts it in-register), so no cast at all.
            r = r.view(-1, self.local_num_heads, self.head_dim)
            w = w.view(-1, self.local_num_heads, self.head_dim)
            k = k.view(-1, self.local_num_heads, self.head_dim)
            a = a.view(-1, self.local_num_heads, self.head_dim)
            v = v.view(-1, self.local_num_heads, self.head_v_dim)
        elif bf16_prefill:
            r = r.view(-1, self.local_num_heads, self.head_dim)
            w = w.view(-1, self.local_num_heads, self.head_dim)
            k = k.view(-1, self.local_num_heads, self.head_dim)
            a = a.view(-1, self.local_num_heads, self.head_dim)
            v = v.view(-1, self.local_num_heads, self.head_v_dim).to(torch.float32)
        else:
            # One launch upcasts the four activations the recurrent/epilogue
            # kernels read; the separate ``.to(torch.float32)`` calls cost a
            # dispatch each. `k` is deliberately left in the hidden dtype:
            # ``rwkv7_kk_pre`` upcasts it in-register and emits fp32
            # k_adj/kk, so an fp32 copy of the raw k is dead.
            cast4_used = False
            if _can_use_cast4_kernel(r, w, a, v):
                try:
                    r, w, a, v = ops.rwkv7_cast4(r, w, a, v)
                    cast4_used = True
                except Exception:
                    cast4_used = False
            if not cast4_used:
                r = r.to(torch.float32)
                w = w.to(torch.float32)
                a = a.to(torch.float32)
                v = v.to(torch.float32)
            r = r.view(-1, self.local_num_heads, self.head_dim)
            w = w.view(-1, self.local_num_heads, self.head_dim)
            k = k.view(-1, self.local_num_heads, self.head_dim)
            a = a.view(-1, self.local_num_heads, self.head_dim)
            v = v.view(-1, self.local_num_heads, self.head_v_dim)

        # Lazy-cache float32 versions of constant params to avoid repeated
        # slice/cast/view work in the hot path.  `k_k`/`k_a` are cached in the
        # 2D [H, K] layout `rwkv7_kk_pre` expects.
        _k_k_fp32 = getattr(self, "_ascend_k_k_fp32", None)
        if _k_k_fp32 is None:
            _k_k_fp32 = (
                self.k_k[self.key_start : self.key_end]
                .view(self.local_num_heads, self.head_dim)
                .to(torch.float32)
                .contiguous()
            )
            self._ascend_k_k_fp32 = _k_k_fp32
        _k_a_fp32 = getattr(self, "_ascend_k_a_fp32", None)
        if _k_a_fp32 is None:
            _k_a_fp32 = (
                self.k_a[self.key_start : self.key_end]
                .view(self.local_num_heads, self.head_dim)
                .to(torch.float32)
                .contiguous()
            )
            self._ascend_k_a_fp32 = _k_a_fp32

        # Try kk_pre kernel for fused kk normalization and k adjustment.
        # k_k/k_a stay fp32 so the kernel emits fp32 k/kk (as upstream does);
        # k/a are handed over in the hidden dtype and upcast in-register.
        local_k_k_2d = _k_k_fp32  # [H, K]
        local_k_a_2d = _k_a_fp32  # [H, K]

        if _can_use_kk_pre_kernel(k, local_k_k_2d, a, local_k_a_2d):
            fuse_prefill = (
                bf16_prefill
                and getattr(self, "_ascend_kk_fused_scope", False)
                and _can_use_kk_recurrent_kernel(k, a, v, local_k_k_2d, local_k_a_2d)
            )
            # The decode fused kernel (F1) folds the same normalisation into its
            # own registers; its entrypoint raises this scope flag for the one
            # projection call it owns.
            fuse_decode = (
                not bf16_prefill
                and getattr(self, "_ascend_decode_kk_fused_scope", False)
                and _can_use_kk_pre_folded_decode(k, a, v, local_k_k_2d, local_k_a_2d)
            )
            if fuse_prefill or fuse_decode:
                # The consuming kernel normalises the raw key in-register and
                # materialises k_adj itself, so the standalone launch and its
                # fp32 round trip disappear.  A None kk is the marker the
                # entrypoints dispatch on.
                kk = None
                dispatch_hit(DispatchKind.KK_PRE)
            else:
                try:
                    k_adj, kk = ops.rwkv7_kk_pre(
                        k=k,
                        k_k=local_k_k_2d,
                        a=a,
                        k_a=local_k_a_2d,
                    )
                    dispatch_hit(DispatchKind.KK_PRE)
                    k = k_adj
                except Exception:
                    dispatch_fallback(DispatchKind.KK_PRE, "kernel_exception")
                    kk = torch.nn.functional.normalize(
                        k * _k_k_fp32, dim=-1, p=2.0
                    )
                    k = k * (1 + (a - 1) * _k_a_fp32)
        else:
            dispatch_fallback(DispatchKind.KK_PRE, "guard_false")
            kk = torch.nn.functional.normalize(
                k * _k_k_fp32, dim=-1, p=2.0
            )
            k = k * (1 + (a - 1) * _k_a_fp32)

        return r, w, k, v, kk, a, g, v_first_out

    RWKV7Attention._project_recurrent_inputs = _project_recurrent_inputs_ascend
    RWKV7Attention._ASCEND_PROJECTION_PATCHED = True


def _patch_lora_forward():
    """Route the four RWKV7 LoRA blocks through direct ``F.linear`` calls.

    ``RWKV7LoRA.forward`` reaches its two linear stages through
    ``nn.Sequential.__getitem__`` and runs the activation as an ``nn.Module``.
    On this stack each of those is a separate dispatch: Sequential indexing
    costs ~5 us, the activation module call ~25 us, and a vLLM ``Linear``
    wrapper ~30-60 us on top of the GEMM itself.  Prefill is host-bound, so
    caching the three submodules and going straight to ``F.linear`` removes
    four (indexing + activation-call + two Linear wrappers) chains per layer,
    i.e. ~128 dispatch layers per prefill step.

    The fast path only engages for unquantized TP=1 modules, exactly like
    ``_can_use_direct_linear`` does for the projections; anything else keeps
    the upstream behaviour.
    """
    try:
        rwkv7_module = importlib.import_module("vllm_ascend.models.rwkv7")
        RWKV7LoRA = rwkv7_module.RWKV7LoRA
    except ImportError:
        return

    if getattr(RWKV7LoRA, "_ASCEND_DIRECT_FORWARD", False):
        return

    _ACTIVATIONS = {
        "Identity": None,
        "Sigmoid": torch.sigmoid,
        "Tanh": torch.tanh,
        "ReLU": torch.relu,
    }

    original_forward = RWKV7LoRA.forward

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        state = getattr(self, "_ascend_lora_state", None)
        if state is None:
            first, second = self.lora[0], self.lora[2]
            act = _ACTIVATIONS.get(type(self.lora[1]).__name__, "unsupported")
            if (
                act == "unsupported"
                or not _can_use_direct_linear(first, x)
                or not _can_use_direct_linear(second, x)
            ):
                state = False
            else:
                bias = None if getattr(second, "skip_bias_add", False) else second.bias
                extra = second.bias if getattr(second, "skip_bias_add", False) else None
                # The checkpoint keeps these biases in fp32 while the
                # activations are bf16, so every ``F.linear`` call inserted a
                # one-off bias cast kernel.  Rounding once here is identical
                # (the cast is exact/RNE) and drops that launch from the step.
                if bias is not None and bias.dtype != x.dtype:
                    bias = bias.to(x.dtype)
                if extra is not None and extra.dtype != x.dtype:
                    extra = extra.to(x.dtype)
                state = (first.weight, act, second.weight, bias, extra)
            self._ascend_lora_state = state
        if state is False:
            return original_forward(self, x)

        w_first, act, w_second, bias, extra = state
        out = F.linear(x, w_first)
        if act is not None:
            out = act(out)
        out = F.linear(out, w_second, bias)
        if extra is not None:
            out = out + extra
        return out

    RWKV7LoRA.forward = forward
    RWKV7LoRA._ASCEND_DIRECT_FORWARD = True


def _patch_prefill_entrypoints():
    """Tag prefill entrypoints so the projection can keep the hidden dtype.

    The persistent-state decode kernels guard on ``dtype == torch.float32`` and
    fall back to a slow PyTorch path otherwise, while every prefill consumer
    (``rwkv7_kk_pre``, ``fused_recurrent_rwkv7``, ``rwkv7_lnx_rkvres_xg``) loads
    with ``.to(tl.float32)`` in-register.  Feeding the hidden dtype straight to
    the prefill kernels is therefore bit-identical to the fp32 cast the upstream
    code performs, and drops four cast launches per layer.

    The scope is a plain per-module attribute set around the prefill call; the
    prefill path runs eagerly, so no graph captures the flag.
    """
    try:
        rwkv7_module = importlib.import_module("vllm_ascend.models.rwkv7")
        RWKV7Attention = rwkv7_module.RWKV7Attention
    except ImportError:
        return

    if getattr(RWKV7Attention, "_ASCEND_PREFILL_DTYPE_PATCHED", False):
        return

    def _make_scoped(fn):
        def scoped(self, *args, **kwargs):
            previous = getattr(self, "_ascend_bf16_prefill", False)
            self._ascend_bf16_prefill = True
            try:
                return fn(self, *args, **kwargs)
            finally:
                self._ascend_bf16_prefill = previous

        scoped._ascend_dtype_scoped = True
        scoped.__name__ = getattr(fn, "__name__", "scoped_prefill")
        return scoped

    for name in (
        "forward_prefill_batch",
        "forward_prefill_batch_cache_all",
        "forward_prefill_cache_all",
    ):
        original = getattr(RWKV7Attention, name, None)
        if original is None or getattr(original, "_ascend_dtype_scoped", False):
            continue
        setattr(RWKV7Attention, name, _make_scoped(original))

    RWKV7Attention._ASCEND_PREFILL_DTYPE_PATCHED = True


def _apply_stable_prefill_plan(
    builder,
    metadata,
    common_attn_metadata,
) -> None:
    """Pad a pure-prefill batch's metadata to the captured graph's row width.

    A replayed prefill graph reads the addresses that were live at capture and
    slices them at the width it was captured with, so the batch metadata has to
    live in fixed buffers whose contents are refreshed every step *and* be
    padded to that width. Rows past the real requests become zero-length
    requests whose state slots are the null block, which the SSM scatter skips.

    The checkpoint plan is padded to exactly one row per request row - the
    shape the builder advertises through ``num_prefill_checkpoint_blocks=1`` -
    using the last token of the chunk as a harmless stand-in when the scheduler
    did not reserve a boundary slot: that row then carries the final state,
    which this pass writes to the request's own output slot anyway.
    """
    graph_rows = rwkv7_prefill_graph.active_rows()
    if graph_rows is None and metadata.num_decodes != 0:
        # The eager block keeps its own mixed-batch layout, where the decode
        # section is handled by the decode algorithm and only the tail rows go
        # through this plan. A captured graph instead treats every row as a
        # sequence, so only pad for it.
        return
    real_rows = metadata.num_decodes + metadata.num_prefills
    if real_rows < 1:
        return
    rows = graph_rows if graph_rows and graph_rows >= real_rows else real_rows
    if rows > builder._rwkv7_pf_state_indices.numel():
        return

    # 1) State slots: real rows first, then the null block for padded rows.
    pf_slots = builder._rwkv7_pf_state_indices[:rows]
    pf_slots[:real_rows].copy_(metadata.state_indices_tensor[:real_rows])
    pf_slots[real_rows:].fill_(PADDING_SLOT_ID)

    # 2) Query bounds. The runner writes the token tail into the whole
    #    ``query_start_loc`` buffer, so the padded rows are zero length.
    query_start_loc = common_attn_metadata.query_start_loc[: rows + 1]
    query_lens = query_start_loc[1 : real_rows + 1] - query_start_loc[:real_rows]
    has_initial_state = builder._rwkv7_pf_has_initial_state[:rows]
    has_initial_state[:real_rows].copy_(
        common_attn_metadata.seq_lens[:real_rows] > query_lens.to(torch.int32)
    )
    has_initial_state[real_rows:].fill_(False)

    # 3) Checkpoint plan: exactly one row per request row.
    checkpoint = metadata.checkpoint
    if checkpoint is None:
        offsets = query_lens.new_zeros(real_rows, dtype=torch.long)
        checkpoint_slots = offsets
    else:
        offsets = checkpoint.checkpoint_offsets[:real_rows].to(torch.long)
        checkpoint_slots = checkpoint.state_indices[:real_rows].to(torch.long)
    valid = (offsets > 0) & (checkpoint_slots != 0)
    local_positions = builder._rwkv7_pf_ckpt_positions[:rows]
    local_positions[:real_rows].copy_(
        torch.where(valid, offsets - 1, query_lens.to(torch.long) - 1)
    )
    local_positions[real_rows:].zero_()
    absolute_positions = builder._rwkv7_pf_ckpt_abs_positions[:rows]
    absolute_positions[:real_rows].copy_(
        query_start_loc[:real_rows].to(torch.long) + local_positions[:real_rows]
    )
    absolute_positions[real_rows:].zero_()
    all_slot_ids = builder._rwkv7_pf_all_slot_ids[: 2 * rows]
    # A request without a reserved boundary slot exports nothing: sending its
    # stand-in row to the padding slot keeps the row count fixed without
    # writing the same slot twice (the winner of a duplicate scatter is not
    # defined, and that would make replay non-deterministic).
    all_slot_ids[:real_rows].copy_(
        torch.where(valid, checkpoint_slots, torch.full_like(checkpoint_slots, PADDING_SLOT_ID))
    )
    all_slot_ids[real_rows:rows].fill_(PADDING_SLOT_ID)
    all_slot_ids[rows : rows + real_rows].copy_(pf_slots[:real_rows])
    all_slot_ids[rows + real_rows :].fill_(PADDING_SLOT_ID)
    builder._rwkv7_pf_ckpt_offsets[: rows + 1].copy_(
        builder._rwkv7_pf_ckpt_arange[: rows + 1]
    )
    prefill_slot_ids = builder._rwkv7_pf_slot_ids[:rows]
    prefill_slot_ids.copy_(pf_slots)

    rwkv7_prefill_graph.debug(
        f"plan-{metadata.num_prefill_tokens}",
        "rwkv7 prefill plan: num_prefill_tokens=%s rows=%s real_rows=%s",
        metadata.num_prefill_tokens,
        rows,
        real_rows,
    )
    metadata.state_indices_tensor = pf_slots
    metadata.prefill_checkpoint = (
        local_positions,
        builder._rwkv7_pf_ckpt_offsets[: rows + 1],
        absolute_positions,
        all_slot_ids,
        prefill_slot_ids,
        query_start_loc,
        has_initial_state,
    )


def _patch_prefill_kk_recurrent():
    """Fold ``kk_pre`` into the prefill recurrent scan (one launch per layer).

    When the projection runs in prefill mode it hands the *raw* key back with
    ``kk=None`` (see ``_project_recurrent_inputs``): the fused kernel normalises
    it in-register, drives the scan from the same fp32 values and returns the
    ``k_adj`` buffer the epilogue consumes, which is bit-identical to what the
    standalone ``rwkv7_kk_pre`` used to write.  Every other path (decode, eager,
    non-64-lane shapes) keeps ``kk`` materialised and runs the two-kernel form
    unchanged.

    Both entrypoints are replaced rather than wrapped because the recurrent call
    sits in the middle of a fixed sequence of shift-state / projection / epilogue
    steps; the bodies below are the originals with only that call swapped.
    """
    ops = _get_ascend_ops()
    if not ops.HAS_TRITON or ops.rwkv7_kk_recurrent_fused is None:
        return

    try:
        rwkv7_module = importlib.import_module("vllm_ascend.models.rwkv7")
        RWKV7Attention = rwkv7_module.RWKV7Attention
    except ImportError:
        return

    if getattr(RWKV7Attention, "_ASCEND_KK_RECURRENT_PATCHED", False):
        return

    token_shift_with_cache = rwkv7_module.token_shift_with_cache
    token_shift_with_cache_varlen = rwkv7_module.token_shift_with_cache_varlen
    fused_recurrent_rwkv7 = rwkv7_module.fused_recurrent_rwkv7
    prefill_recurrent = rwkv7_module._rwkv7_prefill_recurrent

    def _prefill_corr_used(self):
        """Whether the epilogue takes the precomputed correction scale.

        The corr kernel reads only ``(recurrent_output, v, correction_scale,
        weight, bias, g)`` -- it never touches ``r`` or ``k`` -- so when it is
        taken, materialising ``k_adj``/``kk`` inside the scan is dead work: two
        masked stores per token-head in the hottest loop plus 84 MB of HBM
        writes per layer.
        """
        if getattr(self, "_ascend_r_k_fp32", None) is None:
            return False
        if ops.rwkv7_lnx_rkvres_xg_with_corr is None:
            return False
        return bool(
            getattr(
                RWKV7Attention._finalize_attention_output,
                "_ascend_accepts_corr",
                False,
            )
        )

    def _fused_scan(self, r, w, k, v, a, **kwargs):
        return ops.rwkv7_kk_recurrent_fused(
            r.unsqueeze(0),
            w.unsqueeze(0),
            k.unsqueeze(0),
            v.unsqueeze(0),
            a.unsqueeze(0),
            self._ascend_k_k_fp32,
            self._ascend_k_a_fp32,
            r_k=self._ascend_r_k_fp32,
            **kwargs,
        )

    def _finalize_with_corr(self, recurrent_output, r, k, v, g, dtype, corr):
        """Epilogue call that hands the correction scale over when available."""
        if corr is not None and getattr(
            RWKV7Attention._finalize_attention_output, "_ascend_accepts_corr", False
        ):
            return self._finalize_attention_output(
                recurrent_output, r, k, v, g, dtype, corr_scale=corr
            )
        return self._finalize_attention_output(recurrent_output, r, k, v, g, dtype)

    def _forward_prefill_cache_all_ascend(
        self,
        hidden_states: torch.Tensor,
        block_boundary_positions: torch.Tensor,
        cached_shift_state: torch.Tensor | None,
        recurrent_state: torch.Tensor | None,
        v_first: torch.Tensor | None,
    ):
        delta, final_shift_state = token_shift_with_cache(
            hidden_states, cached_shift_state
        )
        r, w, k, v, kk, a, g, v_first_out = self._project_recurrent_inputs(
            hidden_states, delta, v_first
        )
        initial_state = (
            None
            if recurrent_state is None
            else recurrent_state.unsqueeze(0).to(torch.float32)
        )
        checkpoint_offsets = block_boundary_positions.new_tensor(
            [0, block_boundary_positions.numel()]
        )
        corr = None
        if kk is None:
            (
                recurrent_output,
                final_recurrent_state,
                checkpoint_states,
                k,
                _,
                corr,
            ) = _fused_scan(
                self,
                r,
                w,
                k,
                v,
                a,
                initial_state=initial_state,
                output_final_state=True,
                write_pre=not _prefill_corr_used(self),
                checkpoint_positions=block_boundary_positions,
                checkpoint_offsets=checkpoint_offsets,
                output_checkpoint_states=True,
            )
            k = k.squeeze(0)
        else:
            recurrent_output, final_recurrent_state, checkpoint_states = (
                fused_recurrent_rwkv7(
                    r.unsqueeze(0),
                    w.unsqueeze(0),
                    k.unsqueeze(0),
                    v.unsqueeze(0),
                    kk.unsqueeze(0),
                    a.unsqueeze(0),
                    initial_state=initial_state,
                    output_final_state=True,
                    checkpoint_positions=block_boundary_positions,
                    checkpoint_offsets=checkpoint_offsets,
                    output_checkpoint_states=True,
                )
            )
        assert final_recurrent_state is not None
        assert checkpoint_states is not None
        output = _finalize_with_corr(
            self, recurrent_output.squeeze(0), r, k, v, g, hidden_states.dtype, corr
        )
        return (
            output,
            final_shift_state,
            final_recurrent_state.squeeze(0),
            v_first_out,
            checkpoint_states,
        )

    def _forward_prefill_batch_cache_all_ascend(
        self,
        hidden_states: torch.Tensor,
        query_start_loc: torch.Tensor,
        checkpoint_positions: torch.Tensor,
        checkpoint_offsets: torch.Tensor,
        cached_shift_state: torch.Tensor | None,
        recurrent_state: torch.Tensor | None,
        v_first: torch.Tensor | None,
    ):
        delta, final_shift_state = token_shift_with_cache_varlen(
            hidden_states, query_start_loc, cached_shift_state
        )
        r, w, k, v, kk, a, g, v_first_out = self._project_recurrent_inputs(
            hidden_states, delta, v_first
        )
        initial_state = (
            None if recurrent_state is None else recurrent_state.to(torch.float32)
        )
        corr = None
        if kk is None:
            (
                recurrent_output,
                final_recurrent_state,
                checkpoint_states,
                k,
                _,
                corr,
            ) = _fused_scan(
                self,
                r,
                w,
                k,
                v,
                a,
                initial_state=initial_state,
                output_final_state=True,
                write_pre=not _prefill_corr_used(self),
                cu_seqlens=query_start_loc,
                checkpoint_positions=checkpoint_positions,
                checkpoint_offsets=checkpoint_offsets,
                output_checkpoint_states=checkpoint_positions is not None,
            )
            k = k.squeeze(0)
        else:
            recurrent_output, final_recurrent_state, checkpoint_states = (
                prefill_recurrent(
                    r,
                    w,
                    k,
                    v,
                    kk,
                    a,
                    query_start_loc,
                    recurrent_state,
                    checkpoint_positions=checkpoint_positions,
                    checkpoint_offsets=checkpoint_offsets,
                )
            )
        assert final_recurrent_state is not None
        assert checkpoint_states is not None
        output = _finalize_with_corr(
            self, recurrent_output.squeeze(0), r, k, v, g, hidden_states.dtype, corr
        )
        return (
            output,
            final_shift_state,
            final_recurrent_state,
            v_first_out,
            checkpoint_states,
        )

    def _forward_prefill_batch_ascend(
        self,
        hidden_states: torch.Tensor,
        query_start_loc: torch.Tensor,
        cached_shift_state: torch.Tensor | None,
        recurrent_state: torch.Tensor | None,
        v_first: torch.Tensor | None,
    ):
        delta, final_shift_state = token_shift_with_cache_varlen(
            hidden_states, query_start_loc, cached_shift_state
        )
        r, w, k, v, kk, a, g, v_first_out = self._project_recurrent_inputs(
            hidden_states, delta, v_first
        )
        corr = None
        if kk is None:
            (
                recurrent_output,
                final_recurrent_state,
                _,
                k,
                _,
                corr,
            ) = _fused_scan(
                self,
                r,
                w,
                k,
                v,
                a,
                initial_state=(
                    None if recurrent_state is None else recurrent_state.to(torch.float32)
                ),
                output_final_state=True,
                write_pre=not _prefill_corr_used(self),
                cu_seqlens=query_start_loc,
            )
            recurrent_output = recurrent_output.squeeze(0)
            k = k.squeeze(0)
        else:
            recurrent_output, final_recurrent_state, _ = prefill_recurrent(
                r,
                w,
                k,
                v,
                kk,
                a,
                query_start_loc,
                recurrent_state,
            )
        output = _finalize_with_corr(
            self, recurrent_output, r, k, v, g, hidden_states.dtype, corr
        )
        return output, final_shift_state, final_recurrent_state, v_first_out

    def _with_prefill_scope(fn):
        """Keep the prefill dtype scope that ``_patch_prefill_entrypoints`` applies.

        These replacements *are* the prefill entrypoints, so they have to tag
        the call themselves: without the flag the projection takes the fp32
        fallback path and materialises ``kk``, i.e. the fusion would silently
        never engage.  The marker keeps the other patch from double-wrapping.

        ``_ascend_kk_fused_scope`` is the second half of the contract: the
        projection only leaves ``kk`` unmaterialised for a caller that promises
        to run the fused scan with the raw key.  An unpatched prefill entrypoint
        (there are several, and the eager batched one is easy to miss) then keeps
        the two-kernel form instead of receiving a ``None`` it cannot scan.
        """

        def scoped(self, *args, **kwargs):
            previous_dtype = getattr(self, "_ascend_bf16_prefill", False)
            previous_scope = getattr(self, "_ascend_kk_fused_scope", False)
            self._ascend_bf16_prefill = True
            self._ascend_kk_fused_scope = True
            try:
                return fn(self, *args, **kwargs)
            finally:
                self._ascend_bf16_prefill = previous_dtype
                self._ascend_kk_fused_scope = previous_scope

        scoped._ascend_dtype_scoped = True
        scoped.__name__ = fn.__name__
        return scoped

    RWKV7Attention.forward_prefill_cache_all = _with_prefill_scope(
        _forward_prefill_cache_all_ascend
    )
    RWKV7Attention.forward_prefill_batch_cache_all = _with_prefill_scope(
        _forward_prefill_batch_cache_all_ascend
    )
    RWKV7Attention.forward_prefill_batch = _with_prefill_scope(
        _forward_prefill_batch_ascend
    )
    RWKV7Attention._ASCEND_KK_RECURRENT_PATCHED = True


def _patch_linear_attention_metadata():
    """Expose cache-all block indices with stable pointers for cudagraph capture."""
    try:
        linear_attn = importlib.import_module("vllm.v1.attention.backends.linear_attn")
    except ImportError:
        return

    builder = linear_attn.LinearAttentionMetadataBuilder
    if getattr(builder, "_RWKV7_CACHE_ALL_PATCHED", False):
        return

    from vllm.model_executor.layers.mamba.checkpoint import (
        MambaPrefillCheckpointBuilder,
    )
    from vllm.utils.math_utils import cdiv
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    original_init = builder.__init__

    def _init_with_stable_buffers(
        self, kv_cache_spec, layer_names, vllm_config, device
    ):
        original_init(self, kv_cache_spec, layer_names, vllm_config, device)

        # Align-mode prefill checkpoint: the scheduler keeps a long cold
        # prompt in one forward and expects this pass to write the state of
        # the block boundary it would otherwise have split on. The shared
        # backend-neutral builder replays the scheduler's validity check and
        # gathers the reserved state slot from the block table.
        self._rwkv7_checkpoint_builder = None
        if (
            vllm_config.cache_config.mamba_cache_mode == "align"
            and kv_cache_spec.num_prefill_checkpoint_blocks > 0
        ):
            cache_config = vllm_config.cache_config
            # The engine copies its resolved hash granularity into CacheConfig
            # on the worker, but metadata builders can be created before that
            # happens. RWKV7 has a single (mamba) KV cache group, so its
            # prefix hashes land on the scheduler block size; reconstruct the
            # values instead of silently declining the checkpoint.
            if cache_config.hash_block_size is None:
                cache_config.hash_block_size = cache_config.block_size
            if cache_config.cache_hit_alignment_tokens is None:
                cache_config.cache_hit_alignment_tokens = cache_config.block_size
            self._rwkv7_checkpoint_builder = MambaPrefillCheckpointBuilder(
                vllm_config, kv_cache_spec
            )

        compilation_config = vllm_config.compilation_config
        cudagraph_mode = compilation_config.cudagraph_mode
        self._rwkv7_use_full_cuda_graph = (
            cudagraph_mode is not None and cudagraph_mode.has_full_cudagraphs()
        )

        decode_cudagraph_max_bs = vllm_config.scheduler_config.max_num_seqs
        if compilation_config.max_cudagraph_capture_size is not None:
            decode_cudagraph_max_bs = min(
                decode_cudagraph_max_bs,
                compilation_config.max_cudagraph_capture_size,
            )
        self._rwkv7_decode_cudagraph_max_bs = decode_cudagraph_max_bs

        cache_mode = vllm_config.cache_config.mamba_cache_mode
        if cache_mode == "all":
            max_num_blocks = (
                cdiv(vllm_config.model_config.max_model_len, kv_cache_spec.block_size)
                + kv_cache_spec.num_speculative_blocks
            )
            self._rwkv7_state_indices = torch.empty(
                (decode_cudagraph_max_bs, max_num_blocks),
                dtype=torch.int32,
                device=device,
            )
            self._rwkv7_num_computed_tokens = torch.empty(
                (decode_cudagraph_max_bs,),
                dtype=torch.int32,
                device=device,
            )
            self._rwkv7_block_idx_last_computed_token = torch.empty(
                (decode_cudagraph_max_bs,),
                dtype=torch.int32,
                device=device,
            )
            self._rwkv7_block_idx_first_scheduled_token = torch.empty(
                (decode_cudagraph_max_bs,),
                dtype=torch.int32,
                device=device,
            )
            self._rwkv7_block_idx_last_scheduled_token = torch.empty(
                (decode_cudagraph_max_bs,),
                dtype=torch.int32,
                device=device,
            )
        else:
            self._rwkv7_state_indices = torch.empty(
                (decode_cudagraph_max_bs,),
                dtype=torch.int32,
                device=device,
            )

        # Single-request prefill graph: the captured prefill body runs as
        # recorded kernels, so every batch tensor it reads must keep its
        # capture-time address and be refreshed in place. These buffers hold
        # that metadata (see _apply_stable_prefill_plan).
        self._rwkv7_prefill_graph = bool(
            envs_ascend.VLLM_ASCEND_RWKV7_PREFILL_CUDAGRAPH
            and cudagraph_mode is not None
            and cudagraph_mode.has_piecewise_cudagraphs()
            and vllm_config.model_config is not None
            and "RWKV7ForCausalLM" in (vllm_config.model_config.architectures or [])
        )
        if self._rwkv7_prefill_graph:
            rows = decode_cudagraph_max_bs
            self._rwkv7_pf_state_indices = torch.empty(
                rows, dtype=torch.int32, device=device
            )
            self._rwkv7_pf_slot_ids = torch.empty(rows, dtype=torch.long, device=device)
            self._rwkv7_pf_all_slot_ids = torch.empty(
                (2 * rows,), dtype=torch.long, device=device
            )
            self._rwkv7_pf_ckpt_positions = torch.empty(
                rows, dtype=torch.long, device=device
            )
            # One padded checkpoint row per request row: RWKV7 advertises a
            # single internal prefill checkpoint, and a fixed row count is what
            # keeps the replay shapes identical to the capture shapes.
            self._rwkv7_pf_ckpt_offsets = torch.zeros(
                (rows + 1,), dtype=torch.long, device=device
            )
            self._rwkv7_pf_ckpt_arange = torch.arange(
                rows + 1, dtype=torch.long, device=device
            )
            self._rwkv7_pf_ckpt_abs_positions = torch.empty(
                rows, dtype=torch.long, device=device
            )
            self._rwkv7_pf_has_initial_state = torch.empty(
                rows, dtype=torch.bool, device=device
            )

    builder.__init__ = _init_with_stable_buffers

    original_build = builder.build

    def _build_with_stable_metadata(
        self, common_prefix_len, common_attn_metadata, fast_build=False
    ):
        metadata = original_build(
            self,
            common_prefix_len,
            common_attn_metadata,
            fast_build,
        )

        cache_mode = self.vllm_config.cache_config.mamba_cache_mode
        metadata.checkpoint = None
        if (
            self._rwkv7_checkpoint_builder is not None
            and metadata.num_prefills > 0
        ):
            checkpoint_meta = common_attn_metadata
            block_table = checkpoint_meta.block_table_tensor
            # Ascend keeps padded block-table rows; the shared builder indexes
            # the table and seq_lens by the same request row.
            if block_table.shape[0] != checkpoint_meta.seq_lens.shape[0]:
                checkpoint_meta = checkpoint_meta.replace(
                    block_table_tensor=block_table[: checkpoint_meta.seq_lens.shape[0]]
                )
            metadata.checkpoint = self._rwkv7_checkpoint_builder.build(
                checkpoint_meta, list(range(checkpoint_meta.num_reqs))
            )

        # Derive the packed prefill-checkpoint plan once per step. Every RWKV7
        # layer exports the same boundary rows, so recomputing the masks,
        # cumsum and slot gathers per layer would add ~20 host-bound launches
        # per layer to the single forward this checkpoint exists to save.
        metadata.prefill_checkpoint = None
        if metadata.checkpoint is not None:
            req_start = metadata.num_decodes
            req_end = req_start + metadata.num_prefills
            offsets = metadata.checkpoint.checkpoint_offsets[
                req_start:req_end
            ].to(torch.long)
            slots = metadata.checkpoint.state_indices[req_start:req_end].to(
                torch.long
            )
            valid = (offsets > 0) & (slots != 0)
            local_positions = offsets[valid] - 1
            if local_positions.numel() > 0:
                prefill_query_start_loc = (
                    common_attn_metadata.query_start_loc[req_start : req_end + 1]
                    - metadata.num_decode_tokens
                )
                prefill_slot_ids = metadata.state_indices_tensor[
                    req_start:req_end
                ].to(torch.long)
                counts = valid.to(torch.long)
                packed_offsets = torch.zeros(
                    counts.numel() + 1,
                    dtype=torch.long,
                    device=counts.device,
                )
                packed_offsets[1:] = torch.cumsum(counts, dim=0)
                absolute_positions = (
                    prefill_query_start_loc[:-1][valid] + local_positions
                )
                query_lens = (
                    prefill_query_start_loc[1:] - prefill_query_start_loc[:-1]
                )
                has_initial_state = (
                    common_attn_metadata.seq_lens[req_start:req_end] > query_lens
                )
                metadata.prefill_checkpoint = (
                    local_positions,
                    packed_offsets,
                    absolute_positions,
                    torch.cat((slots[valid], prefill_slot_ids)),
                    prefill_slot_ids,
                    prefill_query_start_loc,
                    has_initial_state,
                )

        if self._rwkv7_prefill_graph:
            _apply_stable_prefill_plan(self, metadata, common_attn_metadata)

        block_size = self.kv_cache_spec.block_size

        if cache_mode == "all":
            num_computed_tokens = common_attn_metadata.compute_num_computed_tokens()
            metadata.state_indices_tensor = common_attn_metadata.block_table_tensor
            metadata.num_computed_tokens = num_computed_tokens
            metadata.block_idx_last_computed_token = torch.clamp(
                torch.div(
                    num_computed_tokens + block_size - 1,
                    block_size,
                    rounding_mode="floor",
                )
                - 1,
                min=0,
            )
            metadata.block_idx_first_scheduled_token = (
                torch.div(
                    num_computed_tokens + block_size,
                    block_size,
                    rounding_mode="floor",
                )
                - 1
            )
            metadata.block_idx_last_scheduled_token = torch.clamp(
                torch.div(
                    common_attn_metadata.seq_lens + block_size - 1,
                    block_size,
                    rounding_mode="floor",
                )
                - 1,
                min=0,
            )

        num_decodes = metadata.num_decodes
        if (
            self._rwkv7_use_full_cuda_graph
            and metadata.num_prefills == 0
            and num_decodes <= self._rwkv7_decode_cudagraph_max_bs
        ):
            padded_bs = common_attn_metadata.num_reqs
            if cache_mode == "all":
                self._rwkv7_state_indices[:num_decodes].copy_(
                    metadata.state_indices_tensor[:num_decodes],
                    non_blocking=True,
                )
                self._rwkv7_state_indices[num_decodes:].fill_(NULL_BLOCK_ID)
                metadata.state_indices_tensor = self._rwkv7_state_indices[:padded_bs]

                self._rwkv7_num_computed_tokens[:num_decodes].copy_(
                    metadata.num_computed_tokens[:num_decodes],
                    non_blocking=True,
                )
                self._rwkv7_num_computed_tokens[num_decodes:].fill_(0)
                metadata.num_computed_tokens = (
                    self._rwkv7_num_computed_tokens[:padded_bs]
                )

                self._rwkv7_block_idx_last_computed_token[:num_decodes].copy_(
                    metadata.block_idx_last_computed_token[:num_decodes],
                    non_blocking=True,
                )
                self._rwkv7_block_idx_last_computed_token[num_decodes:].fill_(0)
                metadata.block_idx_last_computed_token = (
                    self._rwkv7_block_idx_last_computed_token[:padded_bs]
                )

                self._rwkv7_block_idx_first_scheduled_token[:num_decodes].copy_(
                    metadata.block_idx_first_scheduled_token[:num_decodes],
                    non_blocking=True,
                )
                self._rwkv7_block_idx_first_scheduled_token[num_decodes:].fill_(0)
                metadata.block_idx_first_scheduled_token = (
                    self._rwkv7_block_idx_first_scheduled_token[:padded_bs]
                )

                self._rwkv7_block_idx_last_scheduled_token[:num_decodes].copy_(
                    metadata.block_idx_last_scheduled_token[:num_decodes],
                    non_blocking=True,
                )
                self._rwkv7_block_idx_last_scheduled_token[num_decodes:].fill_(0)
                metadata.block_idx_last_scheduled_token = (
                    self._rwkv7_block_idx_last_scheduled_token[:padded_bs]
                )
            else:
                self._rwkv7_state_indices[:num_decodes].copy_(
                    metadata.state_indices_tensor[:num_decodes],
                    non_blocking=True,
                )
                self._rwkv7_state_indices[num_decodes:].fill_(NULL_BLOCK_ID)
                metadata.state_indices_tensor = self._rwkv7_state_indices[:padded_bs]

        return metadata

    builder.build = _build_with_stable_metadata
    builder._RWKV7_CACHE_ALL_PATCHED = True



# ---------------------------------------------------------------------------
# Decode fusion: recurrent state update + output epilogue in one kernel
# ---------------------------------------------------------------------------
# ``forward_decode_batch_with_cache`` currently launches the recurrent T1 cache
# kernel and then ``_finalize_attention_output`` (group norm + recurrent
# correction + gating) on its FP32 ``[B, H, V]`` buffer.  Both are keyed by a
# single (batch, head) pair and every extra input the epilogue reads (r, k, v)
# is already live in the recurrent kernel's registers, so the chain folds into
# one launch.  The FP32 reduction buffer never reaches HBM: at B=128 that was
# measured at ~4.6 ms of the ~30 ms decode step.  Arithmetic is identical.
_FUSED_DECODE_EPILOGUE = (
    os.environ.get("VLLM_ASCEND_RWKV7_FUSED_DECODE_EPILOGUE", "1") != "0"
)
_FUSED_DECODE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
#: The fused decode kernel can also fold ``rwkv7_kk_pre`` in-register (F1).
#: Flipped off if the kernel module is unavailable, and gated per batch by
#: ``_can_use_fused_decode_kk``.
_FUSED_DECODE_KK_PRE = os.environ.get(
    "VLLM_ASCEND_RWKV7_FUSED_DECODE_KK_PRE", "1"
) != "0"
#: ``rwkv7_gates`` writing fp32 directly so ``rwkv7_cast4`` disappears (F2).
_FUSED_DECODE_CAST4 = os.environ.get(
    "VLLM_ASCEND_RWKV7_FUSED_DECODE_CAST4", "1"
) != "0"
#: ``rwkv7_delta`` folded into ``rwkv7_mix6`` (F3).
_FUSED_DECODE_MIX6_DELTA = os.environ.get(
    "VLLM_ASCEND_RWKV7_FUSED_DECODE_MIX6_DELTA", "1"
) != "0"


def _cached_epilogue_params(self):
    """Lazily cache the local FP32 (r_k, gnorm weight, gnorm bias) slices."""
    local_r_k = getattr(self, "_ascend_r_k_fp32", None)
    if local_r_k is None:
        local_r_k = (
            self.r_k[
                self.tp_rank
                * self.local_num_heads : (self.tp_rank + 1)
                * self.local_num_heads
            ]
            .to(torch.float32)
            .contiguous()
        )
        self._ascend_r_k_fp32 = local_r_k
    local_w = getattr(self, "_ascend_gnorm_w_fp32", None)
    if local_w is None:
        local_w = (
            self.g_norm.weight[self.value_start : self.value_end]
            .to(torch.float32)
            .contiguous()
        )
        self._ascend_gnorm_w_fp32 = local_w
    local_b = getattr(self, "_ascend_gnorm_b_fp32", None)
    if local_b is None:
        local_b = (
            self.g_norm.bias[self.value_start : self.value_end]
            .to(torch.float32)
            .contiguous()
        )
        self._ascend_gnorm_b_fp32 = local_b
    return local_r_k, local_w, local_b


def _can_use_decode_fp32_gates(
    r: torch.Tensor,
    w_pre: torch.Tensor,
    a_pre: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> bool:
    """Whether the decode projection may ask ``rwkv7_gates`` for fp32 outputs.

    Runs before the gate chain, so it validates the raw linear outputs. The
    gate kernel reproduces the bf16 rounding of its old bf16 buffers, and the
    key stays in the model dtype (the fused decode kernel casts it in-register),
    which is what removes ``rwkv7_cast4``.
    """
    if not _FUSED_DECODE_EPILOGUE or not _FUSED_DECODE_CAST4:
        return False
    if (
        envs_ascend.VLLM_ASCEND_RWKV7_DISABLE_TRITON
        or not _RWKV7_CONFIG.operator_enabled("epilogue")
        or not _RWKV7_CONFIG.recurrent_enabled()
        or not _RWKV7_CONFIG.recurrent_backend.uses_triton_t1
    ):
        return False
    if not _is_npu_available() or r.device.type != "npu" or r.numel() == 0:
        return False
    if r.ndim != 2 or w_pre.ndim != 2 or a_pre.ndim != 2 or k.ndim != 2:
        return False
    if r.shape != w_pre.shape or r.shape != a_pre.shape or r.shape != k.shape:
        return False
    if v.ndim != 2 or v.shape[0] != r.shape[0]:
        return False
    if r.shape[1] % 64 or v.shape[1] % 64:
        return False
    dtype = r.dtype
    if dtype not in (torch.bfloat16, torch.float16):
        return False
    if w_pre.dtype != dtype or a_pre.dtype != dtype or k.dtype != dtype or v.dtype != dtype:
        return False
    return all(t.is_contiguous() for t in (r, w_pre, a_pre, k, v))


def _can_use_kk_pre_folded_decode(
    k: torch.Tensor,
    a: torch.Tensor,
    v: torch.Tensor,
    k_k: torch.Tensor,
    k_a: torch.Tensor,
) -> bool:
    """Whether the decode projection may leave ``kk``/``k_adj`` unmaterialised.

    The fused decode kernel folds ``rwkv7_kk_pre`` in-register (same loads, same
    fp32 expressions, same 64-lane reduction).  This checks only the static
    geometry -- the dispatch decision for the batch is
    ``_can_use_fused_decode_kk`` once the projection has run.
    """
    if not _FUSED_DECODE_EPILOGUE or not _FUSED_DECODE_KK_PRE:
        return False
    if (
        envs_ascend.VLLM_ASCEND_RWKV7_DISABLE_TRITON
        or not _RWKV7_CONFIG.operator_enabled("kk_pre")
        or not _RWKV7_CONFIG.operator_enabled("epilogue")
        or not _RWKV7_CONFIG.recurrent_enabled()
        or not _RWKV7_CONFIG.recurrent_backend.uses_triton_t1
    ):
        return False
    if not _is_npu_available() or k.device.type != "npu" or k.numel() == 0:
        return False
    if k.ndim != 3 or k.shape != a.shape:
        return False
    # ``v`` may still be the model dtype here. The consuming kernel upcasts it
    # in-register, exactly as the gates chain used to via a separate cast, and
    # its own guard accepts those dtypes; requiring fp32 rejected every tensor
    # parallel degree whose gates path leaves ``v`` in bf16, which silently
    # dropped the whole decode batch onto the slow fallback (TP4 measured).
    if v.ndim != 3 or v.dtype not in _FUSED_DECODE_DTYPES:
        return False
    if v.shape[0] != k.shape[0] or v.shape[1] != k.shape[1]:
        return False
    if k.shape[2] != 64 or v.shape[2] != 64:
        return False
    if k_k.ndim != 2 or k_k.shape != k.shape[1:] or k_k.shape != k_a.shape:
        return False
    if k.dtype not in (torch.bfloat16, torch.float32) or a.dtype not in (
        torch.bfloat16,
        torch.float32,
    ):
        return False
    return all(t.is_contiguous() for t in (k, a, v, k_k, k_a))


def _can_use_fused_decode_kk(
    self,
    recurrent_cache: torch.Tensor,
    slot_ids: torch.Tensor,
    w: torch.Tensor,
    a: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r: torch.Tensor,
    g: torch.Tensor,
) -> bool:
    """Guard for the fused decode kernel fed the raw key (F1 path)."""
    if not _FUSED_DECODE_EPILOGUE or not _FUSED_DECODE_KK_PRE:
        return False
    if (
        envs_ascend.VLLM_ASCEND_RWKV7_DISABLE_TRITON
        or not _RWKV7_CONFIG.operator_enabled("kk_pre")
        or not _RWKV7_CONFIG.operator_enabled("epilogue")
        or not _RWKV7_CONFIG.recurrent_enabled()
        or not _RWKV7_CONFIG.recurrent_backend.uses_triton_t1
    ):
        return False
    if not _is_npu_available() or recurrent_cache.device.type != "npu":
        return False
    if recurrent_cache.ndim != 4 or recurrent_cache.dtype != torch.float32:
        return False
    _, H, D, V = recurrent_cache.shape
    if D != 64 or V != 64:
        return False
    B = slot_ids.shape[0]
    if slot_ids.dtype != torch.long or not slot_ids.is_contiguous():
        return False
    # ``w``/``a`` must be the fp32 the gate chain produces. ``k``/``v``/``r`` may
    # stay in the model dtype: the kernel upcasts them in-register, which is
    # exactly what rwkv7_cast4 did (layer 0 never runs the value lerp, so its
    # ``v`` stays a raw projection).
    for t in (w, a):
        if t.dtype != torch.float32 or not t.is_contiguous():
            return False
    model_dtypes = (torch.bfloat16, torch.float16, torch.float32)
    for t in (k, v, r):
        if t.dtype not in model_dtypes or not t.is_contiguous():
            return False
    if (
        w.shape != (B, H, D)
        or a.shape != (B, H, D)
        or k.shape != (B, H, D)
        or r.shape != (B, H, D)
        or v.shape != (B, H, V)
    ):
        return False
    if g.dtype not in _FUSED_DECODE_DTYPES or not g.is_contiguous():
        return False
    if g.shape != (B, H * V):
        return False
    local_r_k, local_w, local_b = _cached_epilogue_params(self)
    if (
        local_r_k.shape != (H, D)
        or local_w.shape != (H * V,)
        or local_b.shape != (H * V,)
    ):
        return False
    return all(t.is_contiguous() for t in (local_r_k, local_w, local_b))


def _can_use_fused_decode(
    self,
    recurrent_cache: torch.Tensor,
    slot_ids: torch.Tensor,
    w: torch.Tensor,
    kk: torch.Tensor,
    a: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r: torch.Tensor,
    g: torch.Tensor,
) -> bool:
    """Guard for the fused recurrent+epilogue kernel (mirrors both stock guards)."""
    if not _FUSED_DECODE_EPILOGUE:
        return False
    if (
        envs_ascend.VLLM_ASCEND_RWKV7_DISABLE_TRITON
        or not _RWKV7_CONFIG.operator_enabled("epilogue")
        or not _RWKV7_CONFIG.recurrent_enabled()
        or not _RWKV7_CONFIG.recurrent_backend.uses_triton_t1
    ):
        return False
    if not _is_npu_available() or recurrent_cache.device.type != "npu":
        return False
    if recurrent_cache.ndim != 4 or recurrent_cache.dtype not in (
        torch.float32,
        torch.bfloat16,
    ):
        # bf16 is only reachable through VLLM_ASCEND_RWKV7_STATE_DTYPE=bf16;
        # the kernel accumulates in fp32 and rounds only the stored row.
        return False
    _, H, D, V = recurrent_cache.shape
    if D != 64 or V != 64:
        return False
    B = slot_ids.shape[0]
    if slot_ids.dtype != torch.long or not slot_ids.is_contiguous():
        return False
    for t in (w, kk, a, k, v, r):
        if t.dtype != torch.float32 or not t.is_contiguous():
            return False
    if (
        w.shape != (B, H, D)
        or kk.shape != (B, H, D)
        or a.shape != (B, H, D)
        or k.shape != (B, H, D)
        or r.shape != (B, H, D)
        or v.shape != (B, H, V)
    ):
        return False
    if g.dtype not in _FUSED_DECODE_DTYPES or not g.is_contiguous():
        return False
    if g.shape != (B, H * V):
        return False
    local_r_k, local_w, local_b = _cached_epilogue_params(self)
    if (
        local_r_k.shape != (H, D)
        or local_w.shape != (H * V,)
        or local_b.shape != (H * V,)
    ):
        return False
    return all(t.is_contiguous() for t in (local_r_k, local_w, local_b))


def _decode_fallback_reason() -> str:
    """Explain why the fused decode epilogue was not used (config-level only).

    Per-batch shape/dtype guards can also reject a batch; that case reports the
    generic tail so a one-off rejection does not look like a misconfiguration.
    """
    config = _RWKV7_CONFIG
    if not _FUSED_DECODE_EPILOGUE:
        return "VLLM_ASCEND_RWKV7_FUSED_DECODE_EPILOGUE=0"
    if envs_ascend.VLLM_ASCEND_RWKV7_DISABLE_TRITON:
        return "VLLM_ASCEND_RWKV7_DISABLE_TRITON is set"
    if not config.operator_enabled("epilogue"):
        return "epilogue operator forced to the reference implementation"
    if not config.recurrent_enabled() or not config.recurrent_backend.uses_triton_t1:
        return (
            f"recurrent backend {config.recurrent_backend.value!r} does not use "
            "the triton t1 kernels"
        )
    return "runtime shape/dtype guard rejected this batch"


def _patch_decode_fused_epilogue():
    """Replace ``forward_decode_batch_with_cache`` with a fused-kernel version."""
    try:
        rwkv7_module = importlib.import_module("vllm_ascend.models.rwkv7")
        RWKV7Attention = rwkv7_module.RWKV7Attention
        from vllm_ascend.ops.triton.fla.rwkv7_recurrent_t1_cache import (
            rwkv7_recurrent_cache_rows_dense,
        )
        shift_delta = rwkv7_module._shift_delta
    except ImportError:
        return

    if getattr(RWKV7Attention, "_ASCEND_DECODE_FUSED", False):
        return

    original = RWKV7Attention.forward_decode_batch_with_cache

    def forward_decode_batch_with_cache(
        self,
        hidden_states,
        recurrent_cache,
        slot_ids,
        cached_shift_state,
        v_first,
        has_initial_state=None,
        delta=None,
        shift_cache=None,
    ):
        # Two ways to avoid materialising the shift delta, in priority order:
        # 1. cache-direct mode passes the state cache instead of a gathered row,
        #    so the row is read by slot id here;
        # 2. otherwise mix6 folds ``delta = cached - hidden`` in-register, which
        #    needs no delta tensor at all.
        if delta is None:
            if shift_cache is not None:
                from vllm_ascend.ops.triton.fla.rwkv7_shift_direct import (
                    rwkv7_delta_from_cache,
                )

                delta = rwkv7_delta_from_cache(
                    shift_cache[0], shift_cache[1], shift_cache[2], hidden_states
                )
            elif not _FUSED_DECODE_MIX6_DELTA:
                delta = shift_delta(cached_shift_state, hidden_states)
        # The fused path below normalises the raw key in-register, so the
        # projection must not materialise k_adj/kk for this one call. Any
        # fallback re-runs the projection with the flag cleared.
        previous_scope = getattr(self, "_ascend_decode_kk_fused_scope", False)
        previous_gates = getattr(self, "_ascend_decode_gates_fp32_scope", False)
        self._ascend_decode_kk_fused_scope = True
        self._ascend_decode_gates_fp32_scope = True
        try:
            r, w, k, v, kk, a, g, v_first_out = self._project_recurrent_inputs(
                hidden_states,
                delta,
                v_first,
                shift_cache=cached_shift_state if delta is None else None,
            )
        finally:
            self._ascend_decode_kk_fused_scope = previous_scope
            self._ascend_decode_gates_fp32_scope = previous_gates
        output = None
        dense_rows = rwkv7_recurrent_cache_rows_dense(recurrent_cache)
        if (
            dense_rows
            and kk is None
            and _can_use_fused_decode_kk(
                self, recurrent_cache, slot_ids, w, a, k, v, r, g
            )
        ):
            from vllm_ascend.ops.triton.fla.rwkv7_recurrent_epilogue_fused import (
                rwkv7_recurrent_epilogue_kk_fused,
            )

            try:
                local_r_k, local_w, local_b = _cached_epilogue_params(self)
                fused_out = rwkv7_recurrent_epilogue_kk_fused(
                    recurrent_cache,
                    slot_ids,
                    w,
                    a,
                    k,
                    v,
                    r,
                    self._ascend_k_k_fp32,
                    self._ascend_k_a_fp32,
                    local_r_k,
                    local_w,
                    local_b,
                    g,
                    self.g_norm.eps,
                    hidden_states.dtype,
                    False,
                    has_initial_state,
                )
            except Exception:
                dispatch_fallback(DispatchKind.EPILOGUE, "fused_kernel_exception")
                fused_out = None
            if fused_out is not None:
                dispatch_hit(DispatchKind.EPILOGUE)
                if _can_use_direct_linear(self.o_proj, fused_out):
                    output = _direct_linear(self.o_proj, fused_out)
                else:
                    output, _ = self.o_proj(fused_out)
        elif kk is not None and dense_rows and _can_use_fused_decode(
            self, recurrent_cache, slot_ids, w, kk, a, k, v, r, g
        ):
            from vllm_ascend.ops.triton.fla.rwkv7_recurrent_epilogue_fused import (
                rwkv7_recurrent_epilogue_fused,
            )

            try:
                local_r_k, local_w, local_b = _cached_epilogue_params(self)
                fused_out = rwkv7_recurrent_epilogue_fused(
                    recurrent_cache,
                    slot_ids,
                    w,
                    kk,
                    a,
                    k,
                    v,
                    r,
                    local_r_k,
                    local_w,
                    local_b,
                    g,
                    self.g_norm.eps,
                    hidden_states.dtype,
                    False,
                    has_initial_state,
                )
            except Exception:
                dispatch_fallback(DispatchKind.EPILOGUE, "fused_kernel_exception")
                fused_out = None
            if fused_out is not None:
                dispatch_hit(DispatchKind.EPILOGUE)
                if _can_use_direct_linear(self.o_proj, fused_out):
                    output = _direct_linear(self.o_proj, fused_out)
                else:
                    output, _ = self.o_proj(fused_out)
        if output is None:
            logger.warning_once(
                "RWKV7 decode fell back from the fused epilogue: %s",
                _decode_fallback_reason(),
            )
            if cached_shift_state is None and shift_cache is not None:
                # Cache-direct mode never gathers the shift rows, so the eager
                # fallback would be handed None. Rebuild exactly what the caller
                # skipped: row gather by slot, honouring the zero-state rule for
                # a request's first step.
                from vllm_ascend.ops.triton.mamba.state_index import (
                    gather_ssm_states_pair,
                )

                init = has_initial_state
                if init is None:
                    init = slot_ids.new_ones(slot_ids.shape, dtype=torch.bool)
                cached_shift_state, _ = gather_ssm_states_pair(
                    shift_cache[0], shift_cache[2], slot_ids, init
                )
            return original(
                self,
                hidden_states,
                recurrent_cache,
                slot_ids,
                cached_shift_state,
                v_first,
            )
        return output, hidden_states, v_first_out

    RWKV7Attention.forward_decode_batch_with_cache = forward_decode_batch_with_cache
    RWKV7Attention._ASCEND_DECODE_FUSED = True


def apply_patch():
    """
    Apply the RWKV7 Ascend patch.

    This function is idempotent - calling it multiple times has no additional
    effect after the first call.

    The patch integrates Ascend Triton kernels into the upstream RWKV7
    implementation when:
    - Triton is available
    - NPU hardware is available
    - Tensor shapes/dtypes are compatible
    - All tensors are contiguous

    When any condition fails, the exact upstream reference implementation
    is used instead.
    """
    _patch_rwkv7_recurrent_scan()
    _patch_rwkv7_recurrent_scan_varlen()
    _patch_finalize_attention_output()
    _patch_recurrent_inputs()
    _patch_lora_forward()
    _patch_prefill_entrypoints()
    _patch_prefill_kk_recurrent()
    _patch_linear_attention_metadata()
    _patch_decode_fused_epilogue()


# Apply the patch when this module is imported
apply_patch()
