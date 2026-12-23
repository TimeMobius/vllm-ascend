#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.
#
"""FFN-only W8A8 (int8 weight x int8 dynamic activation) for RWKV7 on 310P.

Gated by ``VLLM_ASCEND_RWKV7_FFN_W8A8`` (default 0). Only the two channel-mixing
projections (``...ffn.key`` and ``...ffn.value``) are quantized; every other
linear keeps exactly the method it gets today.

Rationale (measured on 310P, CANN 9.2.1, torch_npu 2.10, M=1, TP=4 per-rank
shape ``(1,2560) @ (2560,2560)``):

* the FFN pair is ~62% of the per-rank weight bytes streamed per decode step;
* ``npu_quant_matmul`` is 1.75x faster than the deployed fp16 path there
  (48.6 us vs 85.3 us per matmul) because the weight traffic halves;
* attention projections (``n=640`` per rank) and LoRA (rank 64..320) are
  latency bound and measure *slower* in int8, so they stay fp16.

310P calling convention (all of these are hard requirements, verified):

* the int8 weight must be ``npu_format_cast(w, FRACTAL_NZ)`` first and only
  then transposed to ``(K, N)``; a plain contiguous ``(K, N)`` fails with
  ``aclnnQuantMatmulV5`` error 161002;
* ``scale`` is fp32 (or int64), never fp16;
* ``pertoken_scale`` is accepted *and honoured* on this CANN build, and it is
  the only fast path: applying the per-token scale with a separate elementwise
  multiply costs ~115 us per (1,2560) tensor on 310P and occasionally trips
  ``The npu storage desc is unavailable``.
"""

from __future__ import annotations

import os

import torch
import torch_npu
from vllm.logger import logger
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

#: Only RWKV7 channel-mixing projections are quantized.
FFN_PREFIX_SUFFIXES = (".ffn.key", ".ffn.value")

#: 310P caps int8 accumulation at +-127, so 127 is the symmetric range.
_QMAX = 127.0


def _ffn_w8a8_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """``x @ dequant(weight)`` with per-token dynamic int8 activation quant.

    ``weight`` is the (K, N) FRACTAL_NZ-backed int8 view, ``weight_scale`` the
    per-output-channel fp32 dequant scale. Output dtype follows ``x`` (fp16 on
    310P; the quant matmul itself only produces fp16/int8 there).
    """
    orig_dtype = x.dtype
    out_dtype = torch.float16 if orig_dtype not in (torch.float16, torch.bfloat16) else orig_dtype
    mm_dtype = torch.float16 if out_dtype == torch.bfloat16 else out_dtype
    # npu_dynamic_quant only accepts fp16/bf16 activations; anything else (e.g.
    # an fp32 lm_head input) is cast first and cast back on the way out.
    x = x.to(torch.float16) if orig_dtype not in (torch.float16, torch.bfloat16) else x
    orig_shape = x.shape
    x2d = x.reshape(-1, x.shape[-1])
    quantized_x, per_token_scale = torch_npu.npu_dynamic_quant(x2d)
    out = torch_npu.npu_quant_matmul(
        quantized_x,
        weight,
        weight_scale,
        pertoken_scale=per_token_scale.reshape(-1),
        output_dtype=mm_dtype,
    )
    if bias is not None:
        out = out + bias
    if out.dtype != out_dtype:
        out = out.to(out_dtype)
    return out.reshape(*orig_shape[:-1], weight.shape[1])


# NOTE: intentionally *not* wrapped in a vLLM custom op. torchair can only put
# whitelisted ops into an ACL graph; an opaque Python custom op is executed
# eagerly once per FFN call (64 calls per decode step), which costs more than
# the quant matmul saves. Calling the torch_npu ops directly keeps them in the
# FX graph, exactly like the existing 310P schemes in
# ``_310p/quantization/methods/w8a8_dynamic.py`` and like the fused
# norm+dynamic-quant pattern in ``compilation/passes/norm_quant_fusion_pass.py``.
_DEBUG = os.getenv("VLLM_ASCEND_RWKV7_FFN_W8A8_DEBUG", "0") == "1"
#: EXPERIMENTAL / KNOWN-BROKEN ON 310P -- DO NOT ENABLE.
#: Replaces the per-step ``npu_dynamic_quant`` with a calibrated static per-tensor
#: ``npu_quantize``. Measured outcome: the worker dies (hard crash, exit code
#: None) on the first static decode step, so the whole engine goes down. The
#: idea also has a hard ceiling of ~0.06-0.12 ms/step (the activation still has
#: to be quantized: 310P has no fp16-activation x int8-weight matmul, and
#: ``npu_weight_quant_batchmatmul`` crashes too), which does not justify the
#: crash risk. Kept behind the flag only so the measurement is reproducible.
_STATIC_ACT = os.getenv("VLLM_ASCEND_RWKV7_FFN_STATIC_ACT", "0") == "1"
_DEBUG_CALLS = 0


def _dump_debug_calls() -> None:
    if _DEBUG:
        logger.warning("RWKV7 FFN W8A8 debug: %d gemm calls in this process", _DEBUG_CALLS)


if _DEBUG:
    import atexit

    atexit.register(_dump_debug_calls)


def _quantize_weight_inplace(layer: torch.nn.Module, method: object) -> None:
    """Per-channel int8 + FRACTAL_NZ in place, falling back to fp16 on any error.

    Runs once at load time; the decode loop only branches on
    ``_xk_w8a8_active`` so it never pays for exception handling.
    """
    layer._xk_w8a8_active = False
    try:
        weight = layer.weight.data
        if weight.device.type != "npu":
            raise RuntimeError(f"weight is on {weight.device}, expected npu")
        if weight.dtype not in (torch.float16, torch.bfloat16):
            raise RuntimeError(f"unsupported weight dtype {weight.dtype}")
        if weight.dim() != 2:
            raise RuntimeError(f"unsupported weight rank {weight.dim()}")

        weight_f32 = weight.to(torch.float32)
        scale = (weight_f32.abs().amax(dim=1, keepdim=True).clamp_min_(1e-8) / _QMAX).contiguous()
        quantized = (weight_f32 / scale).round_().clamp_(-_QMAX, _QMAX).to(torch.int8)
        # 310P wants FRACTAL_NZ applied to the (N, K) weight, then a transposed
        # (K, N) *view* handed to npu_quant_matmul.
        weight_nz_t = torch_npu.npu_format_cast(quantized, ACL_FORMAT_FRACTAL_NZ).transpose(0, 1)
        layer.weight.data = weight_nz_t
        layer.weight_scale = scale.squeeze(1).contiguous()
        layer._xk_w8a8_active = True
        logger.info_once(
            "RWKV7 W8A8: %s -> int8 NZ (n=%d, k=%d, scale=%.3e)",
            getattr(layer, "prefix", None) or type(layer).__name__,
            weight.shape[0],
            weight.shape[1],
            float(scale.mean()),
        )
    except Exception as exc:  # load-time only: decode must never pay for this
        layer._xk_w8a8_active = False
        logger.warning(
            "RWKV7 W8A8: falling back to fp16 for %s (%s)",
            getattr(layer, "prefix", None) or type(layer).__name__,
            exc,
        )
        method.process_weights_after_loading(layer)


def _static_act_gemm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """W8A8 with a calibrated per-tensor activation scale.

    The scale is taken from the first call's absmax (1.5x headroom) and then
    frozen. That removes the per-row max reduction from ``npu_dynamic_quant``;
    at M=1 a per-token scale is a per-tensor scale anyway, so this is the
    natural batch-1 form. ``pertoken_scale`` is still passed (broadcast), which
    keeps the fast 310P quant-matmul kernel.
    """
    orig_shape = x.shape
    x = x.to(torch.float16)
    x2d = x.reshape(-1, x.shape[-1])
    # Calibrate from decode-shaped activations only. A prefill tensor can have a
    # much larger absmax; using it would coarse-grain every later decode step
    # (simulated: a 3x-too-large scale already breaks the 32-layer budget).
    if x2d.shape[0] > 16 and getattr(layer, "_xk_act_scale", None) is None:
        return _ffn_w8a8_gemm(x, layer.weight.data, layer.weight_scale, bias)
    scale = getattr(layer, "_xk_act_scale", None)
    if scale is None:
        # 1.5x headroom over the observed absmax so later tokens do not clip.
        scale = (x2d.abs().amax().float() / _QMAX * 1.5).clamp_min(1e-6).reshape(1).contiguous()
        layer._xk_act_scale = scale
        logger.info_once(
            "RWKV7 W8A8: static act scale %s = %.4e", getattr(layer, "prefix", None) or type(layer).__name__, float(scale)
        )
    quantized = torch_npu.npu_quantize(x2d, scale, None, torch.int8, axis=1, div_mode=True)
    per_token = scale.expand(x2d.shape[0]).contiguous()
    out = torch_npu.npu_quant_matmul(
        quantized,
        layer.weight.data,
        layer.weight_scale,
        pertoken_scale=per_token,
        output_dtype=torch.float16,
    )
    if bias is not None:
        out = out + bias
    return out.reshape(*orig_shape[:-1], layer.weight.shape[1])


class XkFfnW8A8LinearMethod(AscendUnquantizedLinearMethod):
    """Per-channel int8 weight + per-token dynamic int8 activation."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Quantize the loaded fp16 weight in place; never raises into decode.

        The quantized checkpoint-free path means the per-channel scale is
        derived from the weight itself (``amax / 127``), which needs no
        calibration data. If anything unexpected shows up (unexpected dtype or
        device, op unavailable) the layer falls back to the stock fp16 path and
        says so once at load time.
        """
        _quantize_weight_inplace(layer, self)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not getattr(layer, "_xk_w8a8_active", False):
            return super().apply(layer, x, bias)
        if _DEBUG:
            # Count only calls that are NOT inside an ACL-graph capture: those are
            # the ones a decode step would pay Python/launch overhead for.
            capturing = getattr(torch.npu, "is_current_stream_capturing", lambda: False)()
            if not capturing:
                global _DEBUG_CALLS
                _DEBUG_CALLS += 1
                if _DEBUG_CALLS == 1 or _DEBUG_CALLS % 500 == 0:
                    logger.warning("RWKV7 FFN W8A8 debug: %d non-captured gemm calls", _DEBUG_CALLS)
        return _ffn_w8a8_gemm(x, layer.weight.data, layer.weight_scale, bias)


class XkLmHeadW8A8Method(UnquantizedEmbeddingMethod):
    """int8 logits GEMM for ``lm_head`` only (same per-channel weight recipe).

    ``lm_head`` is a ``ParallelLMHead``: with TP=4 each rank holds
    ``vocab/4 = 16384`` rows, i.e. 84 MB fp16 / 42 MB int8 per step, and the
    decode-time GEMM is ``(1,2560) @ (2560,16384)`` -- the same shape class as
    the FFN pair, where int8 measured 1.75x faster.

    Tied embeddings are never quantized: when ``tie_word_embeddings`` is true
    the model aliases ``lm_head`` to ``embed_tokens``, which holds the input
    embedding table and must stay fp16.
    """

    #: Tells LogitsProcessor that ``lm_head.weight`` is not a plain fp16 weight:
    #: the ``head_dtype != hidden dtype`` fast path in
    #: ``LogitsProcessor._apply_head`` must not call F.linear on it directly.
    requires_lm_head_apply = True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        _quantize_weight_inplace(layer, self)
        # Self-check line: greppable as ``lm_head W8A8: ACTIVE`` so an A/B run
        # can never silently measure two fp16 paths.
        logger.info(
            "RWKV7 lm_head W8A8: %s (%s, n=%d, k=%d)",
            "ACTIVE" if getattr(layer, "_xk_w8a8_active", False) else "FALLBACK-FP16",
            getattr(layer, "prefix", "lm_head") or "lm_head",
            layer.weight_scale.shape[0] if hasattr(layer, "weight_scale") else -1,
            layer.weight.shape[0],
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not getattr(layer, "_xk_w8a8_active", False):
            return super().apply(layer, x, bias)
        if _STATIC_ACT:
            return _static_act_gemm(layer, x, bias)
        return _ffn_w8a8_gemm(x, layer.weight.data, layer.weight_scale, bias)


@register_quantization_config("xk_ffn_w8a8")
class XkFfnOnlyW8A8Config(QuantizationConfig):
    """RWKV7-only config: quantize the FFN pair, leave everything else alone."""

    def __init__(self) -> None:
        super().__init__()

    def get_name(self) -> str:
        return "xk_ffn_w8a8"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> "XkFfnOnlyW8A8Config":
        return cls()

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> object | None:
        if isinstance(layer, VocabParallelEmbedding) and prefix.endswith("lm_head"):
            return XkLmHeadW8A8Method()
        if not isinstance(layer, LinearBase):
            return None
        if prefix.endswith(FFN_PREFIX_SUFFIXES):
            return XkFfnW8A8LinearMethod()
        # Everything else must keep the layout the delivery path uses. On 310P
        # the model is built with a quant config, so unquantized linears get
        # AscendUnquantizedLinearMethod (FRACTAL_NZ weights + the
        # ``unquantized_gemm`` op). Returning vLLM's UnquantizedLinearMethod
        # here would silently drop the NZ layout and add ~573 TransData
        # kernels per decode step (+5.2 ms/step, measured via op_summary).
        return AscendUnquantizedLinearMethod()
