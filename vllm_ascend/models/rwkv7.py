# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only RWKV7 model."""

import os
import time
import re
from collections.abc import Iterable
from dataclasses import replace
from itertools import islice
from math import log2
from typing import Final

import torch
import torch.nn.functional as F
import vllm.envs as envs_vllm
from vllm_ascend.models.rwkv7_batched_prefill import (
    batched_varlen_scan as _batched_varlen_scan,
)
from torch import nn
from transformers.activations import ACT2FN as HF_ACT2FN
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, ModelConfig, VllmConfig, get_current_vllm_config
from vllm.distributed.parallel_state import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    model_parallel_is_initialized,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsAttentionFree,
    SupportsMambaPrefixCaching,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    make_layers,
    maybe_prefix,
)
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backends.linear_attn import LinearAttentionMetadata
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec

try:  # triton-ascend is optional; the reference path stays available without it
    from vllm_ascend.ops.triton.fla.rwkv7_norm import rwkv7_norm as _rwkv7_norm
    from vllm_ascend.ops.triton.fla.rwkv7_postproj import rwkv7_delta as _rwkv7_delta
    from vllm_ascend.ops.triton.fla.rwkv7_postproj import (
        rwkv7_shift_addcmul as _rwkv7_shift_addcmul,
    )
except ImportError:  # pragma: no cover - non-triton environments
    _rwkv7_norm = None
    _rwkv7_delta = None
    _rwkv7_shift_addcmul = None

from vllm_ascend import envs
from vllm_ascend.device.device_config import is_310p
from vllm_ascend.ops.triton.fla import fused_recurrent_rwkv7
from vllm_ascend.ops.triton.fla.rwkv7_token_shift import (
    can_use_token_shift_varlen,
    token_shift_varlen_fused,
)
from vllm_ascend.ops.triton.mamba.state_index import (
    gather_ssm_states,
    gather_ssm_states_pair,
    scatter_ssm_states_,
    scatter_ssm_states_pair_,
)

# Fused varlen token shift: one Triton launch plus two output allocations.
# The kernel derives both request boundaries from ``query_start_loc`` in
# registers, so the wrapper no longer materialises position-to-request maps
# with two ``torch.full`` + two scatter launches per layer. That host work, not
# the kernel, was why the earlier fused variant lost to the eager
# decomposition; the switch stays so A/B boots can restore the eager path.
# Decode elementwise merges (each independently revertable to 0):
#   ..._GNORM_FUSED=1  : group-norm via one F.layer_norm instead of the manual
#                        mean/var/rsqrt/scale/shift chain (~8 launches per layer);
#   ..._CONST_CACHE=1  : cache the fp32 copies of the constant weights
#                        (g_norm weight/bias, k_k, k_a) instead of casting per call;
#   ..._STEP_FUSED=1   : build the recurrent state with torch.addcmul instead of
#                        mul+add pairs in _rwkv7_recurrent_step.
_GNORM_FUSED = os.getenv("VLLM_ASCEND_RWKV7_GNORM_FUSED", "1") != "0"
_CONST_CACHE = os.getenv("VLLM_ASCEND_RWKV7_CONST_CACHE", "1") != "0"
_STEP_FUSED = os.getenv("VLLM_ASCEND_RWKV7_STEP_FUSED", "1") != "0"

# Use the dedicated AscendC decode-step kernel (state update + output projection in
# one launch) instead of the ~15-op torch fallback.  Off by default until the
# packaged kernel is validated on the target board.
_DECODE_STEP_OP = os.getenv("VLLM_ASCEND_RWKV7_DECODE_STEP_OP", "0") == "1"


def _decode_step_op_ready() -> bool:
    if not _DECODE_STEP_OP:
        return False
    try:
        import vllm_ascend.vllm_ascend_C  # noqa: F401

        return hasattr(torch.ops._C_ascend, "npu_rwkv7_decode_step_310p")
    except Exception:
        return False

# Decode light-casts: keep the projection outputs in fp16 and let the fp32 state
# upcast them (torch promotes automatically), and fuse the recurrence's
# mul+reduce into one einsum.  Both are revertable with =0.
# Measured NEGATIVE on 310P (2026-12-12 same-session A/B on top of FFN_W8A8=1):
# C1 53.41 -> 52.83, C4 153.2 -> 150.9, C8 273.2 -> 270.1.  Keeping r/a/k/v in
# fp16 makes each recurrence op upcast its own operands, so it adds kernels
# instead of removing casts.  Left available (=1) for other shapes, off by default.
_LIGHT_CASTS = os.getenv("VLLM_ASCEND_RWKV7_LIGHT_CASTS", "0") == "1"

# Decode state IO without the mask pass: in the decode path every slot already
# holds state (the gather is called with has_initial_state=None) and the scheduled
# slots are real ones.  The mask therefore only costs ops: >=0 compare, safe-index
# where, a read-back of the previous rows and a second where, per cache, per layer.
# VLLM_ASCEND_RWKV7_STATE_IO_ALL_VALID=0 restores the masked path.
_STATE_IO_ALL_VALID = os.getenv("VLLM_ASCEND_RWKV7_STATE_IO_ALL_VALID", "1") != "0"
def _resolve_state_io_assume_valid() -> bool:
    """Whether the gather may skip the invalid-row mask pass.

    The gather helper already zeroes rows whose request has no state yet, so the
    separate GreaterEqual/ZerosLike/SelectV2 pass is redundant whenever every row
    of the batch is valid, which is what a pure decode batch looks like. Skipping
    it is worth 0.43 ms/step on 310P. Default it to True on 310P only and leave
    every other SoC on the upstream behaviour, so this optimisation cannot change
    what 910B executes; VLLM_ASCEND_RWKV7_STATE_IO_ASSUME_VALID overrides either
    way.
    """
    raw = os.getenv("VLLM_ASCEND_RWKV7_STATE_IO_ASSUME_VALID")
    if raw is not None:
        return raw != "0"
    try:
        return "310P" in torch.npu.get_device_name(0).upper()
    except Exception:
        return False


_STATE_IO_ASSUME_VALID = _resolve_state_io_assume_valid()
# one-shot debug: assert the "all decode slots are valid" invariant once per process
_STATE_IO_AUDIT = os.getenv("VLLM_ASCEND_RWKV7_STATE_IO_AUDIT", "0") == "1"

_RWKV7_TOKEN_SHIFT_FUSED = os.getenv(
    "VLLM_ASCEND_RWKV7_ENABLE_TOKEN_SHIFT_FUSED", "1"
).strip().lower() not in ("", "0", "false", "no", "off")

# Snapshot the RWKV7 configuration once per process so the dispatch hot paths
# never re-resolve environment variables per decode step.
_RWKV7_CONFIG = envs.resolve_rwkv7_config()

logger = init_logger(__name__)

# Batched prefill pays off while the longest scheduled sequence stays within this
# factor of the shortest; wider spreads fall back to the per-sequence loop. Once
# the varlen boundary bug was fixed the plain loop measured better across the
# concurrency sweep (peak 121.7 vs 118.4 tok/s), so the batched path is opt-in.
_BATCHED_PREFILL_MAX_SPREAD = float(
    os.environ.get("VLLM_ASCEND_RWKV7_BATCHED_PREFILL_MAX_SPREAD", "0.0")
)

# Optional device-timeline profiling for the prefill attention block. The
# three prefill entry points (``forward_prefill_batch``,
# ``forward_prefill_cache_all`` and ``forward_prefill_batch_cache_all``) each
# record one start event, two split events and one end event per layer, which
# yields the project / scan / finalize segments. Events are recorded on the
# current stream and only read back once a full model (32 layers) has been
# collected, so the default path allocates nothing and the profiling path pays
# one coarse flush per forward instead of a per-segment synchronisation.
_PREFILL_PROFILE_ENABLED = os.getenv(
    "VLLM_ASCEND_RWKV7_PREFILL_PROFILE", "0"
).strip().lower() in ("1", "true", "yes", "on")


class _PrefillProfile:
    """Env-gated project/scan/finalize device timers for one prefill block."""

    SEGMENTS = ("project", "scan", "finalize")
    LAYERS_PER_FLUSH = 32

    def __init__(self) -> None:
        self.pending: list[tuple[str, list]] = []
        self.layers = 0
        self.announced = False

    @property
    def enabled(self) -> bool:
        return _PREFILL_PROFILE_ENABLED

    def begin(self):
        """Start a four-event timeline for one layer, or ``None`` when off."""
        if not _PREFILL_PROFILE_ENABLED:
            return None
        # Events cannot be created or recorded inside a captured stream.
        try:
            if torch.npu.is_current_stream_capturing():
                return None
        except Exception:
            pass
        if not self.announced:
            self.announced = True
            print("[PV] prefill segment profiling is enabled", flush=True)
        events = [torch.npu.Event(enable_timing=True) for _ in range(4)]
        events[0].record()
        return events

    @staticmethod
    def split(events, index: int) -> None:
        """Close segment ``index`` (1 = after project, 2 = after scan)."""
        if events is not None:
            events[index].record()

    def end(self, tag: str, events) -> None:
        """Close the finalize segment and flush after a full model's layers."""
        if events is None:
            return
        events[3].record()
        self.pending.append((tag, events))
        self.layers += 1
        if self.layers % self.LAYERS_PER_FLUSH == 0:
            self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        grouped: dict[str, list[list]] = {}
        for tag, events in self.pending:
            grouped.setdefault(tag, []).append(events)
        for tag, batches in grouped.items():
            totals = [0.0, 0.0, 0.0]
            for events in batches:
                for seg in range(3):
                    totals[seg] += events[seg].elapsed_time(events[seg + 1])
            count = len(batches)
            means = [total / count for total in totals]
            print(
                "[PV] %s layers=%d project=%.2f ms scan=%.2f ms "
                "finalize=%.2f ms total=%.2f ms"
                % (tag, count, means[0], means[1], means[2], sum(means)),
                flush=True,
            )
        self.pending = []


_PREFILL_PROFILE = _PrefillProfile()


def _log_decode_policy_once(attention: nn.Module) -> None:
    """Print the resolved RWKV7 decode policy once per process.

    The tuned and reference decode paths differ by ~2x in device time and by
    which kernels appear in a profile, but nothing in the log used to say which
    one was active: a launcher that forgot ``VLLM_ASCEND_RWKV7_PRESET`` silently
    dropped to the reference decomposition. Log the resolved policy (and the
    knob that changes it) at model load so that cannot happen silently again.
    """
    config = _RWKV7_CONFIG
    tuned = config.tuned_decode_enabled()
    logger.info_once(
        "RWKV7 decode policy: preset=%s recurrent=%s epilogue=%s tp=%d "
        "local_heads=%d fused_decode=%s",
        config.preset.value,
        config.recurrent_backend.value,
        "triton" if config.operator_enabled("epilogue") else "reference",
        attention.tp_size,
        attention.local_num_heads,
        "tuned" if tuned else "reference",
    )
    if not tuned:
        logger.warning_once(
            "RWKV7 decode is running the untuned reference path (~2x device "
            "work); set VLLM_ASCEND_RWKV7_PRESET=throughput (or "
            "VLLM_ASCEND_RWKV7_RECURRENT_BACKEND=triton_t1_cache) unless the "
            "reference path is intentional."
        )

LOG_DECAY_SCALE = -0.6065306597126334


def _resolve_runtime_state_dtype() -> torch.dtype:
    """State dtype for the three RWKV7 mamba states.

    fp32 (default) is the upstream-exact layout. bf16 is an opt-in memory
    feature: it halves the mamba state allocation (2x KV-cache capacity) and
    keeps the 5.37 GB/step of state traffic at half the bytes.  Measured, the
    decode-latency effect is only ~-2 % because the recurrent kernel is not
    HBM-bound.  The kernels accumulate in fp32 either way; only the stored row
    is rounded.
    """
    choice = str(envs.VLLM_ASCEND_RWKV7_STATE_DTYPE).strip().lower()
    if choice in ("", "fp32", "float32"):
        return torch.float32
    if choice in ("bf16", "bfloat16"):
        return torch.bfloat16
    if choice in ("fp16", "float16"):
        return torch.float16
    raise ValueError(
        "VLLM_ASCEND_RWKV7_STATE_DTYPE must be one of fp32/bf16/fp16, "
        f"got {choice!r}"
    )


RWKV7_RUNTIME_DTYPE = _resolve_runtime_state_dtype()
# Experimental RWKV7 integrations retained for validation. Breakable cudagraph
# capture crashes deep in setup, so validation rejects it early with a clear
# NotImplementedError instead of failing mid-capture.
_RWKV7_BREAKABLE_CUDAGRAPH_SUPPORTED: Final = False
EPILOGUE_ROWS_CANDIDATES: Final = (1, 2, 4, 8, 16)
EPILOGUE_ROWS_CALIBRATED_HEADS: Final = 16
# Each tuple is (ROWS, polynomial coefficients), fitted from the NPU sweep in
# test_workspaces/rwkv7_tuning for H=16 and D=V=64.
EPILOGUE_ROWS_FORMULA_COEFFICIENTS: Final = (
    (1, (0.1645586580, -1.2508591925, 4.0741289155, -2.5356303381, 2.7801110277)),
    (2, (0.0875258441, -0.6905621262, 2.2647690288, -1.4036399069, 2.5178118645)),
    (4, (0.0636931947, -0.6203558214, 2.2709590523, -1.9948115067, 3.2076833550)),
    (8, (0.0235535208, -0.1348864894, 0.3756985597, -0.1394841317, 4.9003592273)),
    (16, (-0.0141958960, 0.3891387020, -1.8263008726, 2.3748998952, 8.7918763541)),
)
# The fit above is indexed by ``total_rows`` alone, but it was measured at H=16,
# where a 16-row tile is exactly one token's worth of heads. At H=40 (this
# model) the same tile spans 16 heads of a single token, and the geometry that
# made ROWS=16 win at large batches no longer holds: measuring the corr kernel
# at H=40/V=64/D=64 gives 1760us for ROWS=8 against 3074us for ROWS=16 at
# 163840 rows, 223/402us at 20480 rows and 8277/12920us at 640000 rows
# (ROWS<=4 is within 2% of 8 but never faster). So prefill-sized launches pin
# ROWS=8; launches below the threshold keep the fitted choice, which is what
# decode uses (c=128 single-token decode is 5120 rows).
EPILOGUE_ROWS_LARGE_LAUNCH: Final = 8
EPILOGUE_ROWS_LARGE_MIN_ROWS: Final = 20480
_NATIVE_RWKV7_BLOCK_RE = re.compile(r"blocks\.(\d+)\.(.+)")

_NATIVE_RWKV7_TOP_LEVEL_NAME_MAP = {
    "emb.weight": "model.embed_tokens.weight",
    "ln_out.weight": "model.norm.weight",
    "ln_out.bias": "model.norm.bias",
    "head.weight": "lm_head.weight",
}

_NATIVE_RWKV7_BLOCK_NAME_MAP = {
    "ln1.weight": "attn_norm.weight",
    "ln1.bias": "attn_norm.bias",
    "ln2.weight": "ffn_norm.weight",
    "ln2.bias": "ffn_norm.bias",
    "att.x_r": "attn.x_r",
    "att.x_w": "attn.x_w",
    "att.x_k": "attn.x_k",
    "att.x_v": "attn.x_v",
    "att.x_a": "attn.x_a",
    "att.x_g": "attn.x_g",
    "att.k_k": "attn.k_k",
    "att.k_a": "attn.k_a",
    "att.r_k": "attn.r_k",
    "att.receptance.weight": "attn.r_proj.weight",
    "att.key.weight": "attn.k_proj.weight",
    "att.value.weight": "attn.v_proj.weight",
    "att.output.weight": "attn.o_proj.weight",
    "att.ln_x.weight": "attn.g_norm.weight",
    "att.ln_x.bias": "attn.g_norm.bias",
    "ffn.x_k": "ffn.x_k",
    "ffn.key.weight": "ffn.key.weight",
    "ffn.value.weight": "ffn.value.weight",
}

_NATIVE_RWKV7_LORA_SPECS = {
    "att.w1": ("attn.w_lora.lora.0.weight", "transpose"),
    "att.w2": ("attn.w_lora.lora.2.weight", "transpose"),
    "att.w0": ("attn.w_lora.lora.2.bias", "squeeze"),
    "att.a1": ("attn.a_lora.lora.0.weight", "transpose"),
    "att.a2": ("attn.a_lora.lora.2.weight", "transpose"),
    "att.a0": ("attn.a_lora.lora.2.bias", "squeeze"),
    "att.g1": ("attn.g_lora.lora.0.weight", "transpose"),
    "att.g2": ("attn.g_lora.lora.2.weight", "transpose"),
    "att.v1": ("attn.v_lora.lora.0.weight", "transpose"),
    "att.v2": ("attn.v_lora.lora.2.weight", "transpose"),
    "att.v0": ("attn.v_lora.lora.2.bias", "squeeze"),
}


def get_tp_world_size() -> int:
    return (
        get_tensor_model_parallel_world_size() if model_parallel_is_initialized() else 1
    )


def get_tp_rank() -> int:
    return get_tensor_model_parallel_rank() if model_parallel_is_initialized() else 0


def select_epilogue_rows(num_tokens: int, num_heads: int) -> int:
    """Select ROWS by minimizing the calibrated duration formula."""
    total_rows = num_tokens * num_heads
    if total_rows <= 0:
        return 1
    calibrated_batch = total_rows / EPILOGUE_ROWS_CALIBRATED_HEADS
    log_batch = log2(max(calibrated_batch, 1.0))

    def predicted_duration(model: tuple[int, tuple[float, ...]]) -> float:
        rows, coefficients = model
        value = 0.0
        for coefficient in coefficients:
            value = value * log_batch + coefficient
        return max(0.0, value)

    available_models = tuple(
        model
        for model in EPILOGUE_ROWS_FORMULA_COEFFICIENTS
        if model[0] in EPILOGUE_ROWS_CANDIDATES and model[0] <= total_rows
    )
    if total_rows >= EPILOGUE_ROWS_LARGE_MIN_ROWS:
        return EPILOGUE_ROWS_LARGE_LAUNCH
    return min(available_models, key=predicted_duration)[0]


def sqrelu(x: torch.Tensor) -> torch.Tensor:
    # ``relu(x) ** 2`` is two elementwise launches upstream; the fused
    # triton-ascend kernel emits one and keeps the reference rounding.
    if x.device.type == "npu" and x.dtype in (torch.bfloat16, torch.float16):
        from vllm_ascend.ops.triton.fla.rwkv7_postproj import rwkv7_sqrelu

        return rwkv7_sqrelu(x)
    return torch.relu(x).square()


def _shift_delta(
    cached_state: torch.Tensor, hidden_states: torch.Tensor
) -> torch.Tensor:
    """``cached_state.to(dtype) - hidden_states`` in one launch when possible."""
    if _rwkv7_delta is None:
        return cached_state.to(hidden_states.dtype) - hidden_states
    return _rwkv7_delta(cached_state, hidden_states)


def get_activation_fn(name: str):
    if name == "sqrelu":
        return sqrelu
    if name not in HF_ACT2FN:
        raise ValueError(f"Unsupported RWKV7 activation: {name}")
    return HF_ACT2FN[name]


def _transform_native_rwkv7_tensor(
    tensor: torch.Tensor, transform: str | None
) -> torch.Tensor:
    if transform == "transpose":
        return tensor.transpose(0, 1)
    if transform == "squeeze":
        return tensor.reshape(-1)
    return tensor


def _iter_rwkv7_weight_aliases(
    name: str, tensor: torch.Tensor
) -> Iterable[tuple[str, torch.Tensor]]:
    mapped_top_level_name = _NATIVE_RWKV7_TOP_LEVEL_NAME_MAP.get(name)
    if mapped_top_level_name is not None:
        yield mapped_top_level_name, tensor
        return
    if name == "model.embeddings.weight":
        yield "model.embed_tokens.weight", tensor
        return

    match = _NATIVE_RWKV7_BLOCK_RE.fullmatch(name)
    if match is None:
        yield name, tensor
        return

    layer_idx = int(match.group(1))
    suffix = match.group(2)
    prefix = f"model.layers.{layer_idx}"
    if suffix == "ln0.weight" and layer_idx == 0:
        yield f"{prefix}.pre_norm.weight", tensor
        return
    if suffix == "ln0.bias" and layer_idx == 0:
        yield f"{prefix}.pre_norm.bias", tensor
        return

    mapped_name = _NATIVE_RWKV7_BLOCK_NAME_MAP.get(suffix)
    if mapped_name is not None:
        transform = "squeeze" if suffix in {"att.k_k", "att.k_a", "ffn.x_k"} else None
        yield f"{prefix}.{mapped_name}", _transform_native_rwkv7_tensor(tensor, transform)
        return

    lora_spec = _NATIVE_RWKV7_LORA_SPECS.get(suffix)
    if lora_spec is None or (suffix.startswith("att.v") and layer_idx == 0):
        return
    mapped_name, transform = lora_spec
    yield f"{prefix}.{mapped_name}", _transform_native_rwkv7_tensor(tensor, transform)


def token_shift_with_cache(
    hidden_states: torch.Tensor, cached_state: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    delta = torch.empty_like(hidden_states)
    if hidden_states.shape[0] == 0:
        final_state = (
            cached_state if cached_state is not None else hidden_states.new_empty(0)
        )
        return delta, final_state

    if cached_state is None:
        delta[0] = -hidden_states[0]
    else:
        delta[0] = cached_state.to(hidden_states.dtype) - hidden_states[0]
    if hidden_states.shape[0] > 1:
        delta[1:] = hidden_states[:-1] - hidden_states[1:]
    final_state = hidden_states[-1].to(
        cached_state.dtype if cached_state is not None else hidden_states.dtype
    )
    return delta, final_state


def token_shift_with_cache_varlen(
    hidden_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    cached_state: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if _RWKV7_TOKEN_SHIFT_FUSED and can_use_token_shift_varlen(
        hidden_states, query_start_loc, cached_state
    ):
        return token_shift_varlen_fused(hidden_states, query_start_loc, cached_state)
    delta = torch.empty_like(hidden_states)
    if hidden_states.shape[0] == 0:
        if cached_state is not None:
            return delta, cached_state
        return delta, hidden_states.new_empty((0, hidden_states.shape[-1]))

    delta[1:] = hidden_states[:-1] - hidden_states[1:]
    first_token_indices = query_start_loc[:-1].to(dtype=torch.long)
    if cached_state is None:
        delta[first_token_indices] = -hidden_states.index_select(0, first_token_indices)
    else:
        delta[first_token_indices] = cached_state.to(
            hidden_states.dtype
        ) - hidden_states.index_select(0, first_token_indices)

    last_token_indices = (query_start_loc[1:] - 1).to(dtype=torch.long)
    final_state = hidden_states.index_select(0, last_token_indices).to(
        cached_state.dtype if cached_state is not None else hidden_states.dtype
    )
    return delta, final_state


def _custom_op_optional_tensor(
    tensor: torch.Tensor | None,
    *,
    like: torch.Tensor,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if tensor is not None:
        return tensor
    return like.new_empty((0,), dtype=dtype or like.dtype)


def _custom_op_tensor_or_none(tensor: torch.Tensor) -> torch.Tensor | None:
    return None if tensor.numel() == 0 else tensor


def _rwkv7_recurrent_step(
    recurrent_state: torch.Tensor,
    w: torch.Tensor,
    kk: torch.Tensor,
    a: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    if _LIGHT_CASTS:
        # ellipsis so the same code works for [H,K,V] (eager decode) and
        # [B,H,K,V] (the graph-capture pass runs with the batch dim present).
        sa = torch.einsum("...kv,...k->...v", recurrent_state, -kk)
    else:
        sa = (recurrent_state * (-kk).unsqueeze(-1)).sum(dim=-2)
    if _STEP_FUSED:
        state = torch.exp(w).unsqueeze(-1) * recurrent_state
        state = torch.addcmul(state, (kk * a).unsqueeze(-1), sa.unsqueeze(-2))
        return torch.addcmul(state, k.unsqueeze(-1), v.unsqueeze(-2))
    return (
        torch.exp(w).unsqueeze(-1) * recurrent_state
        + (kk * a).unsqueeze(-1) * sa.unsqueeze(-2)
        + k.unsqueeze(-1) * v.unsqueeze(-2)
    )


def _rwkv7_recurrent_scan(
    r: torch.Tensor,
    w: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kk: torch.Tensor,
    a: torch.Tensor,
    initial_state: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if initial_state is None:
        recurrent_state = torch.zeros(
            r.shape[1],
            r.shape[2],
            v.shape[2],
            device=r.device,
            dtype=torch.float32,
        )
    else:
        recurrent_state = initial_state.to(torch.float32)

    outputs: list[torch.Tensor] = []
    for idx in range(r.shape[0]):
        recurrent_state = _rwkv7_recurrent_step(
            recurrent_state,
            w[idx],
            kk[idx],
            a[idx],
            k[idx],
            v[idx],
        )
        outputs.append((recurrent_state * r[idx].unsqueeze(-1)).sum(dim=-2))

    return torch.stack(outputs, dim=0), recurrent_state


_VARLEN_BOUNDS_CACHE: dict[tuple[int, int], list[int]] = {}


def _varlen_seq_bounds(
    query_start_loc: torch.Tensor,
    seq_bounds_cpu: torch.Tensor | None,
    total_tokens: int,
) -> list[int] | None:
    """Return host-side sequence boundaries for the varlen recurrent scan.

    ``int(query_start_loc[i].item())`` synchronises the stream, which is illegal
    while an ACL graph is captured and pure overhead outside it. Prefer the
    caller's CPU copy, then vllm's own ``query_start_loc_cpu``, and finally a
    uniform-batch reconstruction (the same trick GDN uses on 310P).

    Only the uniform reconstruction is cached, keyed by both the sequence count
    and the token count: that case is a pure function of those two numbers. A
    real varlen batch can have the same sequence count with different
    boundaries, so caching the metadata-derived copy would hand the next batch
    the previous batch's splits.
    """
    if seq_bounds_cpu is not None:
        return [int(v) for v in seq_bounds_cpu.tolist()]
    n_seq = int(query_start_loc.numel()) - 1
    try:
        from vllm.forward_context import get_forward_context

        ctx = get_forward_context()
        attn_metadata = getattr(ctx, "attn_metadata", None)
        metas = (
            list(attn_metadata.values())
            if isinstance(attn_metadata, dict)
            else [attn_metadata]
        )
        for meta in metas:
            cpu = getattr(meta, "query_start_loc_cpu", None)
            if cpu is None or not torch.is_tensor(cpu):
                continue
            if cpu.device.type != "cpu" or cpu.numel() - 1 != n_seq:
                continue
            return [int(v) for v in cpu.tolist()]
    except Exception:
        pass
    # Outside capture the real boundaries are one sync away; prefer them over the
    # uniform reconstruction, which is only valid for equal-length batches and
    # silently mis-slices a ragged batch (corrupting the recurrent state).
    try:
        capturing = bool(torch.npu.is_current_stream_capturing())
    except Exception:
        capturing = False
    if not capturing:
        bounds = [int(v) for v in query_start_loc.cpu().tolist()]
        if len(bounds) - 1 == n_seq:
            return bounds

    if n_seq > 0 and total_tokens % n_seq == 0:
        key = (n_seq, total_tokens)
        cached = _VARLEN_BOUNDS_CACHE.get(key)
        if cached is not None:
            return cached
        step = total_tokens // n_seq
        bounds = [idx * step for idx in range(n_seq + 1)]
        _VARLEN_BOUNDS_CACHE[key] = bounds
        return bounds
    return None


def _rwkv7_recurrent_scan_varlen(
    r: torch.Tensor,
    w: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kk: torch.Tensor,
    a: torch.Tensor,
    query_start_loc: torch.Tensor,
    initial_state: torch.Tensor | None,
    seq_bounds_cpu: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    outputs: list[torch.Tensor] = []
    final_states: list[torch.Tensor] = []
    num_sequences = query_start_loc.numel() - 1

    # Chunked prefill: the WY transform stays in torch (shared with
    # ``rwkv7_chunked_prefill``) and the inter-chunk state recursion runs in the
    # AscendC ``Rwkv7ChunkFwdH`` kernel. Gated by env so the production scalar
    # path stays untouched by default.
    if os.environ.get("VLLM_ASCEND_RWKV7_CHUNKED_PREFILL") == "1":
        ck_bounds = _varlen_seq_bounds(query_start_loc, seq_bounds_cpu, int(r.shape[0]))
        if ck_bounds is not None:
            from vllm_ascend.models.rwkv7_chunked_prefill import chunked_varlen_scan

            _ck_t0 = time.perf_counter()
            ck_out, ck_state = chunked_varlen_scan(
                r, w, k, v, kk, a, ck_bounds,
                initial_state=initial_state,
                use_kernel=True,
            )
            if os.environ.get("VLLM_ASCEND_RWKV7_CHUNKED_CHECK") == "1":
                ref_out, ref_state = chunked_varlen_scan(
                    r, w, k, v, kk, a, ck_bounds,
                    initial_state=initial_state,
                    use_kernel=False,
                )
                print(
                    "[CHUNKED-CHECK] T=%d n=%d out_diff=%.3e state_diff=%.3e"
                    % (
                        int(r.shape[0]),
                        len(ck_bounds) - 1,
                        (ck_out.float() - ref_out.float()).abs().max().item(),
                        (ck_state - ref_state).abs().max().item(),
                    ),
                    flush=True,
                )
            if os.environ.get("VLLM_ASCEND_RWKV7_CHUNKED_DEBUG") == "1":
                print(
                    "[CHUNKED] T=%d n=%d host=%.2f ms"
                    % (
                        int(r.shape[0]),
                        len(ck_bounds) - 1,
                        (time.perf_counter() - _ck_t0) * 1e3,
                    ),
                    flush=True,
                )
            return ck_out, ck_state

    # AscendC backend (must precede the single-sequence fast path, otherwise a
    # lone long prompt never reaches the custom operator). One launch per
    # sequence; the kernel maps batch*head blocks onto the AI cores.
    if os.environ.get("VLLM_ASCEND_RWKV7_ASCENDC_DEBUG") == "1":
        print(
            "[ASCAN] enter n_seq=%d backend=%s enabled=%s has_op=%s"
            % (
                num_sequences,
                _RWKV7_CONFIG.recurrent_backend,
                _RWKV7_CONFIG.recurrent_enabled(),
                hasattr(torch.ops._C_ascend, "npu_rwkv7_alt_recurrent"),
            ),
            flush=True,
        )
    if (
        _RWKV7_CONFIG.recurrent_backend.uses_ascendc
        and _RWKV7_CONFIG.recurrent_enabled()
        and hasattr(torch.ops._C_ascend, "npu_rwkv7_alt_recurrent")
    ):
        ascn_bounds = _varlen_seq_bounds(query_start_loc, seq_bounds_cpu, int(r.shape[0]))
        if ascn_bounds is not None:
            ascn_out: list[torch.Tensor] = []
            ascn_state: list[torch.Tensor] = []
            for seq_idx in range(num_sequences):
                start = ascn_bounds[seq_idx]
                end = ascn_bounds[seq_idx + 1]
                if end <= start:
                    continue
                seq_init = None if initial_state is None else initial_state[seq_idx : seq_idx + 1]
                _asc_debug = os.environ.get("VLLM_ASCEND_RWKV7_ASCENDC_DEBUG") == "1"
                if _asc_debug:
                    print(
                        "[ASCENDC] T=%d H=%d dtype=%s contig=%s"
                        % (end - start, r.shape[1], r.dtype, r[start:end].is_contiguous()),
                        flush=True,
                    )
                    _asc_t0 = time.perf_counter()
                seq_out, seq_final = torch.ops._C_ascend.npu_rwkv7_alt_recurrent(
                    r[start:end].unsqueeze(0).contiguous(),
                    w[start:end].unsqueeze(0).contiguous(),
                    k[start:end].unsqueeze(0).contiguous(),
                    v[start:end].unsqueeze(0).contiguous(),
                    kk[start:end].unsqueeze(0).contiguous(),
                    a[start:end].unsqueeze(0).contiguous(),
                    seq_init,
                )
                if _asc_debug:
                    # Report the elapsed host-side time without a device
                    # synchronise: syncing here serialises every layer of the
                    # prefill and measured ~8x slower end to end, so it is a
                    # diagnostic trap rather than a neutral probe.
                    print("[ASCENDC-T-host] %.2f ms" % ((time.perf_counter() - _asc_t0) * 1e3), flush=True)
                ascn_out.append(seq_out[0])
                ascn_state.append(seq_final[0])
            if ascn_out:
                return torch.cat(ascn_out, dim=0), torch.stack(ascn_state, dim=0)

    if num_sequences == 1:
        # Single-sequence fast path: a lone request spans the whole batch, so
        # ``query_start_loc`` is ``[0, T]`` and the per-sequence loop below
        # would only re-read those two values through ``.item()`` -- a host
        # synchronisation that is illegal inside cudagraph capture (and pure
        # overhead outside it). Run the scan directly instead.
        seq_output, seq_final_state = _rwkv7_recurrent_scan(
            r,
            w,
            k,
            v,
            kk,
            a,
            None if initial_state is None else initial_state[0],
        )
        return seq_output, seq_final_state.unsqueeze(0)

    bounds = _varlen_seq_bounds(query_start_loc, seq_bounds_cpu, int(r.shape[0]))

    def _run_per_sequence_loop() -> tuple[torch.Tensor, torch.Tensor]:
        loop_outputs: list[torch.Tensor] = []
        loop_states: list[torch.Tensor] = []
        for seq_idx in range(num_sequences):
            if bounds is None:
                start = int(query_start_loc[seq_idx].item())
                end = int(query_start_loc[seq_idx + 1].item())
            else:
                start = bounds[seq_idx]
                end = bounds[seq_idx + 1]
            seq_initial_state = None if initial_state is None else initial_state[seq_idx]
            seq_output, seq_final_state = _rwkv7_recurrent_scan(
                r[start:end], w[start:end], k[start:end],
                v[start:end], kk[start:end], a[start:end], seq_initial_state,
            )
            loop_outputs.append(seq_output)
            loop_states.append(seq_final_state)
        return torch.cat(loop_outputs, dim=0), torch.stack(loop_states, dim=0)

    # Equal-length batches (the common concurrent-prefill shape) run one batched
    # scan: T_max steps instead of sum(T_i), with identical arithmetic per
    # sequence. Falls back to the per-sequence loop for ragged batches.
    if bounds is not None and num_sequences > 1:
        lens = [bounds[i + 1] - bounds[i] for i in range(num_sequences)]
        if lens and min(lens) > 0 and max(lens) <= min(lens) * _BATCHED_PREFILL_MAX_SPREAD:
            if os.environ.get("RWKV7_BATCHED_PREFILL_LOG") == "1":
                print("[BATCHED] n=%d t=%d" % (len(lens), lens[0]), flush=True)
            if os.environ.get("VLLM_ASCEND_RWKV7_BATCHED_PREFILL_CHECK") == "1":
                chk_out, chk_state = _batched_varlen_scan(
                    r, w, k, v, kk, a, bounds, initial_state=initial_state
                )
                ref_out, ref_state = _run_per_sequence_loop()
                print(
                    "[BATCH-CHECK] n=%d t=%d out_diff=%.3e state_diff=%.3e"
                    % (
                        len(lens),
                        lens[0],
                        (chk_out.float() - ref_out.float()).abs().max().item(),
                        (chk_state - ref_state).abs().max().item(),
                    ),
                    flush=True,
                )
            return _batched_varlen_scan(
                r, w, k, v, kk, a, bounds, initial_state=initial_state
            )
    return _run_per_sequence_loop()


def _rwkv7_prefill_recurrent(
    r: torch.Tensor,
    w: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kk: torch.Tensor,
    a: torch.Tensor,
    query_start_loc: torch.Tensor,
    initial_state: torch.Tensor | None,
    checkpoint_positions: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run a prefill recurrence through the single shared implementation.

    A prefix-cache hit recomputes only the tail chunk of a prompt, so the
    numbers a chunk produces for a token position must not depend on which
    prefill entrypoint ran it. Every prefill therefore goes through the same
    Triton scan; the pure-torch scan stays as the non-NPU fallback so CPU
    paths keep their reference implementation.
    """
    if r.device.type != "npu" or r.numel() == 0 or envs.VLLM_ASCEND_RWKV7_DISABLE_TRITON:
        output, final_state = _rwkv7_recurrent_scan_varlen(
            r, w, k, v, kk, a, query_start_loc, initial_state
        )
        return output, final_state, None
    output, final_state, checkpoints = fused_recurrent_rwkv7(
        r.unsqueeze(0),
        w.unsqueeze(0),
        k.unsqueeze(0),
        v.unsqueeze(0),
        kk.unsqueeze(0),
        a.unsqueeze(0),
        initial_state=(
            None if initial_state is None else initial_state.to(torch.float32)
        ),
        output_final_state=True,
        cu_seqlens=query_start_loc,
        checkpoint_positions=checkpoint_positions,
        checkpoint_offsets=checkpoint_offsets,
        output_checkpoint_states=checkpoint_positions is not None,
    )
    assert final_state is not None
    return output.squeeze(0), final_state, checkpoints


def _rwkv7_cache_all_boundary_positions(
    *,
    num_computed_tokens: int,
    block_idx_first_scheduled_token: int,
    block_idx_last_scheduled_token: int,
    block_size: int,
    query_len: int,
    device: torch.device,
) -> torch.Tensor:
    if block_idx_last_scheduled_token <= block_idx_first_scheduled_token:
        return torch.empty((0,), device=device, dtype=torch.long)
    block_indices = torch.arange(
        block_idx_first_scheduled_token,
        block_idx_last_scheduled_token,
        device=device,
        dtype=torch.long,
    )
    positions = (block_indices + 1) * block_size - num_computed_tokens - 1
    return positions[(positions >= 0) & (positions < query_len)]


def _rwkv7_checkpoint_offsets_from_counts(
    checkpoint_counts: torch.Tensor,
) -> torch.Tensor:
    offsets = torch.zeros(
        checkpoint_counts.numel() + 1,
        device=checkpoint_counts.device,
        dtype=torch.long,
    )
    offsets[1:] = torch.cumsum(checkpoint_counts, dim=0)
    return offsets


def _rwkv7_cache_all_packed_checkpoint_metadata(
    *,
    prefill_query_start_loc: torch.Tensor,
    cache_all_state_indices: torch.Tensor,
    block_idx_first_scheduled: torch.Tensor,
    block_idx_last_scheduled: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = prefill_query_start_loc.device
    num_prefills = block_idx_first_scheduled.numel()
    checkpoint_counts = torch.zeros(num_prefills, device=device, dtype=torch.long)
    empty = torch.empty(0, device=device, dtype=torch.long)
    if num_prefills == 0:
        return empty, empty, checkpoint_counts, empty

    seq_starts = prefill_query_start_loc[:-1].to(torch.long)
    query_lens = prefill_query_start_loc[1:].to(torch.long) - seq_starts
    first = block_idx_first_scheduled.to(torch.long)
    last = block_idx_last_scheduled.to(torch.long)
    computed = num_computed_tokens.to(torch.long)
    block_counts = (last - first).clamp_min(0)
    max_blocks = int(block_counts.max().item())
    if max_blocks == 0:
        return empty, empty, checkpoint_counts, empty

    relative = torch.arange(max_blocks, device=device, dtype=torch.long)
    scheduled = relative.unsqueeze(0) < block_counts.unsqueeze(1)
    block_indices = first.unsqueeze(1) + relative.unsqueeze(0)
    positions = (block_indices + 1) * block_size - computed.unsqueeze(1) - 1
    valid = scheduled & (positions >= 0) & (positions < query_lens.unsqueeze(1))
    checkpoint_counts = valid.sum(dim=1)
    if int(checkpoint_counts.sum().item()) == 0:
        return empty, empty, checkpoint_counts, empty

    rows = torch.arange(num_prefills, device=device, dtype=torch.long).unsqueeze(1)
    rows = rows.expand_as(block_indices)
    checkpoint_positions = positions[valid]
    absolute_positions = (positions + seq_starts.unsqueeze(1))[valid]
    block_slot_ids = cache_all_state_indices[rows[valid], block_indices[valid]]
    return (
        checkpoint_positions,
        absolute_positions,
        checkpoint_counts,
        block_slot_ids.to(torch.long),
    )


@eager_break_during_capture
def rwkv7_attention(
    hidden_states: torch.Tensor,
    cached_shift_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    v_first: torch.Tensor,
    output: torch.Tensor,
    final_shift_state: torch.Tensor,
    final_recurrent_state: torch.Tensor,
    v_first_out: torch.Tensor,
    layer_name: str,
) -> None:
    forward_context = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]
    out, shift_state, recurrent, first_value = self._forward(
        hidden_states,
        _custom_op_tensor_or_none(cached_shift_state),
        _custom_op_tensor_or_none(recurrent_state),
        _custom_op_tensor_or_none(v_first),
    )
    output.copy_(out)
    final_shift_state.copy_(shift_state.to(final_shift_state.dtype))
    final_recurrent_state.copy_(recurrent.to(final_recurrent_state.dtype))
    v_first_out.copy_(first_value.to(v_first_out.dtype))


def rwkv7_attention_fake(
    hidden_states: torch.Tensor,
    cached_shift_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    v_first: torch.Tensor,
    output: torch.Tensor,
    final_shift_state: torch.Tensor,
    final_recurrent_state: torch.Tensor,
    v_first_out: torch.Tensor,
    layer_name: str,
) -> None:
    return


direct_register_custom_op(
    op_name="rwkv7_attention",
    op_func=rwkv7_attention,
    mutates_args=[
        "output",
        "final_shift_state",
        "final_recurrent_state",
        "v_first_out",
    ],
    fake_impl=rwkv7_attention_fake,
)


@eager_break_during_capture
def rwkv7_block_forward(
    hidden_states: torch.Tensor,
    v_first: torch.Tensor,
    output: torch.Tensor,
    v_first_out: torch.Tensor,
    layer_name: str,
) -> None:
    forward_context = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]
    self._forward_runtime(
        hidden_states,
        _custom_op_tensor_or_none(v_first),
        output,
        v_first_out,
    )


def rwkv7_block_forward_fake(
    hidden_states: torch.Tensor,
    v_first: torch.Tensor,
    output: torch.Tensor,
    v_first_out: torch.Tensor,
    layer_name: str,
) -> None:
    return


direct_register_custom_op(
    op_name="rwkv7_block_forward",
    op_func=rwkv7_block_forward,
    mutates_args=["output", "v_first_out"],
    fake_impl=rwkv7_block_forward_fake,
)


class RWKV7LoRA(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        low_rank_dim: int,
        bias: bool,
        activation: str | None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if activation is None:
            act = nn.Identity()
        elif activation == "sigmoid":
            act = nn.Sigmoid()
        elif activation == "tanh":
            act = nn.Tanh()
        elif activation == "relu":
            act = nn.ReLU()
        else:
            raise ValueError(f"Unsupported RWKV7 LoRA activation: {activation}")

        self.lora = nn.Sequential(
            ReplicatedLinear(
                input_dim,
                low_rank_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.lora.0",
            ),
            act,
            ColumnParallelLinear(
                low_rank_dim,
                output_dim,
                bias=bias,
                quant_config=quant_config,
                prefix=f"{prefix}.lora.2",
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.lora[0](x)
        x = self.lora[1](x)
        x, bias = self.lora[2](x)
        if bias is not None:
            x = x + bias
        return x


class RWKV7GroupNorm(nn.Module):
    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        value_dim: int,
        eps: float,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.value_dim = value_dim
        self.tp_rank = get_tp_rank()
        self.tp_size = get_tp_world_size()
        self.local_num_heads = self.num_heads // self.tp_size
        self.local_value_dim = self.value_dim // self.tp_size
        self.value_start = self.tp_rank * self.local_value_dim
        self.value_end = self.value_start + self.local_value_dim
        self.eps = self.head_dim * eps
        self._use_reference_gnorm = self._resolve_reference_gnorm()

        self.weight = nn.Parameter(torch.ones(self.value_dim))
        self.bias = nn.Parameter(torch.zeros(self.value_dim))

    @staticmethod
    def _resolve_reference_gnorm() -> bool:
        mode = envs.VLLM_ASCEND_RWKV7_GNORM_MANUAL
        if mode == 1:
            return True
        if mode == 2:
            return False
        # On 310P the fused group_norm kernel leaves most of the output
        # buffer unwritten (stale memory), so the reference decomposition
        # is the correct default there; other hardware keeps the fused op.
        return is_310p()

    def _const32(self):
        cached = getattr(self, "_gn_const32", None)
        if cached is None:
            cached = (
                self.weight[self.value_start : self.value_end].to(torch.float32).view(
                    1, self.local_num_heads, self.head_dim),
                self.bias[self.value_start : self.value_end].to(torch.float32).view(
                    1, self.local_num_heads, self.head_dim),
            )
            self._gn_const32 = cached
        return cached

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _GNORM_FUSED and self._use_reference_gnorm:
            # [T, heads*dim] -> per-head layer_norm; the manual chain below is the
            # same mean/var/rsqrt/scale/shift decomposition in eight launches.
            w32, b32 = self._const32() if _CONST_CACHE else (
                self.weight[self.value_start : self.value_end].to(torch.float32).view(
                    1, self.local_num_heads, self.head_dim),
                self.bias[self.value_start : self.value_end].to(torch.float32).view(
                    1, self.local_num_heads, self.head_dim))
            xg = x.to(torch.float32).view(x.shape[0], self.local_num_heads, self.head_dim)
            # normalise per head (no affine: the model's affine is per (head, dim),
            # which layer_norm cannot express), then apply the per-head scale/shift.
            out = torch.nn.functional.layer_norm(xg, (self.head_dim,), None, None, self.eps)
            out = out * w32
            out = out + b32
            return out.view(x.shape[0], -1)
        weight = self.weight[self.value_start : self.value_end]
        bias = self.bias[self.value_start : self.value_end]
        x = x.to(torch.float32)
        if self._use_reference_gnorm:
            xg = x.view(x.shape[0], self.local_num_heads, self.head_dim)
            mean = xg.mean(dim=2, keepdim=True)
            var = xg.var(dim=2, keepdim=True, unbiased=False)
            # aclnnDiv is rejected inside ACL graph capture on 310P, so scale by the
            # reciprocal square root instead of dividing.
            xg = (xg - mean) * torch.rsqrt(var + self.eps)
            if _CONST_CACHE:
                w32, b32 = self._const32()
                xg = xg * w32
                xg = xg + b32
            else:
                xg = xg * weight.to(torch.float32).view(1, self.local_num_heads, self.head_dim)
                xg = xg + bias.to(torch.float32).view(1, self.local_num_heads, self.head_dim)
            return xg.view(x.shape[0], -1)
        x = F.group_norm(
            x.unsqueeze(-1),
            num_groups=self.local_num_heads,
            weight=weight.to(torch.float32),
            bias=bias.to(torch.float32),
            eps=self.eps,
        )
        return x.squeeze(-1)


class RWKV7FeedForward(nn.Module):
    def __init__(
        self,
        config,
        layer_idx: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if config.intermediate_size is None:
            hidden_ratio = 4 if config.hidden_ratio is None else config.hidden_ratio
            intermediate_size = int(config.hidden_size * hidden_ratio)
            intermediate_size = 32 * ((intermediate_size + 31) // 32)
        else:
            intermediate_size = config.intermediate_size

        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.act_fn = get_activation_fn(config.hidden_act)
        self.x_k = nn.Parameter(torch.zeros(self.hidden_size))
        self.key = ColumnParallelLinear(
            self.hidden_size,
            intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.key",
        )
        self.value = RowParallelLinear(
            intermediate_size,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.value",
        )

    def _mix_inputs(
        self, hidden_states: torch.Tensor, delta: torch.Tensor
    ) -> torch.Tensor:
        if envs.RWKV7_USE_FUSED_CMIX and hidden_states.device.type == "npu":
            return torch.addcmul(hidden_states, delta, self.x_k)
        return hidden_states.addcmul(delta, self.x_k)

    def forward(
        self, hidden_states: torch.Tensor, cached_state: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        delta, final_state = token_shift_with_cache(hidden_states, cached_state)
        mixed = self._mix_inputs(hidden_states, delta)
        hidden, _ = self.key(mixed)
        hidden = self.act_fn(hidden)
        hidden, _ = self.value(hidden)
        return hidden, final_state

    def forward_decode_batch(
        self,
        hidden_states: torch.Tensor,
        cached_state: torch.Tensor | None,
        mixed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if mixed is None:
            if _rwkv7_shift_addcmul is None:
                delta = cached_state.to(hidden_states.dtype) - hidden_states
                mixed = self._mix_inputs(hidden_states, delta)
            else:
                mixed = _rwkv7_shift_addcmul(cached_state, hidden_states, self.x_k)
        hidden, _ = self.key(mixed)
        hidden = self.act_fn(hidden)
        hidden, _ = self.value(hidden)
        return hidden, hidden_states

    def forward_prefill_batch(
        self,
        hidden_states: torch.Tensor,
        query_start_loc: torch.Tensor,
        cached_state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        delta, final_state = token_shift_with_cache_varlen(
            hidden_states,
            query_start_loc,
            cached_state,
        )
        mixed = self._mix_inputs(hidden_states, delta)
        hidden, _ = self.key(mixed)
        hidden = self.act_fn(hidden)
        hidden, _ = self.value(hidden)
        return hidden, final_state


class RWKV7Attention(nn.Module):
    def __init__(
        self,
        config,
        layer_idx: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.prefix = prefix
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.value_dim = config.value_dim[layer_idx]
        self.head_v_dim = self.value_dim // self.num_heads
        self.tp_rank = get_tp_rank()
        self.tp_size = get_tp_world_size()
        self.local_num_heads = self.num_heads // self.tp_size
        self.local_key_dim = self.hidden_size // self.tp_size
        self.local_value_dim = self.value_dim // self.tp_size
        self.key_start = self.tp_rank * self.local_key_dim
        self.key_end = self.key_start + self.local_key_dim
        self.value_start = self.tp_rank * self.local_value_dim
        self.value_end = self.value_start + self.local_value_dim
        _log_decode_policy_once(self)

        self.x_r = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.x_w = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.x_k = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.x_v = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.x_a = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.x_g = nn.Parameter(torch.zeros(1, 1, self.hidden_size))

        self.k_k = nn.Parameter(torch.zeros(self.hidden_size))
        self.k_a = nn.Parameter(torch.zeros(self.hidden_size))
        self.r_k = nn.Parameter(torch.zeros(self.num_heads, self.head_dim))

        self.r_proj = ColumnParallelLinear(
            self.hidden_size,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.r_proj",
        )
        self.k_proj = ColumnParallelLinear(
            self.hidden_size,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.k_proj",
        )
        self.v_proj = ColumnParallelLinear(
            self.hidden_size,
            self.value_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.v_proj",
        )
        self.o_proj = RowParallelLinear(
            self.value_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.w_lora = RWKV7LoRA(
            self.hidden_size,
            self.hidden_size,
            config.decay_low_rank_dim,
            bias=True,
            activation="tanh",
            quant_config=quant_config,
            prefix=f"{prefix}.w_lora",
        )
        self.a_lora = RWKV7LoRA(
            self.hidden_size,
            self.hidden_size,
            config.a_low_rank_dim,
            bias=True,
            activation=None,
            quant_config=quant_config,
            prefix=f"{prefix}.a_lora",
        )
        if self.layer_idx != 0:
            self.v_lora = RWKV7LoRA(
                self.hidden_size,
                self.value_dim,
                config.v_low_rank_dim,
                bias=True,
                activation=None,
                quant_config=quant_config,
                prefix=f"{prefix}.v_lora",
            )
        self.g_lora = RWKV7LoRA(
            self.hidden_size,
            self.value_dim,
            config.gate_low_rank_dim,
            bias=False,
            activation="sigmoid",
            quant_config=quant_config,
            prefix=f"{prefix}.g_lora",
        )
        self.g_norm = RWKV7GroupNorm(
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            value_dim=self.value_dim,
            eps=config.norm_eps,
        )

        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    def _project_recurrent_inputs(
        self,
        hidden_states: torch.Tensor,
        delta: torch.Tensor,
        v_first: torch.Tensor | None,
        light_casts: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        # One addcmul for all six mix gates instead of six: the six passes each
        # re-read hidden_states and delta (~17 MB each at T=3400), while the
        # stacked form reads both once and writes the same 6x payload.  mixed[i]
        # is a contiguous [T, H] view, so the projections below are unchanged.
        x_all = getattr(self, "_mix_x_stacked", None)
        if x_all is None or x_all.dtype != hidden_states.dtype or x_all.device != hidden_states.device:
            x_all = torch.cat(
                [self.x_r, self.x_w, self.x_k, self.x_v, self.x_a, self.x_g], dim=0
            ).reshape(6, 1, -1).to(dtype=hidden_states.dtype, device=hidden_states.device)
            self._mix_x_stacked = x_all
        mixed = torch.addcmul(hidden_states.unsqueeze(0), delta.unsqueeze(0), x_all)
        xr, xw, xk, xv, xa, xg = mixed[0], mixed[1], mixed[2], mixed[3], mixed[4], mixed[5]

        r, _ = self.r_proj(xr)
        w = LOG_DECAY_SCALE * self.w_lora(xw).sigmoid()
        k, _ = self.k_proj(xk)
        v, _ = self.v_proj(xv)

        if self.layer_idx == 0:
            v_first_out = v
        else:
            if v_first is None:
                raise ValueError("RWKV7 layers after layer 0 require `v_first`.")
            v = torch.lerp(v, v_first, self.v_lora(xv).sigmoid())
            v_first_out = v_first

        a = self.a_lora(xa).sigmoid()
        g = self.g_lora(xg)

        if light_casts:
            # keep r/w/a/v in fp16 (the fp32 state upcasts them in the recurrence
            # and the chunked scan casts on its padded copy); only kk stays fp32
            # because torch.einsum does not promote mixed dtypes.
            r = r.view(-1, self.local_num_heads, self.head_dim)
            # w stays fp32: exp() of an fp16 decay would round the per-step decay
            # itself (measured 3.1e-04 drift per step), which compounds.
            w = w.view(-1, self.local_num_heads, self.head_dim).to(torch.float32)
            k = k.view(-1, self.local_num_heads, self.head_dim)
            a = a.view(-1, self.local_num_heads, self.head_dim)
            v = v.view(-1, self.local_num_heads, self.head_v_dim)
            # kk is produced further down and is already fp32 there (fp16 k times
            # the fp32 k_k constant), so it needs no cast here.
        else:
            r = r.view(-1, self.local_num_heads, self.head_dim).to(torch.float32)
            w = w.view(-1, self.local_num_heads, self.head_dim).to(torch.float32)
            k = k.view(-1, self.local_num_heads, self.head_dim).to(torch.float32)
            a = a.view(-1, self.local_num_heads, self.head_dim).to(torch.float32)
            v = v.view(-1, self.local_num_heads, self.head_v_dim).to(torch.float32)

        if _CONST_CACHE:
            cached = getattr(self, "_kk_const32", None)
            if cached is None:
                cached = (
                    self.k_k[self.key_start : self.key_end].view(
                        1, self.local_num_heads, self.head_dim).to(torch.float32),
                    self.k_a[self.key_start : self.key_end].view(
                        1, self.local_num_heads, self.head_dim).to(torch.float32),
                )
                cached = cached + (1.0 - cached[1],)
                self._kk_const32 = cached
            lkk, lka, lka_c = cached
            kk = F.normalize(k * lkk, dim=-1, p=2.0)
            k = k * torch.addcmul(lka_c, a, lka)
        else:
            local_k_k = self.k_k[self.key_start : self.key_end].view(
                1, self.local_num_heads, self.head_dim
            )
            local_k_a = self.k_a[self.key_start : self.key_end].view(
                1, self.local_num_heads, self.head_dim
            )
            kk = F.normalize(k * local_k_k.to(torch.float32), dim=-1, p=2.0)
            k = k * (1 + (a - 1) * local_k_a.to(torch.float32))
        return r, w, k, v, kk, a, g, v_first_out

    def _finalize_attention_output(
        self,
        recurrent_output: torch.Tensor,
        r: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        hidden_dtype: torch.dtype,
    ) -> torch.Tensor:
        output = recurrent_output.reshape(-1, self.local_value_dim)
        output = self.g_norm(output)

        # Cache local_r_k as fp32 to avoid per-call slice+cast on constant
        # model param. Lazy init on first call (same pattern as epilogue
        # patch's _ascend_r_k_fp32, but suffixed with _local to avoid
        # collision).
        local_r_k = getattr(self, "_ascend_r_k_fp32_local", None)
        if local_r_k is None:
            local_r_k = self.r_k[
                self.tp_rank * self.local_num_heads : (self.tp_rank + 1)
                * self.local_num_heads
            ].to(torch.float32)
            self._ascend_r_k_fp32_local = local_r_k
        correction = (
            (r * k * local_r_k.unsqueeze(0)).sum(dim=-1, keepdim=True) * v
        ).reshape(-1, self.local_value_dim)
        output = (output + correction) * g.to(torch.float32)
        output = output.to(hidden_dtype)
        output, _ = self.o_proj(output)
        return output

    def _forward(
        self,
        hidden_states: torch.Tensor,
        cached_shift_state: torch.Tensor | None,
        recurrent_state: torch.Tensor | None,
        v_first: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        delta, final_shift_state = token_shift_with_cache(
            hidden_states, cached_shift_state
        )
        r, w, k, v, kk, a, g, v_first_out = self._project_recurrent_inputs(
            hidden_states,
            delta,
            v_first,
        )

        recurrent_output, final_recurrent_state = _rwkv7_recurrent_scan(
            r,
            w,
            k,
            v,
            kk,
            a,
            recurrent_state,
        )

        output = self._finalize_attention_output(
            recurrent_output,
            r,
            k,
            v,
            g,
            hidden_states.dtype,
        )
        return output, final_shift_state, final_recurrent_state, v_first_out

    def forward_decode_batch_with_cache(
        self,
        hidden_states: torch.Tensor,
        recurrent_cache: torch.Tensor,
        slot_ids: torch.Tensor,
        cached_shift_state: torch.Tensor | None,
        v_first: torch.Tensor | None,
        has_initial_state: torch.Tensor | None = None,
        delta: torch.Tensor | None = None,
        shift_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if delta is None:
            if shift_cache is not None:
                from vllm_ascend.ops.triton.fla.rwkv7_shift_direct import (
                    rwkv7_delta_from_cache,
                )

                delta = rwkv7_delta_from_cache(
                    shift_cache[0], shift_cache[1], shift_cache[2], hidden_states
                )
            else:
                delta = _shift_delta(cached_shift_state, hidden_states)
        r, w, k, v, kk, a, g, v_first_out = self._project_recurrent_inputs(
            hidden_states,
            delta,
            v_first,
            light_casts=_LIGHT_CASTS,
        )
        from vllm_ascend.ops.triton.fla.rwkv7_recurrent_t1 import (
            rwkv7_recurrent_t1_cache,
        )

        recurrent_output = rwkv7_recurrent_t1_cache(
            recurrent_cache,
            slot_ids,
            w,
            kk,
            a,
            k,
            v,
            r,
        )
        output = self._finalize_attention_output(
            recurrent_output,
            r,
            k,
            v,
            g,
            hidden_states.dtype,
        )
        return output, hidden_states, v_first_out

    def forward_prefill_cache_all(
        self,
        hidden_states: torch.Tensor,
        block_boundary_positions: torch.Tensor,
        cached_shift_state: torch.Tensor | None,
        recurrent_state: torch.Tensor | None,
        v_first: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _pv = _PREFILL_PROFILE.begin()
        delta, final_shift_state = token_shift_with_cache(
            hidden_states, cached_shift_state
        )
        r, w, k, v, kk, a, g, v_first_out = self._project_recurrent_inputs(
            hidden_states, delta, v_first
        )
        _PREFILL_PROFILE.split(_pv, 1)
        recurrent_output, final_recurrent_state, checkpoint_states = (
            fused_recurrent_rwkv7(
                r.unsqueeze(0),
                w.unsqueeze(0),
                k.unsqueeze(0),
                v.unsqueeze(0),
                kk.unsqueeze(0),
                a.unsqueeze(0),
                initial_state=(
                    None
                    if recurrent_state is None
                    else recurrent_state.unsqueeze(0).to(torch.float32)
                ),
                output_final_state=True,
                checkpoint_positions=block_boundary_positions,
                checkpoint_offsets=block_boundary_positions.new_tensor(
                    [0, block_boundary_positions.numel()]
                ),
                output_checkpoint_states=True,
            )
        )
        _PREFILL_PROFILE.split(_pv, 2)
        assert final_recurrent_state is not None
        assert checkpoint_states is not None
        output = self._finalize_attention_output(
            recurrent_output.squeeze(0), r, k, v, g, hidden_states.dtype
        )
        _PREFILL_PROFILE.end("cache_all", _pv)
        return (
            output,
            final_shift_state,
            final_recurrent_state.squeeze(0),
            v_first_out,
            checkpoint_states,
        )

    def forward_prefill_batch_cache_all(
        self,
        hidden_states: torch.Tensor,
        query_start_loc: torch.Tensor,
        checkpoint_positions: torch.Tensor,
        checkpoint_offsets: torch.Tensor,
        cached_shift_state: torch.Tensor | None,
        recurrent_state: torch.Tensor | None,
        v_first: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _pv = _PREFILL_PROFILE.begin()
        delta, final_shift_state = token_shift_with_cache_varlen(
            hidden_states, query_start_loc, cached_shift_state
        )
        r, w, k, v, kk, a, g, v_first_out = self._project_recurrent_inputs(
            hidden_states, delta, v_first
        )
        _PREFILL_PROFILE.split(_pv, 1)
        recurrent_output, final_recurrent_state, checkpoint_states = (
            _rwkv7_prefill_recurrent(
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
        _PREFILL_PROFILE.split(_pv, 2)
        assert final_recurrent_state is not None
        assert checkpoint_states is not None
        output = self._finalize_attention_output(
            recurrent_output.squeeze(0), r, k, v, g, hidden_states.dtype
        )
        _PREFILL_PROFILE.end("batch_cache_all", _pv)
        return (
            output,
            final_shift_state,
            final_recurrent_state,
            v_first_out,
            checkpoint_states,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cached_shift_state: torch.Tensor | None,
        recurrent_state: torch.Tensor | None,
        v_first: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Route through the registered custom op on NPU so the FULL
        # cudagraph capture can build a single static subgraph per RWKV7
        # attention block. CPU/eager paths keep the existing call.
        if not is_forward_context_available() or hidden_states.device.type != "npu":
            return self._forward(
                hidden_states,
                cached_shift_state,
                recurrent_state,
                v_first,
            )

        output = hidden_states.new_empty(hidden_states.shape[0], self.hidden_size)
        final_shift_state = hidden_states.new_empty(
            self.hidden_size,
            dtype=(
                cached_shift_state.dtype
                if cached_shift_state is not None
                else hidden_states.dtype
            ),
        )
        final_recurrent_state = hidden_states.new_empty(
            self.local_num_heads,
            self.head_dim,
            self.head_v_dim,
            dtype=RWKV7_RUNTIME_DTYPE,
        )
        v_first_out = hidden_states.new_empty(
            hidden_states.shape[0], self.local_value_dim
        )
        torch.ops.vllm.rwkv7_attention(
            hidden_states,
            _custom_op_optional_tensor(cached_shift_state, like=hidden_states),
            _custom_op_optional_tensor(
                recurrent_state,
                like=hidden_states,
                dtype=RWKV7_RUNTIME_DTYPE,
            ),
            _custom_op_optional_tensor(v_first, like=hidden_states),
            output,
            final_shift_state,
            final_recurrent_state,
            v_first_out,
            self.prefix,
        )
        return output, final_shift_state, final_recurrent_state, v_first_out

    def forward_decode_batch(
        self,
        hidden_states: torch.Tensor,
        cached_shift_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        v_first: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        delta = _shift_delta(cached_shift_state, hidden_states)
        final_shift_state = hidden_states
        r, w, k, v, kk, a, g, v_first_out = self._project_recurrent_inputs(
            hidden_states,
            delta,
            v_first,
        )
        # recurrent_state is allocated as float32 by get_state_dtype;
        # skip the redundant .to() call to avoid dispatch overhead.

        def _can_use_alt_recurrent_decode(
            recurrent_state: torch.Tensor,
            w: torch.Tensor,
            kk: torch.Tensor,
            a: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
        ) -> bool:
            if not torch.npu.is_available():
                return False
            if recurrent_state.device.type != "npu":
                return False
            if w.shape[-1] != 64 or k.shape[-1] != 64 or v.shape[-1] != 64:
                return False
            if recurrent_state.shape[-2] != 64 or recurrent_state.shape[-1] != 64:
                return False
            tensors = (recurrent_state, w, kk, a, k, v)
            if not all(t.dtype == torch.float32 and t.is_contiguous() for t in tensors):
                return False
            return hasattr(torch.ops._C_ascend, "npu_rwkv7_alt_recurrent")

        if _RWKV7_CONFIG.recurrent_backend.uses_triton_t1 and _RWKV7_CONFIG.recurrent_enabled():
            from vllm_ascend.ops.triton.fla.rwkv7_recurrent_t1 import (
                rwkv7_recurrent_t1,
            )

            final_recurrent_state, recurrent_output = rwkv7_recurrent_t1(
                recurrent_state,
                w,
                kk,
                a,
                k,
                v,
                r,
            )
        elif (
            _RWKV7_CONFIG.recurrent_backend.uses_ascendc
            and _RWKV7_CONFIG.recurrent_enabled()
            and os.getenv("VLLM_ASCEND_RWKV7_ASCENDC_PREFILL_ONLY", "1") != "1"
            and _can_use_alt_recurrent_decode(
                recurrent_state, w, kk, a, k, v,
            )
        ):
                out_4d, state_4d = torch.ops._C_ascend.npu_rwkv7_alt_recurrent(
                    r.unsqueeze(1),
                    w.unsqueeze(1),
                    k.unsqueeze(1),
                    v.unsqueeze(1),
                    kk.unsqueeze(1),
                    a.unsqueeze(1),
                    recurrent_state,
                )
                recurrent_output = out_4d.squeeze(1)  # [B, H, 64]
                final_recurrent_state = state_4d  # [B, H, 64, 64]
        elif _decode_step_op_ready():
            _r4 = lambda t: t.unsqueeze(0).contiguous()      # [T,H,D] -> [1,T,H,D]
            _out4, final_recurrent_state = torch.ops._C_ascend.npu_rwkv7_decode_step_310p(
                _r4(r), _r4(w), _r4(k), _r4(v), _r4(kk), _r4(a), recurrent_state)
            recurrent_output = _out4[0]
        else:
            final_recurrent_state = _rwkv7_recurrent_step(
                recurrent_state,
                w,
                kk,
                a,
                k,
                v,
            )
            recurrent_output = (final_recurrent_state * r.unsqueeze(-1)).sum(dim=-2)

        output = self._finalize_attention_output(
            recurrent_output,
            r,
            k,
            v,
            g,
            hidden_states.dtype,
        )
        return output, final_shift_state, final_recurrent_state, v_first_out

    def forward_prefill_batch(
        self,
        hidden_states: torch.Tensor,
        query_start_loc: torch.Tensor,
        cached_shift_state: torch.Tensor | None,
        recurrent_state: torch.Tensor | None,
        v_first: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _pv = _PREFILL_PROFILE.begin()
        delta, final_shift_state = token_shift_with_cache_varlen(
            hidden_states,
            query_start_loc,
            cached_shift_state,
        )
        r, w, k, v, kk, a, g, v_first_out = self._project_recurrent_inputs(
            hidden_states,
            delta,
            v_first,
        )
        _PREFILL_PROFILE.split(_pv, 1)

        recurrent_output, final_recurrent_state, _ = _rwkv7_prefill_recurrent(
            r,
            w,
            k,
            v,
            kk,
            a,
            query_start_loc,
            recurrent_state,
        )
        _PREFILL_PROFILE.split(_pv, 2)
        output = self._finalize_attention_output(
            recurrent_output,
            r,
            k,
            v,
            g,
            hidden_states.dtype,
        )
        _PREFILL_PROFILE.end("batch", _pv)
        return output, final_shift_state, final_recurrent_state, v_first_out


class RWKV7Block(nn.Module, MambaBase):
    def __init__(
        self,
        config,
        layer_idx: int,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.model_config = model_config
        self.cache_config = cache_config
        self.prefix = prefix
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.value_dim = config.value_dim[layer_idx]
        self.local_value_dim = self.value_dim // get_tp_world_size()

        self.pre_norm = None
        if config.norm_first and layer_idx == 0:
            self.pre_norm = nn.LayerNorm(
                config.hidden_size,
                eps=config.norm_eps,
                elementwise_affine=True,
                bias=config.norm_bias,
            )
        self.attn_norm = nn.LayerNorm(
            config.hidden_size,
            eps=config.norm_eps,
            elementwise_affine=True,
            bias=config.norm_bias,
        )
        self.attn = RWKV7Attention(
            config=config,
            layer_idx=layer_idx,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )
        self.ffn_norm = nn.LayerNorm(
            config.hidden_size,
            eps=config.norm_eps,
            elementwise_affine=True,
            bias=config.norm_bias,
        )
        self.ffn = RWKV7FeedForward(
            config=config,
            layer_idx=layer_idx,
            quant_config=quant_config,
            prefix=f"{prefix}.ffn",
        )

        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

        self.kv_cache = (
            torch.tensor([]),
            torch.tensor([]),
            torch.tensor([]),
        )

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.LINEAR

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return (
            RWKV7_RUNTIME_DTYPE,
            RWKV7_RUNTIME_DTYPE,
            RWKV7_RUNTIME_DTYPE,
        )

    def get_state_shape(self) -> tuple[tuple[int, ...], ...]:
        return (
            (self.hidden_size,),
            (
                self.num_heads // get_tp_world_size(),
                self.head_dim,
                self.value_dim // self.num_heads,
            ),
            (self.hidden_size,),
        )

    def get_prefill_checkpoint_alignment(self) -> int | None:
        """Alignment of the mid-prefill block-boundary state RWKV7 exports.

        The recurrent scan and the shift-state gather both accept any token
        position, so a checkpoint can sit on every mamba block boundary; the
        scheduler only needs the granularity it may verify.
        """
        if self.cache_config is None or not self.cache_config.enable_prefix_caching:
            return None
        if self.cache_config.mamba_cache_mode != "align":
            return None
        return 1

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec | None:
        spec = super().get_kv_cache_spec(vllm_config)
        if not isinstance(spec, MambaSpec):
            return spec
        # Do not advertise an internal prefill checkpoint block.
        #
        # Advertising one keeps a cold prompt in a single forward and exports
        # the reusable boundary state from inside it. A later prefix-cache hit
        # then recomputes only the prompt's tail, i.e. the same tokens in a
        # much narrower chunk, and the two chunk widths do not round the same
        # way: the bf16 projections are row-count sensitive (a narrower matmul
        # re-tiles its K reduction), so every block starts from a state that
        # differs in the last bits. Thirty-two recurrent layers amplify that to
        # a visible shift in the first-token logprobs (and to a different greedy
        # continuation), which is exactly the cache-hit/recompute mismatch.
        #
        # Without the advertisement the scheduler performs its own align-mode
        # split at the reusable block boundary, so the cold pass computes the
        # tail in a chunk of the same width as the hit does -- and the hit
        # reproduces the cold result bit for bit. The split costs one extra
        # forward for the prompt's last (at most one block wide) chunk.
        #
        # ``VLLM_ASCEND_RWKV7_INTERNAL_PREFILL_CHECKPOINT=1`` restores the
        # single-forward cold prefill when that extra forward is not affordable;
        # a cache hit is then no longer bit-identical to a cold pass.
        if (
            envs.VLLM_ASCEND_RWKV7_INTERNAL_PREFILL_CHECKPOINT
            and self.cache_config is not None
            and self.cache_config.enable_prefix_caching
            and self.cache_config.mamba_cache_mode == "align"
        ):
            mamba_block_size = self.cache_config.mamba_block_size
            assert mamba_block_size is not None
            return replace(
                spec,
                num_prefill_checkpoint_blocks=1,
                prefill_checkpoint_alignment=mamba_block_size,
            )
        return spec

    def _run_sequence(
        self,
        hidden_states: torch.Tensor,
        v_first: torch.Tensor | None,
        attn_shift_state: torch.Tensor | None,
        recurrent_state: torch.Tensor | None,
        ffn_shift_state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = hidden_states
        if self.pre_norm is not None:
            residual = self.pre_norm(residual)

        attn_input = self.attn_norm(residual)
        attn_out, attn_shift_state, recurrent_state, v_first_out = self.attn(
            attn_input,
            attn_shift_state,
            recurrent_state,
            v_first,
        )
        hidden_states = residual + attn_out

        ffn_input = self.ffn_norm(hidden_states)
        ffn_out, ffn_shift_state = self.ffn(ffn_input, ffn_shift_state)
        hidden_states = hidden_states + ffn_out
        return (
            hidden_states,
            v_first_out,
            attn_shift_state,
            recurrent_state,
            ffn_shift_state,
        )

    def _get_kv_state(
        self, slot_id: int, use_initial_state: bool
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if not use_initial_state:
            return None, None, None
        return (
            self.kv_cache[0][slot_id],
            self.kv_cache[1][slot_id],
            self.kv_cache[2][slot_id],
        )

    def _get_kv_states(
        self,
        slot_ids: torch.Tensor,
        has_initial_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather the three state rows for ``slot_ids``.

        The per-layer caches are views into one backing allocation, so rows are
        separated by ``layer_stride`` (measured: 168960 elements for H=2560 and
        H*D*V=163840). ``index_select`` treats such a view as a strided tensor
        and materialises the whole backing block before extracting rows, which
        asks for the full cache size (43 GiB here) and aborts. Reuse the GDN
        state helper instead: it walks rows with the explicit ``stride(0)`` and
        reads only the requested ones.
        """
        # Upstream passes the per-step ``has_initial_state`` tensor down this path, which
        # used to be None; the mask pass it then triggers costs 0.43 ms/step and only
        # exists to zero rows whose request has no state yet (a one-token prompt).
        # The gather helper already zeroes invalid rows, so keep the fast path unless
        # the user explicitly opts back into the masked one.
        all_valid = _STATE_IO_ALL_VALID and (
            has_initial_state is None or _STATE_IO_ASSUME_VALID
        )
        if has_initial_state is None:
            has_initial_state = slot_ids.new_ones(slot_ids.shape, dtype=torch.bool)
        else:
            has_initial_state = has_initial_state.to(
                device=slot_ids.device, dtype=torch.bool
            )
        attn_shift, ffn_shift = gather_ssm_states_pair(
            self.kv_cache[0], self.kv_cache[2], slot_ids, has_initial_state,
            all_valid=all_valid,
        )
        recurrent = gather_ssm_states(
            self.kv_cache[1], slot_ids, has_initial_state, all_valid=all_valid,
        )
        return attn_shift, recurrent, ffn_shift

    def _get_prefill_kv_states(
        self,
        slot_ids: torch.Tensor,
        has_initial_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # The gather kernel already zeroes rows whose has_initial_state is
        # False, so the three torch.where + zeros_like passes are redundant.
        return self._get_kv_states(slot_ids, has_initial_state)

    @torch.compiler.disable
    def _store_kv_state(
        self,
        slot_id: int,
        attn_shift_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        ffn_shift_state: torch.Tensor,
    ) -> None:
        self.kv_cache[0][slot_id].copy_(
            attn_shift_state.to(self.kv_cache[0][slot_id].dtype)
        )
        self.kv_cache[1][slot_id].copy_(
            recurrent_state.to(self.kv_cache[1][slot_id].dtype)
        )
        self.kv_cache[2][slot_id].copy_(
            ffn_shift_state.to(self.kv_cache[2][slot_id].dtype)
        )

    @torch.compiler.disable
    def _store_kv_states(
        self,
        slot_ids: torch.Tensor,
        attn_shift_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        ffn_shift_state: torch.Tensor,
    ) -> None:
        scatter_ssm_states_pair_(
            self.kv_cache[0],
            self.kv_cache[2],
            slot_ids,
            attn_shift_state.to(self.kv_cache[0].dtype),
            ffn_shift_state.to(self.kv_cache[2].dtype),
        )
        scatter_ssm_states_(
            self.kv_cache[1], slot_ids, recurrent_state.to(self.kv_cache[1].dtype)
        )

    def _run_decode_batch(
        self,
        hidden_states: torch.Tensor,
        v_first: torch.Tensor | None,
        attn_shift_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        ffn_shift_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = hidden_states
        if self.pre_norm is not None:
            residual = self.pre_norm(residual)

        if _RWKV7_CONFIG.operator_enabled("block_norms"):
            from vllm_ascend.ops.triton.fla.rwkv7_block_norms import (
                rwkv7_block_norms,
            )

            attn_input, _ = rwkv7_block_norms(
                residual,
                hidden_states,
                self.attn_norm.weight,
                self.attn_norm.bias,
                self.ffn_norm.weight,
                self.ffn_norm.bias,
                self.attn_norm.eps,
            )
            attn_out, attn_shift_state, recurrent_state, v_first_out = (
                self.attn.forward_decode_batch(
                    attn_input,
                    attn_shift_state,
                    recurrent_state,
                    v_first,
                )
            )
            hidden_states = residual + attn_out
            _, ffn_input = rwkv7_block_norms(
                residual,
                hidden_states,
                self.attn_norm.weight,
                self.attn_norm.bias,
                self.ffn_norm.weight,
                self.ffn_norm.bias,
                self.attn_norm.eps,
            )
        else:
            attn_input = self.attn_norm(residual)
            attn_out, attn_shift_state, recurrent_state, v_first_out = (
                self.attn.forward_decode_batch(
                    attn_input,
                    attn_shift_state,
                    recurrent_state,
                    v_first,
                )
            )
            hidden_states = residual + attn_out

            ffn_input = self.ffn_norm(hidden_states)
        ffn_out, ffn_shift_state = self.ffn.forward_decode_batch(
            ffn_input, ffn_shift_state
        )
        hidden_states = hidden_states + ffn_out
        return (
            hidden_states,
            v_first_out,
            attn_shift_state,
            recurrent_state,
            ffn_shift_state,
        )

    def _run_decode_batch_with_recurrent_cache(
        self,
        hidden_states: torch.Tensor,
        v_first: torch.Tensor | None,
        attn_shift_state: torch.Tensor | None,
        ffn_shift_state: torch.Tensor | None,
        recurrent_cache: torch.Tensor,
        slot_ids: torch.Tensor,
        has_initial_state: torch.Tensor | None = None,
        direct_shift: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = hidden_states
        attn_shift_cache = None
        if direct_shift:
            from vllm_ascend.ops.triton.fla.rwkv7_shift_direct import (
                rwkv7_shift_addcmul_from_cache,
            )

            if has_initial_state is None:
                has_initial_state = slot_ids.new_ones(slot_ids.shape, dtype=torch.bool)
            # The attention shift state holds the previous block's *attn_input*
            # (post pre_norm/attn_norm), so the delta must be evaluated inside
            # the attention call where that tensor exists.
            attn_shift_cache = (self.kv_cache[0], slot_ids, has_initial_state)
        if self.pre_norm is not None:
            residual = self.pre_norm(residual)
        if _rwkv7_norm is None:
            attn_input = self.attn_norm(residual)
        else:
            # One launch replaces the input cast, the norm, its two side
            # outputs and (below) the residual add.
            attn_input, _ = _rwkv7_norm(
                residual,
                None,
                self.attn_norm.weight,
                self.attn_norm.bias,
                self.attn_norm.eps,
            )
        attn_out, attn_shift_state, v_first_out = self.attn.forward_decode_batch_with_cache(
            attn_input,
            recurrent_cache,
            slot_ids,
            attn_shift_state,
            v_first,
            has_initial_state,
            shift_cache=attn_shift_cache,
        )
        if _rwkv7_norm is None:
            hidden_states = residual + attn_out
            ffn_input = self.ffn_norm(hidden_states)
        else:
            ffn_input, hidden_states = _rwkv7_norm(
                residual,
                attn_out,
                self.ffn_norm.weight,
                self.ffn_norm.bias,
                self.ffn_norm.eps,
            )
        ffn_mixed = None
        if direct_shift:
            ffn_mixed = rwkv7_shift_addcmul_from_cache(
                self.kv_cache[2], slot_ids, has_initial_state, ffn_input, self.ffn.x_k
            )
        ffn_out, ffn_shift_state = self.ffn.forward_decode_batch(
            ffn_input, ffn_shift_state, mixed=ffn_mixed
        )
        return hidden_states + ffn_out, v_first_out, attn_shift_state, ffn_shift_state

    def _run_prefill_batch(
        self,
        hidden_states: torch.Tensor,
        v_first: torch.Tensor | None,
        query_start_loc: torch.Tensor,
        attn_shift_state: torch.Tensor | None,
        recurrent_state: torch.Tensor | None,
        ffn_shift_state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = hidden_states
        if self.pre_norm is not None:
            residual = self.pre_norm(residual)

        attn_input = self.attn_norm(residual)
        attn_out, attn_shift_state, recurrent_state, v_first_out = (
            self.attn.forward_prefill_batch(
                attn_input,
                query_start_loc,
                attn_shift_state,
                recurrent_state,
                v_first,
            )
        )
        hidden_states = residual + attn_out

        ffn_input = self.ffn_norm(hidden_states)
        ffn_out, ffn_shift_state = self.ffn.forward_prefill_batch(
            ffn_input,
            query_start_loc,
            ffn_shift_state,
        )
        hidden_states = hidden_states + ffn_out
        return (
            hidden_states,
            v_first_out,
            attn_shift_state,
            recurrent_state,
            ffn_shift_state,
        )

    def _run_prefill_sequence_cache_all(
        self,
        hidden_states: torch.Tensor,
        v_first: torch.Tensor | None,
        num_computed_tokens: int,
        block_idx_first_scheduled_token: int,
        block_idx_last_scheduled_token: int,
        state_indices_row: torch.Tensor,
        attn_shift_state: torch.Tensor | None,
        recurrent_state: torch.Tensor | None,
        ffn_shift_state: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        assert self.cache_config is not None
        assert self.cache_config.mamba_block_size is not None
        boundary_positions = _rwkv7_cache_all_boundary_positions(
            num_computed_tokens=num_computed_tokens,
            block_idx_first_scheduled_token=block_idx_first_scheduled_token,
            block_idx_last_scheduled_token=block_idx_last_scheduled_token,
            block_size=self.cache_config.mamba_block_size,
            query_len=hidden_states.shape[0],
            device=hidden_states.device,
        )
        residual = hidden_states
        if self.pre_norm is not None:
            residual = self.pre_norm(residual)
        attn_input = self.attn_norm(residual)
        (
            attn_out,
            attn_shift_state,
            recurrent_state,
            v_first_out,
            checkpoint_recurrent_states,
        ) = self.attn.forward_prefill_cache_all(
            attn_input,
            boundary_positions,
            attn_shift_state,
            recurrent_state,
            v_first,
        )
        hidden_states = residual + attn_out
        ffn_input = self.ffn_norm(hidden_states)
        ffn_out, ffn_shift_state = self.ffn(ffn_input, ffn_shift_state)
        hidden_states = hidden_states + ffn_out
        block_slot_ids = state_indices_row[
            block_idx_first_scheduled_token:block_idx_last_scheduled_token
        ].to(torch.long)
        return (
            hidden_states,
            v_first_out,
            attn_shift_state,
            recurrent_state,
            ffn_shift_state,
            block_slot_ids,
            attn_input.index_select(0, boundary_positions),
            checkpoint_recurrent_states,
            ffn_input.index_select(0, boundary_positions),
        )

    def _run_prefill_batch_cache_all(
        self,
        hidden_states: torch.Tensor,
        v_first: torch.Tensor | None,
        query_start_loc: torch.Tensor,
        checkpoint_positions: torch.Tensor,
        checkpoint_offsets: torch.Tensor,
        checkpoint_absolute_positions: torch.Tensor,
        attn_shift_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        ffn_shift_state: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        residual = hidden_states
        if self.pre_norm is not None:
            residual = self.pre_norm(residual)
        attn_input = self.attn_norm(residual)
        (
            attn_out,
            attn_shift_state,
            recurrent_state,
            v_first_out,
            checkpoint_recurrent_states,
        ) = self.attn.forward_prefill_batch_cache_all(
            attn_input,
            query_start_loc,
            checkpoint_positions,
            checkpoint_offsets,
            attn_shift_state,
            recurrent_state,
            v_first,
        )
        hidden_states = residual + attn_out
        ffn_input = self.ffn_norm(hidden_states)
        ffn_out, ffn_shift_state = self.ffn.forward_prefill_batch(
            ffn_input, query_start_loc, ffn_shift_state
        )
        hidden_states = hidden_states + ffn_out
        return (
            hidden_states,
            v_first_out,
            attn_shift_state,
            recurrent_state,
            ffn_shift_state,
            attn_input.index_select(0, checkpoint_absolute_positions),
            checkpoint_recurrent_states,
            ffn_input.index_select(0, checkpoint_absolute_positions),
        )

    def _forward_runtime(
        self,
        hidden_states: torch.Tensor,
        v_first: torch.Tensor | None,
        output: torch.Tensor,
        v_first_out: torch.Tensor,
        attn_metadata: LinearAttentionMetadata | None = None,
    ) -> None:
        if attn_metadata is None and is_forward_context_available():
            forward_context = get_forward_context()
            runtime_attn_metadata = forward_context.attn_metadata
            if runtime_attn_metadata is not None:
                assert isinstance(runtime_attn_metadata, dict)
                maybe_metadata = runtime_attn_metadata.get(self.prefix)
                assert maybe_metadata is None or isinstance(
                    maybe_metadata, LinearAttentionMetadata
                )
                attn_metadata = maybe_metadata

        if attn_metadata is None:
            out, vf_out, _, _, _ = self._run_sequence(
                hidden_states, v_first, None, None, None
            )
            output[: out.shape[0]] = out
            v_first_out[: vf_out.shape[0]] = vf_out
            return

        num_actual_tokens = (
            attn_metadata.num_decode_tokens + attn_metadata.num_prefill_tokens
        )
        hidden_states = hidden_states[:num_actual_tokens]
        if v_first is not None:
            v_first = v_first[:num_actual_tokens]

        output_slice = output[:num_actual_tokens]
        v_first_slice = v_first_out[:num_actual_tokens]
        state_indices = attn_metadata.state_indices_tensor
        cache_all = (
            self.cache_config is not None
            and self.cache_config.mamba_cache_mode == "all"
            and getattr(attn_metadata, "num_computed_tokens", None) is not None
            and getattr(attn_metadata, "block_idx_last_computed_token", None)
            is not None
            and getattr(attn_metadata, "block_idx_first_scheduled_token", None)
            is not None
            and getattr(attn_metadata, "block_idx_last_scheduled_token", None)
            is not None
        )

        if attn_metadata.num_decode_tokens > 0:
            if cache_all:
                decode_slot_ids = state_indices[: attn_metadata.num_decodes].gather(
                    1,
                    attn_metadata.block_idx_last_computed_token[
                        : attn_metadata.num_decodes
                    ].unsqueeze(1),
                ).squeeze(1).to(torch.long)
                decode_output_slot_ids = state_indices[
                    : attn_metadata.num_decodes
                ].gather(
                    1,
                    attn_metadata.block_idx_last_scheduled_token[
                        : attn_metadata.num_decodes
                    ].unsqueeze(1),
                ).squeeze(1).to(torch.long)
            else:
                decode_slot_ids = state_indices[: attn_metadata.num_decodes].to(
                    dtype=torch.long
                )
                decode_output_slot_ids = decode_slot_ids
            can_use_cache_recurrent = (
                _RWKV7_CONFIG.recurrent_backend.uses_persistent_cache
                and _RWKV7_CONFIG.recurrent_enabled()
                and not cache_all
                and self.kv_cache[1].dtype == RWKV7_RUNTIME_DTYPE
                and self.kv_cache[1].ndim == 4
                and self.kv_cache[1].stride(1) == self.kv_cache[1].shape[2] * self.kv_cache[1].shape[3]
                and self.kv_cache[1].stride(2) == self.kv_cache[1].shape[3]
                and self.kv_cache[1].stride(3) == 1
                and decode_slot_ids.numel() == attn_metadata.num_decode_tokens
            )
            # A row whose request has no tokens before this step (seq_len 1)
            # must start from zero state; it reaches the decode path when the
            # whole prompt is a single token. Both decode branches below read
            # state, so the rule is computed once here.
            decode_seq_lens = attn_metadata.seq_lens[: attn_metadata.num_decode_tokens]
            decode_has_init = decode_seq_lens > 1
            if can_use_cache_recurrent:
                direct_shift = bool(envs.VLLM_ASCEND_RWKV7_SHIFT_CACHE_DIRECT)
                if direct_shift:
                    attn_shift = ffn_shift = None
                else:
                    attn_shift, ffn_shift = (
                        *gather_ssm_states_pair(
                            self.kv_cache[0],
                            self.kv_cache[2],
                            decode_slot_ids,
                            # Same reasoning as _get_kv_states: the helper zeroes
                            # rows without state, so skip the mask pass unless
                            # the user opted back into it.
                            None if _STATE_IO_ASSUME_VALID else decode_has_init,
                        ),
                    )
                out, vf_out, attn_shift, ffn_shift = (
                    self._run_decode_batch_with_recurrent_cache(
                        hidden_states[: attn_metadata.num_decode_tokens],
                        None
                        if v_first is None
                        else v_first[: attn_metadata.num_decode_tokens],
                        attn_shift,
                        ffn_shift,
                        self.kv_cache[1],
                        decode_slot_ids,
                        decode_has_init,
                        direct_shift=direct_shift,
                    )
                )
            else:
                # This branch keeps one state row per request and is used when
                # the fused persistent-cache path declines the batch. A request
                # whose prompt was a single token still has no state to resume
                # from, so the zero-state rule has to apply here as well.
                states = self._get_kv_states(decode_slot_ids, decode_has_init)
                out, vf_out, attn_shift, recurrent, ffn_shift = self._run_decode_batch(
                    hidden_states[: attn_metadata.num_decode_tokens],
                    None if v_first is None else v_first[: attn_metadata.num_decode_tokens],
                    *states,
                )
            output_slice[: attn_metadata.num_decode_tokens] = out
            v_first_slice[: attn_metadata.num_decode_tokens] = vf_out
            from vllm_ascend.ops.triton.fla.rwkv7_shift_state_cache import (
                rwkv7_shift_state_cache,
            )

            if envs.VLLM_ASCEND_RWKV7_DISABLE_TRITON:
                # 310P has no Triton backend; write both shift caches with the
                # same device-side row scatter used for the recurrent state.
                _shift_slots = decode_output_slot_ids.to(torch.int64)
                if _STATE_IO_AUDIT and not getattr(self, "_state_io_audited", False):
                    self._state_io_audited = True
                    _neg = int((_shift_slots < 0).sum().item())
                    print("[state-io] decode slots: %d total, %d negative"
                          % (_shift_slots.numel(), _neg), flush=True)
                # NOTE: an all-valid fast path here was tried and reverted -- the
                # graph-capture pass runs with a dummy batch where the slot count
                # and the source row count differ (8 vs 368), and index_copy_
                # requires them equal while the masked where() broadcast.
                _shift_valid = _shift_slots >= 0
                _shift_safe = torch.where(
                    _shift_valid, _shift_slots, torch.zeros_like(_shift_slots)
                )
                for _cache, _source in (
                    (self.kv_cache[0], attn_shift),
                    (self.kv_cache[2], ffn_shift),
                ):
                    _rows = _cache.reshape(_cache.shape[0], -1)
                    _values = _source.to(_cache.dtype).reshape(
                        _source.shape[0], _rows.shape[1]
                    )
                    _previous = _rows.index_select(0, _shift_safe)
                    _merged = torch.where(_shift_valid.unsqueeze(1), _values, _previous)
                    _rows.index_copy_(0, _shift_safe, _merged)
            else:
                rwkv7_shift_state_cache(
                    self.kv_cache[0],
                    self.kv_cache[2],
                    decode_output_slot_ids,
                    attn_shift,
                    ffn_shift,
                )
            if not can_use_cache_recurrent:
                scatter_ssm_states_(
                    self.kv_cache[1],
                    decode_output_slot_ids,
                    recurrent.to(self.kv_cache[1].dtype),
                )

        prefill_req_offset = attn_metadata.num_decodes
        prefill_token_offset = attn_metadata.num_decode_tokens
        if attn_metadata.num_prefills > 0:
            prefill_req_end = prefill_req_offset + attn_metadata.num_prefills
            if cache_all:
                prefill_query_start_loc = (
                    attn_metadata.query_start_loc[
                        prefill_req_offset : prefill_req_end + 1
                    ]
                    - prefill_token_offset
                )
                cache_all_state_indices = state_indices[
                    prefill_req_offset:prefill_req_end
                ]
                block_idx_last_computed = attn_metadata.block_idx_last_computed_token[
                    prefill_req_offset:prefill_req_end
                ]
                block_idx_first_scheduled = attn_metadata.block_idx_first_scheduled_token[
                    prefill_req_offset:prefill_req_end
                ]
                block_idx_last_scheduled = attn_metadata.block_idx_last_scheduled_token[
                    prefill_req_offset:prefill_req_end
                ]
                num_computed_tokens = attn_metadata.num_computed_tokens[
                    prefill_req_offset:prefill_req_end
                ]
                input_slot_ids = cache_all_state_indices.gather(
                    1, block_idx_last_computed.unsqueeze(1)
                ).squeeze(1).to(torch.long)
                output_slot_ids = cache_all_state_indices.gather(
                    1, block_idx_last_scheduled.unsqueeze(1)
                ).squeeze(1).to(torch.long)
                has_initial_state = num_computed_tokens > 0
                (
                    checkpoint_positions,
                    checkpoint_absolute_positions,
                    checkpoint_counts,
                    block_slot_ids,
                ) = _rwkv7_cache_all_packed_checkpoint_metadata(
                    prefill_query_start_loc=prefill_query_start_loc,
                    cache_all_state_indices=cache_all_state_indices,
                    block_idx_first_scheduled=block_idx_first_scheduled,
                    block_idx_last_scheduled=block_idx_last_scheduled,
                    num_computed_tokens=num_computed_tokens,
                    block_size=self.cache_config.mamba_block_size,
                )
                checkpoint_offsets = _rwkv7_checkpoint_offsets_from_counts(
                    checkpoint_counts
                )
                states = self._get_prefill_kv_states(
                    input_slot_ids, has_initial_state
                )
                (
                    out,
                    vf_out,
                    attn_shift,
                    recurrent,
                    ffn_shift,
                    block_attn_shift_states,
                    checkpoint_recurrent_states,
                    block_ffn_shift_states,
                ) = self._run_prefill_batch_cache_all(
                    hidden_states[prefill_token_offset:num_actual_tokens],
                    None
                    if v_first is None
                    else v_first[prefill_token_offset:num_actual_tokens],
                    prefill_query_start_loc,
                    checkpoint_positions,
                    checkpoint_offsets,
                    checkpoint_absolute_positions,
                    *states,
                )
                output_slice[prefill_token_offset:num_actual_tokens] = out
                v_first_slice[prefill_token_offset:num_actual_tokens] = vf_out
                self._store_kv_states(
                    torch.cat((block_slot_ids, output_slot_ids)),
                    torch.cat((block_attn_shift_states, attn_shift)),
                    torch.cat((checkpoint_recurrent_states, recurrent)),
                    torch.cat((block_ffn_shift_states, ffn_shift)),
                )
                return
            # Align mode with an internal prefill checkpoint: the scheduler
            # made this chunk end at the prompt's reusable block boundary and
            # kept it in one forward, so this pass must write the boundary
            # state itself (the split path used to get it from the earlier
            # chunk). The metadata precomputes the packed boundary rows once
            # per step; each layer's recurrent scan emits its state row and
            # the shift states are the boundary token's activations.
            prefill_checkpoint = getattr(attn_metadata, "prefill_checkpoint", None)
            if prefill_checkpoint is not None:
                (
                    checkpoint_positions,
                    checkpoint_offsets,
                    checkpoint_absolute_positions,
                    all_slot_ids,
                    prefill_slot_ids,
                    prefill_query_start_loc,
                    has_initial_state,
                ) = prefill_checkpoint
                states = self._get_prefill_kv_states(
                    prefill_slot_ids, has_initial_state
                )
                (
                    out,
                    vf_out,
                    attn_shift,
                    recurrent,
                    ffn_shift,
                    checkpoint_attn_shift_states,
                    checkpoint_recurrent_states,
                    checkpoint_ffn_shift_states,
                ) = self._run_prefill_batch_cache_all(
                    hidden_states[prefill_token_offset:num_actual_tokens],
                    None
                    if v_first is None
                    else v_first[prefill_token_offset:num_actual_tokens],
                    prefill_query_start_loc,
                    checkpoint_positions,
                    checkpoint_offsets,
                    checkpoint_absolute_positions,
                    *states,
                )
                output_slice[prefill_token_offset:num_actual_tokens] = out
                v_first_slice[prefill_token_offset:num_actual_tokens] = vf_out
                self._store_kv_states(
                    all_slot_ids,
                    torch.cat((checkpoint_attn_shift_states, attn_shift)),
                    torch.cat((checkpoint_recurrent_states, recurrent)),
                    torch.cat((checkpoint_ffn_shift_states, ffn_shift)),
                )
                return
            prefill_slot_ids = state_indices[prefill_req_offset:prefill_req_end].to(
                dtype=torch.long
            )
            prefill_query_start_loc = (
                attn_metadata.query_start_loc[prefill_req_offset : prefill_req_end + 1]
                - prefill_token_offset
            )
            query_lens = prefill_query_start_loc[1:] - prefill_query_start_loc[:-1]
            prefill_seq_lens = attn_metadata.seq_lens[
                prefill_req_offset:prefill_req_end
            ]
            has_initial_state = prefill_seq_lens > query_lens
            states = self._get_prefill_kv_states(
                prefill_slot_ids,
                has_initial_state,
            )
            out, vf_out, attn_shift, recurrent, ffn_shift = self._run_prefill_batch(
                hidden_states[prefill_token_offset:num_actual_tokens],
                (
                    None
                    if v_first is None
                    else v_first[prefill_token_offset:num_actual_tokens]
                ),
                prefill_query_start_loc,
                *states,
            )
            output_slice[prefill_token_offset:num_actual_tokens] = out
            v_first_slice[prefill_token_offset:num_actual_tokens] = vf_out
            self._store_kv_states(
                prefill_slot_ids,
                attn_shift,
                recurrent,
                ffn_shift,
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        v_first: torch.Tensor | None,
        attn_metadata: LinearAttentionMetadata | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        output = torch.empty_like(hidden_states)
        v_first_out = torch.empty(
            (hidden_states.shape[0], self.local_value_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        if is_forward_context_available() and hidden_states.device.type == "npu":
            torch.ops.vllm.rwkv7_block_forward(
                hidden_states,
                _custom_op_optional_tensor(v_first, like=hidden_states),
                output,
                v_first_out,
                self.prefix,
            )
        else:
            self._forward_runtime(
                hidden_states,
                v_first,
                output,
                v_first_out,
                attn_metadata=attn_metadata,
            )
        return output, v_first_out


def _validate_rwkv7_experimental_gates(vllm_config: VllmConfig) -> None:
    """Reject experimental RWKV7 integrations before they crash deep in setup.

    Breakable CUDAGraph capture is retained for validation but fails late: it
    does not proxy ``set_attn_backend``. Fail at the earliest compile/model-load
    decision boundary so operators get a clear error instead of a deep crash.
    """
    if (
        envs_vllm.VLLM_USE_BREAKABLE_CUDAGRAPH
        and not _RWKV7_BREAKABLE_CUDAGRAPH_SUPPORTED
    ):
        raise NotImplementedError(
            "RWKV7 does not support VLLM_USE_BREAKABLE_CUDAGRAPH: the breakable "
            "capture does not proxy set_attn_backend, so capture fails in the "
            "model runner. Unset VLLM_USE_BREAKABLE_CUDAGRAPH to use the default "
            "graph mode."
        )

def _rwkv7_should_compile(vllm_config: VllmConfig) -> bool:
    _validate_rwkv7_experimental_gates(vllm_config)
    cudagraph_mode = vllm_config.compilation_config.cudagraph_mode
    if not cudagraph_mode.has_full_cudagraphs():
        return True
    if cudagraph_mode.has_piecewise_cudagraphs():
        return vllm_config.use_v2_model_runner
    return False


@support_torch_compile(
    enable_if=_rwkv7_should_compile,
    dynamic_arg_dims={
        # Without this the compiled graph bakes the profiling token count
        # into the intermediate buffers, so every decode step copies a
        # [max_num_batched_tokens, hidden] block per layer.
        "input_ids": 0,
        "positions": 0,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class RWKV7Model(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        if envs.VLLM_ASCEND_RWKV7_FFN_W8A8:
            # FFN-only W8A8: only ``...ffn.key`` / ``...ffn.value`` are
            # quantized; every other linear keeps the unquantized method it
            # would get without a quant config.
            from vllm_ascend._310p.quantization.xk_ffn_w8a8 import (
                XkFfnOnlyW8A8Config,
            )

            quant_config = XkFfnOnlyW8A8Config()
            logger.info_once(
                "RWKV7 FFN W8A8 enabled (VLLM_ASCEND_RWKV7_FFN_W8A8=1): "
                "quantizing ffn.key/ffn.value only"
            )
        self.config = config
        self.runtime_dtype = model_config.dtype

        if config.attn is not None:
            raise NotImplementedError(
                "Hybrid RWKV7 checkpoints with transformer attention are "
                "not supported yet."
            )

        value_dims = config.value_dim
        if len(set(value_dims)) != 1:
            raise NotImplementedError(
                "RWKV7 with per-layer `value_dim` variation is not supported yet."
            )

        self.local_value_dim = value_dims[0] // get_tp_world_size()
        self.vocab_size = config.vocab_size
        self.embed_tokens = (
            VocabParallelEmbedding(config.vocab_size, config.hidden_size)
            if get_pp_group().is_first_rank
            else PPMissingLayer()
        )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: RWKV7Block(
                config=config,
                layer_idx=int(prefix.split(".")[-1]),
                model_config=model_config,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=prefix,
            ),
            prefix=f"{prefix}.layers",
        )

        self.norm = (
            nn.LayerNorm(
                config.hidden_size,
                eps=config.norm_eps,
                elementwise_affine=True,
                bias=config.norm_bias,
            )
            if get_pp_group().is_last_rank
            else PPMissingLayer()
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def _pp_runtime_dtype(self) -> torch.dtype:
        # RWKV7 keeps inter-stage activations in the model dtype so PP dummy runs
        # and stage-to-stage transfers match the numerics used inside blocks.
        return self.runtime_dtype

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        del dtype
        runtime_dtype = self._pp_runtime_dtype()
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (batch_size, self.config.hidden_size),
                    dtype=runtime_dtype,
                    device=device,
                ),
                "v_first": torch.zeros(
                    (batch_size, self.local_value_dim),
                    dtype=runtime_dtype,
                    device=device,
                ),
            }
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors:
        del positions
        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        if attn_metadata is not None:
            assert isinstance(attn_metadata, dict)

        if get_pp_group().is_first_rank:
            hidden_states = (
                inputs_embeds
                if inputs_embeds is not None
                else self.embed_input_ids(input_ids)
            )
            v_first = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            v_first = intermediate_tensors["v_first"]
            runtime_dtype = self._pp_runtime_dtype()
            if hidden_states.dtype != runtime_dtype:
                hidden_states = hidden_states.to(runtime_dtype)
            if v_first.dtype != runtime_dtype:
                v_first = v_first.to(runtime_dtype)

        for layer in islice(self.layers, self.start_layer, self.end_layer):
            layer_metadata = (
                None if attn_metadata is None else attn_metadata.get(layer.prefix)
            )
            assert layer_metadata is None or isinstance(
                layer_metadata, LinearAttentionMetadata
            )
            hidden_states, v_first = layer(
                hidden_states=hidden_states,
                v_first=v_first,
                attn_metadata=layer_metadata,
            )

        if not get_pp_group().is_last_rank:
            assert v_first is not None
            runtime_dtype = self._pp_runtime_dtype()
            if hidden_states.dtype != runtime_dtype:
                hidden_states = hidden_states.to(runtime_dtype)
            if v_first.dtype != runtime_dtype:
                v_first = v_first.to(runtime_dtype)
            return IntermediateTensors(
                {"hidden_states": hidden_states, "v_first": v_first}
            )

        hidden_states = self.norm(hidden_states)
        return hidden_states


class RWKV7ForCausalLM(
    nn.Module,
    HasInnerState,
    IsAttentionFree,
    SupportsPP,
    SupportsMambaPrefixCaching,
):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.model = RWKV7Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )

        if get_pp_group().is_last_rank:
            if config.tie_word_embeddings:
                # Tied embeddings: lm_head aliases the input embedding table, so
                # it must stay fp16 so the projection sees the activation dtype.
                self.lm_head = self.model.embed_tokens
            else:
                # The LM head may be quantized by a ModelSlim checkpoint: it
                # is a VocabParallelEmbedding, whose quant path creates the
                # same weight_scale/weight_offset parameters as a Linear.
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    quant_config=vllm_config.quant_config,
                    prefix=maybe_prefix(prefix, "lm_head"),
                )
            self.logits_processor = LogitsProcessor(config.vocab_size)
        else:
            self.lm_head = PPMissingLayer()

        model_dtype = vllm_config.model_config.dtype
        self.model.to(model_dtype)
        if get_pp_group().is_last_rank:
            self.lm_head.to(model_dtype)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        return self.model.make_empty_intermediate_tensors(batch_size, dtype, device)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # A quantized lm_head stores int8 weights; the projection must see the
        # activation dtype (the quant method quantizes it internally).  For an
        # unquantized head this is identical to the old weight-dtype cast.
        logits_dtype = hidden_states.dtype
        return self.logits_processor(self.lm_head, hidden_states.to(logits_dtype))

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, ...]:
        return (
            RWKV7_RUNTIME_DTYPE,
            RWKV7_RUNTIME_DTYPE,
            RWKV7_RUNTIME_DTYPE,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, ...], ...]:
        config = vllm_config.model_config.hf_config
        if len(set(config.value_dim)) != 1:
            raise NotImplementedError(
                "RWKV7 with per-layer `value_dim` variation is not supported yet."
            )
        return (
            (config.hidden_size,),
            (
                config.num_heads // vllm_config.parallel_config.tensor_parallel_size,
                config.head_dim,
                config.value_dim[0] // config.num_heads,
            ),
            (config.hidden_size,),
        )

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, ...]:
        temporal = MambaStateCopyFuncCalculator.linear_attention_state_copy_func()[0]
        return (temporal, temporal, temporal)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def iter_weights():
            for name, tensor in weights:
                yield from _iter_rwkv7_weight_aliases(name, tensor)

        loader = AutoWeightsLoader(self)
        return loader.load_weights(iter_weights())
