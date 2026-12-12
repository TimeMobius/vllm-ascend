#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# This file is mainly Adapted from vllm-project/vllm/vllm/envs.py
# Copyright 2023 The vLLM team.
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

import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from vllm_ascend.rwkv7_config import (
        ResolvedRWKV7Config as ResolvedRWKV7Config,
    )
    from vllm_ascend.rwkv7_config import (
        RWKV7Observability as RWKV7Observability,
    )
    from vllm_ascend.rwkv7_config import (
        RWKV7OperatorOverride as RWKV7OperatorOverride,
    )
    from vllm_ascend.rwkv7_config import (
        RWKV7Preset as RWKV7Preset,
    )
    from vllm_ascend.rwkv7_config import (
        RWKV7RecurrentBackend as RWKV7RecurrentBackend,
    )

# This module is loaded on its own by ``setup.py`` (``importlib`` spec, module
# name ``envs``) to read build-time settings, so imports of sibling modules have
# to stay lazy. A module-level ``from vllm_ascend...`` import would execute
# ``vllm_ascend/__init__.py`` while the package is not importable yet and break
# ``pip install -e .`` (build-isolated metadata generation).
_RWKV7_LAZY_EXPORTS = frozenset(
    {
        "ResolvedRWKV7Config",
        "RWKV7Observability",
        "RWKV7OperatorOverride",
        "RWKV7Preset",
        "RWKV7RecurrentBackend",
    }
)


def resolve_rwkv7_config() -> "ResolvedRWKV7Config":
    """Resolve the RWKV7 configuration; see :mod:`vllm_ascend.rwkv7_config`."""
    from vllm_ascend.rwkv7_config import resolve_rwkv7_config as _resolve

    return _resolve()


# The begin-* and end* here are used by the documentation generator
# to extract the used env vars.


# begin-env-vars-definition


env_variables: dict[str, Callable[[], Any]] = {
    # max compile thread number for package building. Usually, it is set to
    # the number of CPU cores. If not set, the default value is None, which
    # means all number of CPU cores will be used.
    "MAX_JOBS": lambda: os.getenv("MAX_JOBS", None),
    # The build type of the package. It can be one of the following values:
    # Release, Debug, RelWithDebugInfo. If not set, the default value is Release.
    "CMAKE_BUILD_TYPE": lambda: os.getenv("CMAKE_BUILD_TYPE"),
    # Whether to compile custom kernels. If not set, the default value is True.
    # If set to False, the custom kernels will not be compiled.
    # This configuration option should only be set to False when running UT
    # scenarios in an environment without an NPU. Do not set it to False in
    # other scenarios.
    "COMPILE_CUSTOM_KERNELS": lambda: bool(int(os.getenv("COMPILE_CUSTOM_KERNELS", "1"))),
    # The CXX compiler used for compiling the package. If not set, the default
    # value is None, which means the system default CXX compiler will be used.
    "CXX_COMPILER": lambda: os.getenv("CXX_COMPILER", None),
    # The C compiler used for compiling the package. If not set, the default
    # value is None, which means the system default C compiler will be used.
    "C_COMPILER": lambda: os.getenv("C_COMPILER", None),
    # The version of the Ascend chip. It's used for package building.
    # If not set, we will query chip info through `npu-smi`.
    # Please make sure that the version is correct.
    "SOC_VERSION": lambda: os.getenv("SOC_VERSION", None),
    # If set, vllm-ascend will print verbose logs during compilation
    "VERBOSE": lambda: bool(int(os.getenv("VERBOSE", "0"))),
    # The home path for CANN toolkit. If not set, the default value is
    # /usr/local/Ascend/ascend-toolkit/latest
    "ASCEND_HOME_PATH": lambda: os.getenv("ASCEND_HOME_PATH", None),
    # The path for HCCL library, it's used by pyhccl communicator backend. If
    # not set, the default value is libhccl.so.
    "HCCL_SO_PATH": lambda: os.getenv("HCCL_SO_PATH", None),
    # The version of vllm is installed. This value is used for developers who
    # installed vllm from source locally. In this case, the version of vllm is
    # usually changed. For example, if the version of vllm is "0.9.0", but when
    # it's installed from source, the version of vllm is usually set to "0.9.1".
    # In this case, developers need to set this value to "0.9.0" to make sure
    # that the correct package is installed.
    "VLLM_VERSION": lambda: os.getenv("VLLM_VERSION", None),
    # Whether to anbale dynamic EPLB
    "DYNAMIC_EPLB": lambda: os.getenv("DYNAMIC_EPLB", "false").lower(),
    # Control the aclrtMemcpyBatchAsync compile path for KV cache offloading.
    # "1": force enable, "0": force disable, None: auto-detect from CANN headers.
    "VLLM_ASCEND_ENABLE_BATCH_MEMCPY": lambda: os.getenv("VLLM_ASCEND_ENABLE_BATCH_MEMCPY", None),
    # Smallest buffer (bytes) that may use real NPU UVA when
    # PYTORCH_NPU_ALLOC_CONF enables ``pinned_mem_register:True``. Ascend kernels
    # reach UVA host memory only with block-wide accesses: a scalar access or an
    # atomic to host memory faults the AI core and can hang the device, and the
    # sampler reads per-request state one element at a time. Buffers below this
    # floor therefore stay device-resident, while the large cold all-token-id
    # table is mapped and its device footprint reclaimed. Default: 268435456
    # (256 MiB). Valid range: >= 0; 0 maps every buffer (unsafe for sampling).
    "VLLM_ASCEND_UVA_MIN_BYTES": lambda: int(os.getenv("VLLM_ASCEND_UVA_MIN_BYTES", 256 * 1024 * 1024)),
    # Deployment-facing RWKV7 policy preset. One of: reference, auto,
    # throughput. Expands to a default recurrent backend plus per-operator
    # Triton modes; see vllm_ascend/rwkv7_config.py for the exact hierarchy.
    "VLLM_ASCEND_RWKV7_PRESET": lambda: resolve_rwkv7_config().preset,
    # Select the RWKV7 recurrent backend. One of: auto, reference, ascendc,
    # triton_t1, triton_t1_cache. Expert override that takes higher priority
    # than the PRESET recurrent choice (but lower than an explicit recurrent
    # key inside VLLM_ASCEND_RWKV7_OPERATOR_OVERRIDES).
    "VLLM_ASCEND_RWKV7_RECURRENT_BACKEND": lambda: resolve_rwkv7_config().recurrent_backend,
    # RWKV7 observability level. One of: off, summary. Replaces the boolean
    # VLLM_ASCEND_RWKV7_PROFILE. summary records hit/guard-fallback/kernel-
    # exception counters and prints a summary at process exit.
    "VLLM_ASCEND_RWKV7_OBSERVABILITY": lambda: resolve_rwkv7_config().observability,
    # Strict per-operator RWKV7 Triton dispatch overrides, expressed as JSON.
    # Highest precedence. Keys: mix6, kk_pre, epilogue, block_norms with
    # values triton/reference/auto, plus an optional recurrent key equal to
    # one of the recurrent-backend enum values. Unset/blank/{} means no
    # override (the PRESET expansion applies).
    "VLLM_ASCEND_RWKV7_OPERATOR_OVERRIDES": lambda: resolve_rwkv7_config().operator,
    # Disable the torch_npu static-kernel / super-kernel fusion passes that
    # RWKV7 enables by default on the v2 piecewise path (they cost ~3-4% of the
    # decode step when off). 0: keep them on, 1: fall back to one kernel per op.
    "VLLM_ASCEND_RWKV7_DISABLE_GRAPH_FUSION": lambda: int(
        os.getenv("VLLM_ASCEND_RWKV7_DISABLE_GRAPH_FUSION", "0")
    ),
    # FFN-only W8A8 for RWKV7 on 310P (probe/experiment). 0 (default): the
    # stock fp16 path. 1: quantize only ``...ffn.key`` / ``...ffn.value`` to
    # per-channel int8 weight + per-token dynamic int8 activation. The FFN pair
    # is ~62% of the per-rank weight bytes streamed per decode step and int8
    # measures 1.75x faster there at M=1; attention/LoRA stay fp16 because they
    # are latency bound and measure slower in int8. Falls back to fp16 per-layer
    # at load time if quantization fails.
    "VLLM_ASCEND_RWKV7_FFN_W8A8": lambda: int(
        os.getenv("VLLM_ASCEND_RWKV7_FFN_W8A8", "0")
    ),
    # RWKV7 chunked prefill: the WY transform stays in torch while the
    # inter-chunk state recursion runs in the AscendC ``Rwkv7ChunkFwdH`` kernel.
    # 1: use the chunked path on 310P; 0 (default): the per-token torch loop or
    # the scalar recurrent kernel, i.e. the pre-chunked behaviour.
    "VLLM_ASCEND_RWKV7_CHUNKED_PREFILL": lambda: int(
        os.getenv("VLLM_ASCEND_RWKV7_CHUNKED_PREFILL", "0")
    ),
    # RWKV7 scalar AscendC recurrent kernel scope: 1 (default) only replaces the
    # prefill scan; 0 also replaces the decode step, which measured 33% slower
    # than the torch composition on 310P and is therefore not recommended.
    "VLLM_ASCEND_RWKV7_ASCENDC_PREFILL_ONLY": lambda: int(
        os.getenv("VLLM_ASCEND_RWKV7_ASCENDC_PREFILL_ONLY", "1")
    ),
    # RWKV7 lm_head int8 (per-channel weight + per-token dynamic activation).
    # 0 (default): fp16 logits GEMM. 1: quantize ``lm_head`` only; with TP=4 each
    # rank holds 84 MB fp16 / 42 MB int8 of logits weight, all of it streamed
    # once per decode step. Ignored when ``tie_word_embeddings`` aliases lm_head
    # to the input embedding table (that table must stay fp16).
    # Cube layout for unquantized (bf16/fp16) linear weights.
    # 1 (default): weights with both dimensions above 2560 (the FFN pair and
    # lm_head) are stored in FRACTAL_NZ, which is 17% faster than the ND
    # default for decode-shaped GEMMs; narrow and square ones keep the legacy
    # layout, where NZ measures 4% slower. This is a pure storage permutation,
    # so the matmul output stays bit-identical. 0: legacy ND / weight_nz_mode.
    # 2-7: K-major experiments for the narrow/square family (2 all ND, 3 all
    # NZ, 4/5 square or LoRA only ND, 6/7 the same with NZ). 4 was measured at
    # +2.4% decode step time at B=128 and every variant is a loss; see the
    # comment block in ops/linear.py for the numbers.
    "VLLM_ASCEND_LINEAR_WEIGHT_LAYOUT": lambda: int(
        os.getenv("VLLM_ASCEND_LINEAR_WEIGHT_LAYOUT", "1")
    ),
    # Debug: count unquantized linear apply() calls once per second, to prove
    # whether the RWKV7 block runs eagerly between piecewise graph pieces.
    "VLLM_ASCEND_DEBUG_GEMM_APPLY": lambda: int(
        os.getenv("VLLM_ASCEND_DEBUG_GEMM_APPLY", "0")
    ),
    # Force RWKV7 Triton dispatches to use the PyTorch reference
    # implementations. 0: use normal dispatch guards; 1: disable all RWKV7
    # Triton ops. This global kill switch always takes precedence over
    # VLLM_ASCEND_RWKV7_OPERATOR_OVERRIDES at the dispatch sites.
    "VLLM_ASCEND_RWKV7_DISABLE_TRITON": lambda: int(
        os.getenv("VLLM_ASCEND_RWKV7_DISABLE_TRITON", "0")
    ),
    # RWKV7 fast launch path. 1 (default): resolve each hot prefill Triton
    # kernel's CompiledKernel once and call its low-level launcher directly,
    # skipping JITFunction.run's per-call specialization/cache work. 0: always
    # use the generic Triton dispatch (A/B and triage escape hatch).
    "VLLM_ASCEND_RWKV7_FAST_LAUNCH": lambda: int(
        os.getenv("VLLM_ASCEND_RWKV7_FAST_LAUNCH", "1")
    ),
    # RWKV7 prefill epilogue implementation for A/B runs and triage. 0
    # (default): dispatch on size -- head-fixed three-launch path from
    # EPILOGUE_ROWS_LARGE_MIN_ROWS rows up, scalar-row kernel below. 1: force
    # the scalar-row kernel everywhere, which is the pre-change baseline and
    # the only way to profile it against the new one on one server.
    "VLLM_ASCEND_RWKV7_EPILOGUE_LEGACY": lambda: int(
        os.getenv("VLLM_ASCEND_RWKV7_EPILOGUE_LEGACY", "0")
    ),
    # RWKV7 prefill epilogue launch shape (the corr path). 0 (default): three
    # launches -- head-fixed statistics, per-row scalar rsqrt, head-fixed
    # apply -- which is bit-identical to the scalar-row kernel. 1: one fused
    # launch that takes the rsqrt on the multi-element variance tile, which is
    # 6.9x faster per launch (113us vs 780us at T=4096/H=40) but differs from
    # the reference by 1 ulp in 39 of 10485760 bf16 outputs (the two rsqrt
    # lowerings are distinct hardware approximations, neither correctly
    # rounded), so the 1-ulp is verified rather than assumed. Measured on the
    # shipped model it stays below the output: cold-vs-hit logprobs are still
    # 0.000e+00, qa8 is 8/8 and 20 prompts are byte-identical against the strict
    # three-launch path, while prefill is 5-7% faster. 1 (default): single
    # launch. 0: strict three-launch path, bit-identical to the previous
    # epilogue by construction -- use it when a downstream must not see any
    # last-bit change at all.
    "VLLM_ASCEND_RWKV7_EPILOGUE_SINGLE_KERNEL": lambda: int(
        os.getenv("VLLM_ASCEND_RWKV7_EPILOGUE_SINGLE_KERNEL", "1")
    ),
    # RWKV7 group-norm implementation. 0 (default, auto): reference
    # mean/var/affine decomposition on 310P, where the fused group_norm
    # kernel leaves part of the output buffer unwritten; fused F.group_norm
    # elsewhere. 1: force the reference decomposition. 2: force the fused
    # F.group_norm kernel.
    "VLLM_ASCEND_RWKV7_GNORM_MANUAL": lambda: int(os.getenv("VLLM_ASCEND_RWKV7_GNORM_MANUAL", "0")),
    # RWKV7 recurrent + shift state precision. "fp32" (default) keeps the
    # upstream-exact state and is the only mode the prefix-cache consistency
    # tests are pinned to. "bf16" halves the state read/write traffic of the
    # decode step (5.37 GB per step at B=128) at the cost of rounding the
    # recurrent state on every update. Opt-in only: never change the default
    # without re-running the cold-vs-hit cache verification.
    "VLLM_ASCEND_RWKV7_STATE_DTYPE": lambda: os.getenv("VLLM_ASCEND_RWKV7_STATE_DTYPE", "fp32"),
    # RWKV7 decode token-shift from the state cache directly. 0 (default): the
    # attention/FFN shift rows are first gathered into contiguous buffers by
    # gather_ssm_states_pair; 1: the delta / cmix kernels read the cache row
    # by slot id, dropping one gather launch and two temporary round trips per
    # layer.  Bit-identical to the gather path (same dtype rounding).
    "VLLM_ASCEND_RWKV7_SHIFT_CACHE_DIRECT": lambda: int(
        os.getenv("VLLM_ASCEND_RWKV7_SHIFT_CACHE_DIRECT", "0")
    ),
    # RWKV7 fused CMIX projection. Defaults to the reference path; set to 1
    # when validating the fused NPU kernel for this operator.
    "RWKV7_USE_FUSED_CMIX": lambda: bool(int(os.getenv("RWKV7_USE_FUSED_CMIX", "0"))),
    # RWKV7 direct linear path: call F.linear on the layer weight instead of
    # routing through quant_method.apply. Bit-identical output on NPU (verified
    # with the 8-prompt greedy set and a 200-token generation) and 1.5-2.3%
    # faster per decode step, because the custom-op dispatch costs more than the
    # GEMM itself. Set to 0 to fall back to the reference dispatch.
    "RWKV7_USE_DIRECT_LINEAR": lambda: bool(
        int(os.getenv("RWKV7_USE_DIRECT_LINEAR", "1"))
    ),
    # Emit per-layer KVPool ranged transfer audit events. Default: 0 (disabled).
    # Valid values: 0 or 1. This configuration is not sensitive.
    "VLLM_ASCEND_KVPOOL_RANGE_DEBUG": lambda: _strict_binary_env("VLLM_ASCEND_KVPOOL_RANGE_DEBUG"),
    # Override the Unified Buffer (UB) size in KB for Triton kernel tile sizing.
    # 0 (default): auto-detect from device properties, falling back to 192 KB
    # (safe for Ascend 910B/A3). Set to a positive value to override when
    # auto-detection is unavailable or for debugging UB overflow issues.
    "VLLM_ASCEND_ROPE_UB_SIZE_KB": lambda: int(os.getenv("VLLM_ASCEND_ROPE_UB_SIZE_KB") or 0),
    # Opt-in fine-grained prefix caching for standalone single-group Mamba
    # "align" models (RWKV7). Retained for validation only: the code path is
    # currently unsupported and disabled by default regardless of this flag.
    # When set, the resolver emits one warning naming the unsupported
    # list-valued recurrent state CoW and falls back to today's block-aligned
    # behavior (a single KV cache group maps to ``UnitaryKVCacheCoordinator``
    # with ``hash_block_size == mamba block size``). The retained finer-hash
    # implementation remains behind an internal support gate until worker-side
    # state copies handle list-valued recurrent caches. Valid values: 0 or 1.
    # This configuration is not sensitive.
    "VLLM_ASCEND_ENABLE_MAMBA_FINE_GRAINED_PREFIX_CACHE": lambda: _strict_binary_env(
        "VLLM_ASCEND_ENABLE_MAMBA_FINE_GRAINED_PREFIX_CACHE"
    ),
    # How an align-mode RWKV7 cold prompt is prefilled. 0 (default): the
    # scheduler splits the prompt at the reusable Mamba block boundary, so a
    # prefix-cache hit reproduces a cold pass bit for bit; the prompt's last (at
    # most one block wide) chunk becomes a second prefill forward. 1: the
    # pre-fix behaviour -- advertise an internal prefill checkpoint and keep the
    # prompt in a single forward (cheaper cold prefill, but a cache hit then
    # drifts from a cold pass at the bf16-logit ULP level). Valid values: 0 or 1.
    "VLLM_ASCEND_RWKV7_INTERNAL_PREFILL_CHECKPOINT": lambda: int(
        os.getenv("VLLM_ASCEND_RWKV7_INTERNAL_PREFILL_CHECKPOINT", "0")
    ),
    # Capture a whole single-request prefill as one ACL graph. 1 (default):
    # ``vllm::rwkv7_block_forward`` stops being a piecewise splitting op and a
    # single-request prefill replays a graph captured from a prefill-shaped
    # dummy; multi-request prefill keeps the eager block. 0: the historical
    # behaviour, where the block is an eager piecewise boundary. See
    # vllm_ascend/rwkv7_prefill_graph.py. Valid values: 0 or 1.
    "VLLM_ASCEND_RWKV7_PREFILL_CUDAGRAPH": lambda: int(
        os.getenv("VLLM_ASCEND_RWKV7_PREFILL_CUDAGRAPH", "1")
    ),
    # Extra token buckets captured for the RWKV7 single-request prefill graph,
    # comma separated. Unset: vllm_ascend/rwkv7_prefill_graph.DEFAULT_PREFILL_SIZES.
    "VLLM_ASCEND_RWKV7_PREFILL_SIZES": lambda: os.getenv(
        "VLLM_ASCEND_RWKV7_PREFILL_SIZES", ""
    ),
    # Ceiling on the request-row width of a captured prefill graph. A batch
    # wider than this has no graph and falls back to the eager block for the
    # whole step, decode rows included, so it should stay at or above
    # ``max_num_seqs``; the effective width is also bounded by that value. Valid
    # range: 1 or more, defaults to 256. See
    # vllm_ascend/rwkv7_prefill_graph.py.
    "VLLM_ASCEND_RWKV7_PREFILL_MAX_ROWS": lambda: int(
        os.getenv("VLLM_ASCEND_RWKV7_PREFILL_MAX_ROWS", "256")
    ),
    # Log one line per engine step (request/token counts and wall time) for the
    # first 400 steps, to triage whether a step replayed a graph or fell back.
    # 0 (default): silent. Valid values: 0 or 1.
    "VLLM_ASCEND_RWKV7_PREFILL_DEBUG": lambda: int(
        os.getenv("VLLM_ASCEND_RWKV7_PREFILL_DEBUG", "0")
    ),
}

# end-env-vars-definition


def __getattr__(name: str):
    # lazy evaluation of environment variables
    if name in env_variables:
        return env_variables[name]()
    # lazy evaluation of the RWKV7 config re-exports (see the note above)
    if name in _RWKV7_LAZY_EXPORTS:
        from vllm_ascend import rwkv7_config as _rwkv7_config

        return getattr(_rwkv7_config, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(env_variables.keys()) + sorted(_RWKV7_LAZY_EXPORTS)
