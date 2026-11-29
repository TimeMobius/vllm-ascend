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
"""
To customize linear communication groups or forward of classes in this file,
extend new linear operations in linear_op.py.
The classes in this file should not be modified, including AscendQKVParallelLinear,
AscendMergedColumnParallelLinear, AscendMergedColumnParallelLinear,
AscendRowParallelLinear and AscendColumnParallelLinear.
"""

import time

import torch
import torch.nn as nn
import torch_npu
from torch.nn.parameter import Parameter
from vllm.config import get_current_vllm_config
from vllm.distributed import divide
from vllm.logger import logger
from vllm.model_executor.layers.linear import (  # noqa
    WEIGHT_LOADER_V2_SUPPORTED,
    ColumnParallelLinear,
    LinearBase,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    QuantizeMethodBase,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.utils import replace_parameter, set_weight_attrs
from vllm.utils.torch_utils import direct_register_custom_op

import vllm_ascend.envs as envs
from vllm_ascend.device.device_config import is_310p
from vllm_ascend.device.hardware_profile import HardwareCapability, WeightLayoutPolicy, get_current_hardware_profile
from vllm_ascend.ops.linear_op import get_parallel_op, get_replicated_op
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ, maybe_trans_nz, vllm_version_is
from vllm_ascend.weight_switch import WeightSwitchGatherSpec, WeightSwitchMixin

# ---------------------------------------------------------------------------
# Cube layout for unquantized (bf16/fp16) linear weights.
#
# The Ascend cube can consume the weight of ``x @ W^T`` either as plain ND or
# as FRACTAL_NZ, and which one wins depends on the shape (measured on 910B3
# with 32 cold weights, at B=1, B=128 and B=2048):
#
#   FFN key    [128,2560]x[10240,2560]: ND 63.2 us -> NZ 52.7 us  (-17%)
#   FFN value  [128,10240]x[2560,10240]: ND 58.1 us -> NZ 48.0 us  (-17%)
#   lm_head    [128,2560]x[65536,2560]: ND 443 us   -> NZ 370 us   (-17%)
#   r/k/v/o    [128,2560]x[2560,2560]:  ND 31.0 us  -> NZ 32.3 us  (+4%)
#   LoRA ranks 64/96/320:               ND 29.6 us  -> NZ 30.7 us  (+4%)
#
# So NZ pays off for the wide projections and costs a little on the narrow and
# square ones. ``weight_nz_mode`` cannot express that split: its bf16 policy is
# all-or-nothing (mode 1 = never, mode 2 = everything). This selector keeps the
# legacy layout for the small matrices and forces NZ above the measured
# crossover. FRACTAL_NZ is a pure storage permutation, so the matmul result is
# bit-identical to the ND path (verified per shape with ``torch.equal``).
#
# Storing the small matrices K-major ([K, N], dropping transposeB) removes the
# transposed-B tiling from the cube's point of view. It is the one layout that
# *looks* faster in an isolated eager benchmark (15% for the square 2560x2560
# shape) and is nevertheless a loss, so the modes stay here, default off, as
# measured evidence rather than as an option.
#
# Measurements at B=128 decode on 910B3 (Xiaoke-5-3B, 32 layers):
#   * eager per-op wall clock is host-dispatch bound at these shapes: every
#     aclnn call costs ~29 us of issue time whatever the shape (a plain add is
#     22 us), while the same GEMMs back-to-back in one ACL graph replay run at
#     16-17 us. Isolated eager numbers therefore rank launch cost, not kernel
#     cost; use ACL-graph replay with cold, distinct weights instead.
#   * ACL-graph replay of 32 layers x (4 square + 8 LoRA) GEMMs: legacy ND
#     3.85 ms, K-major ND 4.66 ms (+21%), K-major NZ 4.63 ms (+20%); the same
#     chain restricted to the square projections is a wash over 4-layer bursts.
#   * in service (paired boots, itl_b B=16/64/128): legacy 14.8/21.6/31.3 ms,
#     K-major square 15.7/22.5/32.3 ms (+2.4% at B=128, outside the 1-2%
#     boot-to-boot drift). K-major for the LoRA ranks is worse still.
# The reason is device-side: the square GEMM is MTE2-bound, and aclnn's
# transposed-B ND form is already the best operand-load path. Modes:
#
#   0 legacy ND            4 K-major (ND)       square only
#   1 wide NZ (default)    5 K-major (ND)       LoRA only
#   2 K-major (ND)  all    6 K-major (NZ)       square only
#   3 K-major (NZ)  all    7 K-major (NZ)       LoRA only
#
# "all" means every weight of the narrow/square family (the square r/k/v/o
# projections and the LoRA rank GEMMs). Wide weights keep FRACTAL_NZ in every
# mode, since that is worth 17% and is unrelated to the K-major question.
# ---------------------------------------------------------------------------
NZ_LAYOUT_MIN_DIM = 2560
# aclnnMatmulWeightNZ rejects n=1/k=1 and pads tiny operands badly; stay legacy.
LAYOUT_MIN_DIM = 16


#: mode -> (apply to square matrices, apply to narrow/LoRA matrices, use NZ)
_KM_MAJOR_MODES: dict[int, tuple[bool, bool, bool]] = {
    2: (True, True, False),
    3: (True, True, True),
    4: (True, False, False),
    5: (False, True, False),
    6: (True, False, True),
    7: (False, True, True),
}


def _select_km_major(n: int, k: int, mode: int) -> str:
    """Pick the K-major layout for a narrow/square weight, if the mode asks for it."""
    square, narrow, use_nz = _KM_MAJOR_MODES.get(mode, (False, False, False))
    wanted = square if n == k else narrow
    if not wanted:
        return "legacy"
    return "kn_nz" if use_nz else "kn"


def select_weight_layout(weight: torch.Tensor) -> str:
    """Return the cube layout for an unquantized weight ("legacy" = unchanged)."""
    mode = envs.VLLM_ASCEND_LINEAR_WEIGHT_LAYOUT
    if not mode:
        return "legacy"
    if weight.dim() != 2 or weight.is_meta:
        return "legacy"
    if weight.dtype not in (torch.bfloat16, torch.float16):
        return "legacy"
    if is_310p():
        # 310P already forces FRACTAL_NZ for every supported weight.
        return "legacy"
    n, k = weight.shape
    if n < LAYOUT_MIN_DIM or k < LAYOUT_MIN_DIM:
        return "legacy"
    if n <= NZ_LAYOUT_MIN_DIM and k <= NZ_LAYOUT_MIN_DIM:
        return _select_km_major(n, k, mode)
    return "nz"


def _kn_major_gemm_impl(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    out = torch.matmul(x, weight)
    if bias is not None:
        out = out + bias
    return out


def repack_unquantized_weight(layer: torch.nn.Module) -> torch.Tensor:
    """Repack ``layer.weight`` into the selected layout and record the choice."""
    weight = layer.weight.data
    layout = select_weight_layout(weight)
    n, k = weight.shape if weight.dim() == 2 else (-1, -1)
    if layout == "legacy":
        if hasattr(layer, "_ascend_gemm_weight_layout"):
            del layer._ascend_gemm_weight_layout
        return maybe_trans_nz(weight)
    if layout in ("kn", "kn_nz"):
        # K-major: [K, N], so ``x @ weight`` needs no transposed-B tiling.
        weight = weight.t().contiguous()
        if layout == "kn_nz":
            weight = torch_npu.npu_format_cast(weight, ACL_FORMAT_FRACTAL_NZ)
    else:
        weight = torch_npu.npu_format_cast(weight, ACL_FORMAT_FRACTAL_NZ)
    layer._ascend_gemm_weight_layout = layout
    logger.info_once(
        "unquantized linear weight layout: first shape (n=%d, k=%d) -> %s",
        n,
        k,
        layout,
        scope="global",
    )
    return weight


def unquantized_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.nn.functional.linear(x, weight, bias)


def unquantized_gemm_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


direct_register_custom_op(
    op_name="unquantized_gemm",
    op_func=unquantized_gemm,
    fake_impl=unquantized_gemm_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def unquantized_gemm_kn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """``x @ weight`` for a weight stored K-major ([K, N]); bias is broadcast."""
    return _kn_major_gemm_impl(x, weight, bias)


def unquantized_gemm_kn_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[1]))


direct_register_custom_op(
    op_name="unquantized_gemm_kn",
    op_func=unquantized_gemm_kn,
    fake_impl=unquantized_gemm_kn_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


_GEMM_APPLY_COUNT = 0
_GEMM_APPLY_LOG = 0
_GEMM_APPLY_TRACE = bool(envs.VLLM_ASCEND_DEBUG_GEMM_APPLY)


def _maybe_count_unquantized_gemm() -> None:
    """Debug aid: shows which GEMM calls happen at runtime instead of at capture.

    Enabled by VLLM_ASCEND_DEBUG_GEMM_APPLY=1. A captured decode step never
    reaches ``apply()``, so during load the counter advances only for the
    non-captured prefill path (~1 prefill x 384 GEMMs per second at c32) and
    stands still for pure decode. That is how the "decode is fully captured"
    claim in the commit message was checked.
    """
    global _GEMM_APPLY_COUNT, _GEMM_APPLY_LOG
    _GEMM_APPLY_COUNT += 1
    now = int(time.time())
    if now != _GEMM_APPLY_LOG:
        _GEMM_APPLY_LOG = now
        logger.info("DEBUG_GEMM_APPLY: %d apply() calls so far", _GEMM_APPLY_COUNT)


def _should_keep_nd_for_compatibility_weight(weight: torch.Tensor) -> bool:
    return (
        get_current_hardware_profile().weight_layout_policy is WeightLayoutPolicy.FORCE_NZ
        and weight.ndim >= 2
        and (weight.shape[-1] == 1 or weight.shape[-2] == 1)
    )


def _should_reshape_wo_a_to_3d(prefix: str, dtype: torch.dtype) -> bool:
    """Whether a DSV4 wo_a weight must be reshaped to
    [n_local_groups, hidden_size, o_lora_rank] for npu_transpose_batchmatmul.

    For bf16 wo_a (unquantized), the reshape must happen here regardless of
    whether the model has a global quant config: partially-quantized checkpoints
    (e.g. ModelSlim) keep unquantized FLOAT wo_a alongside a non-None quant
    config, and no quant method's process_weights_after_loading will run for
    those layers. Quantized (fp8/int8) wo_a is unaffected and still handled by
    the quantization path.
    """
    supports_dynamic_mx_quant_fusion = get_current_hardware_profile().supports(
        HardwareCapability.DYNAMIC_MX_QUANT_FUSION
    )
    reshape_bf16_wo_a = "wo_a" in prefix and supports_dynamic_mx_quant_fusion and dtype == torch.bfloat16
    return "wo_a" in prefix and (not supports_dynamic_mx_quant_fusion or reshape_bf16_wo_a)


class AscendUnquantizedLinearMethod(WeightSwitchMixin, UnquantizedLinearMethod):
    """Linear method without quantization"""

    weight_switch_gather_specs = (WeightSwitchGatherSpec("weight", gather_dim=1),)
    weight_switch_output_gather_specs = (WeightSwitchGatherSpec("weight"),)
    supports_weight_switch = True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        keep_nd_weight = _should_keep_nd_for_compatibility_weight(layer.weight.data)
        skip_weight_nz_conversion = getattr(layer, "skip_weight_nz_conversion", False)
        # must use fp32 to avoid accuracy degradation in dsv4.
        if getattr(layer, "precast_fp32_weight", False):
            weight_fp32 = layer.weight.data.to(torch.float32)
            new_fp32 = weight_fp32 if keep_nd_weight or skip_weight_nz_conversion else maybe_trans_nz(weight_fp32)
            # keep the captured graph's weight reference to the updated weight
            # during RL weight updates. vLLM main (#62326) dropped `prefer_copy`
            # and keeps the parameter object by default.
            if vllm_version_is("0.32.0"):
                replace_parameter(layer, "weight_fp32", new_fp32, prefer_copy=True)
            else:
                replace_parameter(layer, "weight_fp32", new_fp32)
        if "conv1d" not in layer.prefix and not skip_weight_nz_conversion:
            # 310P torch_npu rejects FRACTAL_NZ matmul when the weight-side
            # matrix has n=1 or k=1. Keep scalar gates such as Qwen MoE's
            # shared_expert_gate in ND format, leaving non-310P policy intact.
            if not keep_nd_weight:
                layer.weight.data = repack_unquantized_weight(layer)

        # DSV4 wo_a is consumed by npu_transpose_batchmatmul in the 3D layout
        # [n_local_groups, hidden_size, o_lora_rank]. Reshape it here so it
        # applies to load-format=dummy too, where weight_loader never runs.
        if _should_reshape_wo_a_to_3d(layer.prefix, layer.weight.data.dtype) and layer.weight.data.ndim == 2:
            layer.weight.data = (
                layer.weight.data.view(layer.n_local_groups, layer.o_lora_rank, -1).transpose(2, 1).contiguous()
            )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if _GEMM_APPLY_TRACE:
            _maybe_count_unquantized_gemm()
        if getattr(layer, "_ascend_gemm_weight_layout", "legacy") in ("kn", "kn_nz"):
            return torch.ops.vllm.unquantized_gemm_kn(x, layer.weight, bias)
        return torch.ops.vllm.unquantized_gemm(x, layer.weight, bias)


# TODO(realliujiaxu): Remove this class after linear of vllm supports custom comm group
class AscendLinearBase(LinearBase):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        *,
        return_bias: bool = True,
        disable_tp: bool = False,
    ):
        nn.Module.__init__(self)

        # Keep input parameters
        self.input_size = input_size
        self.output_size = output_size
        self.skip_bias_add = skip_bias_add
        if params_dtype is None:
            params_dtype = torch.get_default_dtype()
        self.params_dtype = params_dtype
        self.quant_config = quant_config
        self.prefix = prefix
        if quant_config is None:
            self.quant_method: QuantizeMethodBase | None = AscendUnquantizedLinearMethod()
        else:
            self.quant_method = quant_config.get_quant_method(self, prefix=prefix)
        self.return_bias = return_bias
        self.disable_tp = disable_tp


class AscendQKVParallelLinear(QKVParallelLinear):
    """Linear layers for the attention's QKV transformation.

    Linear layers for the linear transformation of the query, key, and value
    vectors in the attention layer. The weight matrix is concatenated along
    the output dimension. The layer is parallelized along the head dimension.
    When the number of key/value heads is smaller than the number of query
    heads (e.g., multi-query/grouped-query attention), the key/value head may
    be replicated while the query heads are partitioned.
    """

    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int | None = None,
        bias: bool = True,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        *,
        return_bias: bool = True,
        disable_tp: bool = False,
        v_head_size: int | None = None,
    ):
        self.v_head_size = v_head_size if v_head_size is not None else head_size
        self.custom_op, _, tp_size = get_parallel_op(disable_tp, prefix, self, "column")
        # TODO(realliujiaxu): Replace the initialization code below with super().__init__ after
        # linear of vllm supports custom comm group
        self.hidden_size = hidden_size
        self.head_size = head_size
        self.total_num_heads = total_num_heads
        if total_num_kv_heads is None:
            total_num_kv_heads = total_num_heads
        self.total_num_kv_heads = total_num_kv_heads
        # Divide the weight matrix along the last dimension.
        self.num_heads = divide(self.total_num_heads, tp_size)
        if tp_size >= self.total_num_kv_heads:
            self.num_kv_heads = 1
            self.num_kv_head_replicas = divide(tp_size, self.total_num_kv_heads)
        else:
            self.num_kv_heads = divide(self.total_num_kv_heads, tp_size)
            self.num_kv_head_replicas = 1
        input_size = self.hidden_size
        output_size = (self.num_heads + 2 * self.num_kv_heads) * tp_size * self.head_size
        self.output_sizes = [
            self.num_heads * self.head_size * tp_size,  # q_proj
            self.num_kv_heads * self.head_size * tp_size,  # k_proj
            self.num_kv_heads * self.head_size * tp_size,  # v_proj
        ]
        AscendColumnParallelLinear.__init__(
            self,
            input_size=input_size,
            output_size=output_size,
            bias=bias,
            gather_output=False,
            skip_bias_add=skip_bias_add,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=prefix,
            return_bias=return_bias,
            disable_tp=disable_tp,
        )

    def forward(
        self,
        input_,
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        if self.custom_op is not None:
            return self.custom_op.apply(input_)

        return super().forward(input_)


class AscendMergedColumnParallelLinear(MergedColumnParallelLinear):
    """Packed linear layers with column parallelism.

    Similar to ColumnParallelLinear, but the weight matrix is concatenated
    along the output dimension. When the weight matrix is loaded, the
    different partitions are sharded separately.

    Use the MLP tensor parallelism group in the MLP module,
    and the original TP group in other modules.
    """

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        bias: bool = True,
        gather_output: bool = False,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        *,
        return_bias: bool = True,
        disable_tp: bool = False,
    ):
        self.custom_op, self.tp_rank, self.tp_size = get_parallel_op(disable_tp, prefix, self, "column")
        # TODO(realliujiaxu): Replace the initialization code below with super().__init__ after
        # linear of vllm supports custom comm group
        self.output_sizes = output_sizes
        assert all(output_size % self.tp_size == 0 for output_size in output_sizes)
        AscendColumnParallelLinear.__init__(
            self,
            input_size=input_size,
            output_size=sum(output_sizes),
            bias=bias,
            gather_output=gather_output,
            skip_bias_add=skip_bias_add,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=prefix,
            return_bias=return_bias,
            disable_tp=disable_tp,
        )

    def forward(
        self,
        input_,
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        if self.custom_op is not None:
            return self.custom_op.apply(input_)

        return super().forward(input_)


class AscendRowParallelLinear(RowParallelLinear):
    """Linear layer with row parallelism.
    Use the MLP tensor parallelism group in the MLP module,
    and the original TP group in other modules.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = True,
        input_is_parallel: bool = True,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        out_dtype: torch.dtype | None = None,
        reduce_results: bool = True,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        *,
        return_bias: bool = True,
        disable_tp: bool = False,
    ):
        self.custom_op, self.tp_rank, self.tp_size = get_parallel_op(disable_tp, prefix, self, "row")
        # TODO(realliujiaxu): Replace the initialization code below with super().__init__ after
        # linear of vllm supports custom comm group
        # Divide the weight matrix along the first dimension.
        self.input_size_per_partition = divide(input_size, self.tp_size)
        self.output_size_per_partition = output_size
        self.output_partition_sizes = [output_size]
        self.out_dtype = out_dtype

        AscendLinearBase.__init__(
            self,
            input_size,
            output_size,
            skip_bias_add,
            params_dtype,
            quant_config,
            prefix,
            return_bias=return_bias,
            disable_tp=disable_tp,
        )

        self.input_is_parallel = input_is_parallel
        self.reduce_results = reduce_results

        assert self.quant_method is not None
        self.quant_method.create_weights(
            layer=self,
            input_size_per_partition=self.input_size_per_partition,
            output_partition_sizes=self.output_partition_sizes,
            input_size=self.input_size,
            output_size=self.output_size,
            params_dtype=self.params_dtype,
            weight_loader=(
                self.weight_loader_v2
                if self.quant_method.__class__.__name__ in WEIGHT_LOADER_V2_SUPPORTED
                else self.weight_loader
            ),
        )
        if not reduce_results and (bias and not skip_bias_add):
            raise ValueError("When not reduce the results, adding bias to the results can lead to incorrect results")

        if bias:
            self.bias = Parameter(torch.empty(self.output_size, dtype=params_dtype))
            set_weight_attrs(
                self.bias,
                {
                    "output_dim": 0,
                    "weight_loader": self.weight_loader,
                },
            )
        else:
            self.register_parameter("bias", None)

        if self.custom_op is not None:
            self.custom_op.update_attrs()

    def forward(
        self,
        input_,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        if self.custom_op is not None:
            return self.custom_op.apply(input_)

        return super().forward(input_)


class AscendColumnParallelLinear(ColumnParallelLinear):
    """Linear layer with column parallelism.

    Use the MLP tensor parallelism group in the MLP module,
    and the original TP group in other modules.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = True,
        gather_output: bool = False,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        output_sizes: list[int] | None = None,
        prefix: str = "",
        *,
        return_bias: bool = True,
        disable_tp: bool = False,
    ):
        #
        self.custom_op, self.tp_rank, self.tp_size = get_parallel_op(disable_tp, prefix, self, "column")
        # TODO(realliujiaxu): Replace the initialization code below with super().__init__ after
        # linear of vllm supports custom comm group
        self.input_size_per_partition = input_size
        self.output_size_per_partition = divide(output_size, self.tp_size)
        self.output_partition_sizes = [self.output_size_per_partition]
        # If QKV or MergedColumn, use output size of each partition.
        if hasattr(self, "output_sizes"):
            self.output_partition_sizes = [divide(output_size, self.tp_size) for output_size in self.output_sizes]

        AscendLinearBase.__init__(
            self,
            input_size,
            output_size,
            skip_bias_add,
            params_dtype,
            quant_config,
            prefix,
            return_bias=return_bias,
            disable_tp=disable_tp,
        )

        self.gather_output = gather_output

        if output_sizes is None:
            output_sizes = [output_size]

        assert self.quant_method is not None
        self.quant_method.create_weights(
            layer=self,
            input_size_per_partition=self.input_size_per_partition,
            output_partition_sizes=self.output_partition_sizes,
            input_size=self.input_size,
            output_size=self.output_size,
            params_dtype=self.params_dtype,
            weight_loader=(
                self.weight_loader_v2
                if self.quant_method.__class__.__name__ in WEIGHT_LOADER_V2_SUPPORTED
                else self.weight_loader
            ),
        )
        if bias:
            self.bias = Parameter(torch.empty(self.output_size_per_partition, dtype=params_dtype))
            set_weight_attrs(
                self.bias,
                {
                    "output_dim": 0,
                    "weight_loader": self.weight_loader,
                },
            )
        else:
            self.register_parameter("bias", None)

        if self.custom_op is not None:
            self.custom_op.update_attrs()
        self.prefix = prefix
        if "wo_a" in prefix:
            hf_config = get_current_vllm_config().model_config.hf_text_config
            self.n_local_groups = getattr(hf_config, "o_groups", 0) // self.tp_size
            self.o_lora_rank = getattr(hf_config, "o_lora_rank", 0)

    def forward(
        self,
        input_,
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        if self.custom_op is not None:
            return self.custom_op.apply(input_)

        return super().forward(input_)

    def weight_loader(self, param: Parameter, loaded_weight: torch.Tensor):
        if _should_reshape_wo_a_to_3d(self.prefix, loaded_weight.dtype):
            if self.weight.ndim == 2:
                # Keep the raw 2D layout here. The 2D -> 3D reshape happens in
                # process_weights_after_loading so it also runs for
                # load-format=dummy, where weight_loader is never called.
                super().weight_loader(param, loaded_weight)
            else:
                # In RL update flows, wo_a can be loaded again after being
                # transformed into [n_local_groups, hidden_size, o_lora_rank].
                shard_size = self.n_local_groups * self.o_lora_rank
                start_idx = self.tp_rank * shard_size
                if loaded_weight.shape[0] != shard_size:
                    loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)
                loaded_weight = (
                    loaded_weight.view(
                        self.n_local_groups,
                        self.o_lora_rank,
                        -1,
                    )
                    .transpose(2, 1)
                    .contiguous()
                )

                if loaded_weight.shape != self.weight.shape:
                    raise ValueError(
                        f"Unexpected wo_a weight shape {tuple(loaded_weight.shape)}, "
                        f"expected {tuple(self.weight.shape)}"
                    )
                self.weight.data.copy_(loaded_weight)
        else:
            super().weight_loader(param, loaded_weight)


class AscendReplicatedLinear(ReplicatedLinear):
    """Ascend Replicated linear layer.

    Args:
        input_size: input dimension of the linear layer.
        output_size: output dimension of the linear layer.
        bias: If true, add bias.
        skip_bias_add: If true, skip adding bias but instead return it.
        params_dtype: Data type for the parameters.
        quant_config: Quantization configure.
        prefix: The name of the layer in the state dict, including all parents
                        (e.g. model.layers.0.qkv_proj)
        return_bias: If true, return bias together with outputs in forward pass.
        disable_tp: Take no effect for replicated linear layers.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = True,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        *,
        return_bias: bool = True,
        disable_tp: bool = False,
    ):
        self.custom_op, self.tp_rank, self.tp_size = get_replicated_op(disable_tp, prefix, self)
        # If MergedReplicatedLinear, use output size of each partition.
        if hasattr(self, "output_sizes"):
            self.output_partition_sizes = self.output_sizes
        else:
            self.output_partition_sizes = [output_size]

        AscendLinearBase.__init__(
            self,
            input_size,
            output_size,
            skip_bias_add,
            params_dtype,
            quant_config,
            prefix=prefix,
            return_bias=return_bias,
            disable_tp=disable_tp,
        )

        # All the linear layer supports quant method.
        assert self.quant_method is not None
        self.quant_method.create_weights(
            self,
            self.input_size,
            [self.output_size],
            self.input_size,
            self.output_size,
            self.params_dtype,
            weight_loader=self.weight_loader,
        )

        if bias:
            self.bias = Parameter(torch.empty(self.output_size, dtype=self.params_dtype))
            set_weight_attrs(
                self.bias,
                {
                    "output_dim": 0,
                    "weight_loader": self.weight_loader,
                },
            )
        else:
            self.register_parameter("bias", None)

        if self.custom_op is not None:
            self.custom_op.update_attrs()

    def forward(
        self,
        input_,
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        if self.custom_op is not None:
            return self.custom_op.apply(input_)

        return super().forward(input_)
