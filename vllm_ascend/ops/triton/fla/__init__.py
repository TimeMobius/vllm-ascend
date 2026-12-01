# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Flash Linear Attention (FLA) operations for Ascend NPU.

This module provides Triton kernels for FLA operations adapted for Ascend NPUs,
including chunk, recurrent, and gating operations.
"""

from vllm_ascend.ops.triton.fla.fused_recurrent_rwkv7 import (
    fused_recurrent_rwkv7,
)
from vllm_ascend.ops.triton.fla.fused_recurrent_rwkv7_ref import (
    rwkv7_recurrent_reference_with_checkpoints,
)
from vllm_ascend.ops.triton.fla.rwkv7_epilogue import (
    rwkv7_lnx_rkvres_xg,
    rwkv7_lnx_rkvres_xg_reference,
    rwkv7_lnx_rkvres_xg_with_corr,
)
from vllm_ascend.ops.triton.fla.rwkv7_kk_pre import (
    rwkv7_kk_pre,
    rwkv7_kk_pre_reference,
)
from vllm_ascend.ops.triton.fla.rwkv7_kk_recurrent import (
    rwkv7_kk_recurrent_fused,
    rwkv7_kk_recurrent_matches_kk_pre,
)
from vllm_ascend.ops.triton.fla.rwkv7_mix6 import (
    rwkv7_mix6,
    rwkv7_mix6_reference,
)
from vllm_ascend.ops.triton.fla.rwkv7_postproj import (
    rwkv7_cast4,
    rwkv7_cast4_reference,
    rwkv7_gates,
    rwkv7_gates_reference,
    rwkv7_sqrelu,
    rwkv7_sqrelu_reference,
)
