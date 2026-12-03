# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/aclgraph_utils.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import replace
from itertools import groupby
from typing import Any

import torch
import torch.nn as nn
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.logger import logger
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, ModelCudaGraphManager
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.ubatch_utils import UBatchRunner
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend import rwkv7_prefill_graph
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.compilation.acl_graph import (
    set_graph_params,
    update_full_graph_params,
)
from vllm_ascend.compilation.breakable_aclgraph import BreakableACLGraphWrapper
from vllm_ascend.compilation.updatable_graph import (
    ContextSource,
    UpdatableGraph,
)
from vllm_ascend.utils import use_updatable_graph
from vllm_ascend.worker.v2.utils import communicator_switch


def collect_sorted_captured_token_sizes(capture_descs: dict) -> list[int]:
    """Collect the actual per-graph token counts that will be captured.

    With speculative decoding under FULL_DECODE_ONLY, each raw
    ``cudagraph_capture_size`` is rounded up to a multiple of
    ``decode_query_len`` (see ``CudaGraphManager._init_candidates``), so the
    real graph sizes differ from ``compilation_config.cudagraph_capture_sizes``.
    The attention backend keys its per-size graph params (events/handles/...)
    by these rounded token counts, so they must be derived from the actual
    capture descriptors, not the raw config sizes.
    """
    return sorted({desc.num_tokens for descs in capture_descs.values() for desc in descs})


def _get_graph_update_backend(
    attn_groups: list[list[AttentionGroup]],
) -> type[AttentionBackend] | None:
    for groups in attn_groups:
        for group in groups:
            backend = group.backend
            try:
                impl_cls = backend.get_impl_cls()
            except NotImplementedError:
                # Metadata-only backends such as GDN have no attention impl.
                continue
            if impl_cls is not None:
                return backend
    if attn_groups and all(isinstance(group.kv_cache_spec, MambaSpec) for groups in attn_groups for group in groups):
        return None
    raise RuntimeError("No executable attention backend is available for full-graph parameter updates.")


class ModelAclGraphManager(ModelCudaGraphManager):
    """ACL Model Cuda Graph Manager for Ascend NPUs."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        cudagraph_mode: CUDAGraphMode,
        decode_query_len: int,
        model_runner: Any,
        lora_capture_cases: list[int] | None = None,
        varlen_decode: bool = False,
        ubatch_runner: UBatchRunner | None = None,
    ):
        # vLLM main (#51700) passes the microbatch runner into the graph
        # manager.
        super().__init__(
            vllm_config,
            device,
            cudagraph_mode,
            decode_query_len,
            lora_capture_cases=lora_capture_cases,
            varlen_decode=varlen_decode,
            ubatch_runner=ubatch_runner,
        )
        self.breakable_cg_runner: BreakableACLGraphWrapper | None = None
        self.model_runner = model_runner
        self.update_stream = self.model_runner.update_stream
        self.capture_sizes = collect_sorted_captured_token_sizes(self._capture_descs)
        if super().needs_capture():
            set_graph_params(self.capture_sizes)

    @staticmethod
    def _rwkv7_prefill_graph_enabled(vllm_config: VllmConfig) -> bool:
        """Whether this model captures single-request prefill as a graph."""
        if not rwkv7_prefill_graph.enabled():
            return False
        model_config = vllm_config.model_config
        if model_config is None:
            return False
        if "RWKV7ForCausalLM" not in (model_config.architectures or []):
            return False
        cudagraph_mode = vllm_config.compilation_config.cudagraph_mode
        return cudagraph_mode is not None and cudagraph_mode.has_piecewise_cudagraphs()

    def _init_candidates(self) -> None:
        """Capture piecewise graphs from a single-request *prefill* dummy.

        Upstream captures every piecewise graph from a decode-shaped dummy:
        ``prepare_inputs_to_capture`` passes ``max_query_len=None``, so
        ``InputBatch.make_dummy`` spreads one token over each request. Replaying
        such a graph for a prefill would run the decode algorithm that was live
        at capture, so the RWKV7 block (which is opaque and therefore frozen)
        must be captured from the shape it is later replayed with. One request
        holding the whole bucket does that; ``dispatch`` then only hands it a
        genuine single-request prefill and everything else keeps the eager
        block.
        """
        # Called from CudaGraphManager.__init__, before this subclass is set up.
        self._rwkv7_prefill_graph = self._rwkv7_prefill_graph_enabled(self.vllm_config)
        super()._init_candidates()
        if not self._rwkv7_prefill_graph:
            return
        prefill_descs = self._capture_descs.get(CUDAGraphMode.PIECEWISE)
        if not prefill_descs:
            return
        # Only the dedicated prefill buckets are worth capturing: a graph built
        # from a single-request prefill dummy can serve nothing else, and each
        # one costs a static-kernel compilation at startup.
        buckets = set(rwkv7_prefill_graph.prefill_sizes())
        prefill_descs = [desc for desc in prefill_descs if desc.num_tokens in buckets]
        if not prefill_descs:
            return
        self._capture_descs[CUDAGraphMode.PIECEWISE] = prefill_descs
        # ``max_query_len`` stays None: the runner dispatches a prefill batch
        # with ``max_query_len=None`` on purpose (a varlen decode graph must not
        # admit a short prefill), and ``_is_compatible`` rejects a descriptor
        # that constrains it. The prefill-shaped capture dummy is set up in
        # ``capture`` instead.
        #
        # ``num_reqs`` stays None so the runner keeps the real request count
        # (and therefore its block-table rows) at replay; the row width the
        # graph bakes in is applied to the capture-only descriptors in
        # ``capture`` and to the metadata in ``_apply_stable_prefill_plan``.
        self._rebuild_candidates()

    def _rebuild_candidates(self) -> None:
        """Rebuild the priority-ordered candidate lists after a desc rewrite.

        Mirrors the tail of ``CudaGraphManager._init_candidates``: for every
        token count, the candidate list holds the captured graphs that can
        serve it, smallest first.
        """
        candidates: dict[tuple[int, int], list[BatchExecutionDescriptor]] = {}
        for mode in (CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE):
            mode_descs = tuple(reversed(self._capture_descs.get(mode, [])))
            for num_active_loras in self.lora_capture_cases:
                lora_descs = [desc for desc in mode_descs if desc.num_active_loras == num_active_loras]
                current_range_start = 0
                for num_tokens, group in groupby(lora_descs, lambda desc: desc.num_tokens):
                    matching = list(group)
                    for candidate_tokens in range(current_range_start, num_tokens + 1):
                        candidates.setdefault((candidate_tokens, num_active_loras), []).extend(matching)
                    current_range_start = num_tokens + 1
        self._candidates = candidates

    def dispatch(
        self,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None,
        num_active_loras: int = 0,
        max_query_len: int | None = None,
        num_ubatches: int = 1,
    ) -> BatchExecutionDescriptor:
        desc = super().dispatch(
            num_reqs,
            num_tokens,
            uniform_token_count,
            num_active_loras,
            max_query_len,
            num_ubatches,
        )
        if getattr(self, "_rwkv7_prefill_graph", False):
            rwkv7_prefill_graph.debug(
                f"dispatch-{desc.cg_mode.name}-{desc.num_tokens}",
                "rwkv7 prefill dispatch: num_reqs=%s num_tokens=%s uniform=%s max_query_len=%s -> %s/%s",
                num_reqs,
                num_tokens,
                uniform_token_count,
                max_query_len,
                desc.cg_mode.name,
                desc.num_tokens,
            )
        if getattr(self, "_rwkv7_prefill_graph", False) and desc.cg_mode == CUDAGraphMode.PIECEWISE:
            rows = rwkv7_prefill_graph.rows_for_bucket(desc.num_tokens, self.max_num_reqs)
            # The captured graph replays the block's *prefill* branch over
            # ``rows`` fixed metadata rows, so the batch must be a pure
            # prefill that fits them. Exact-size batches additionally need one
            # token of padding: the zero-length padded request rows index the
            # token axis at the batch end, which only stays inside the captured
            # token buffer while the batch is shorter than the bucket.
            token_padding = num_tokens < desc.num_tokens
            downgrade = (
                uniform_token_count is not None
                or not rwkv7_prefill_graph.pure_prefill()
                or num_reqs > rows
                or not (token_padding or num_reqs == rows)
            )
            if downgrade and (
                not token_padding
                and uniform_token_count is None
                and rwkv7_prefill_graph.pure_prefill()
            ):
                # The batch exactly fills its bucket, so the captured graph has
                # no padded row to absorb the zero-length metadata rows and the
                # gate above refuses it. Step up to the next captured bucket: the
                # batch is then genuinely shorter than the graph it replays, which
                # is the case the gate accepts. Without this an exact-size prefill
                # falls back to the eager block, measured at 187 ms for the same
                # shape a graph replays in about 10 ms.
                for wider in self.capture_sizes:
                    if wider <= num_tokens:
                        continue
                    wider_desc = super().dispatch(
                        num_reqs,
                        wider,
                        uniform_token_count,
                        num_active_loras,
                        max_query_len,
                        num_ubatches,
                    )
                    if wider_desc.cg_mode != CUDAGraphMode.PIECEWISE:
                        continue
                    wider_rows = rwkv7_prefill_graph.rows_for_bucket(
                        wider_desc.num_tokens, self.max_num_reqs
                    )
                    if num_reqs <= wider_rows and num_tokens < wider_desc.num_tokens:
                        rwkv7_prefill_graph.debug(
                            "dispatch-widen",
                            "rwkv7 prefill dispatch: exact-size batch widened "
                            "%s -> %s/%s (num_reqs=%s rows=%s)",
                            num_tokens,
                            wider_desc.cg_mode.name,
                            wider_desc.num_tokens,
                            num_reqs,
                            wider_rows,
                        )
                        return wider_desc
                    break
            if downgrade:
                rwkv7_prefill_graph.debug(
                    "dispatch-downgrade",
                    "rwkv7 prefill dispatch: downgrading %s/%s to eager "
                    "(num_reqs=%s rows=%s uniform=%s pure=%s padded=%s)",
                    desc.cg_mode.name,
                    desc.num_tokens,
                    num_reqs,
                    rows,
                    uniform_token_count,
                    rwkv7_prefill_graph.pure_prefill(),
                    token_padding,
                )
                return BatchExecutionDescriptor(
                    cg_mode=CUDAGraphMode.NONE,
                    num_tokens=num_tokens,
                    num_reqs=num_reqs,
                    num_active_loras=num_active_loras,
                    num_ubatches=num_ubatches,
                )
        return desc

    def init_breakable_cg_runner(self, model: nn.Module) -> None:
        if self.breakable_cg_runner is None:
            self.breakable_cg_runner = BreakableACLGraphWrapper(model, self.vllm_config)

    def run_fullgraph(self, desc: BatchExecutionDescriptor) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Override run_fullgraph to update full graph params in run_fullgraph."""
        num_tokens = desc.num_tokens
        assert self.update_stream is not None
        with set_current_vllm_config(self.vllm_config):
            attn_backend = _get_graph_update_backend(self.model_runner.attn_groups)
        if attn_backend is None:
            return super().run_fullgraph(desc)
        attn_metadata = self.model_runner.model_state.attn_metadata

        metadata = getattr(self.model_runner.model_state, "device_metadata", None)
        try:
            prepare_engram = getattr(self.model_runner.model_state, "prepare_engram", None)
            if prepare_engram is not None:
                # Match FULL replay's DP padding before lookup consumes it.
                with (
                    set_current_vllm_config(self.vllm_config),
                    set_forward_context(
                        attn_metadata,
                        self.vllm_config,
                        num_tokens=num_tokens,
                        cudagraph_runtime_mode=desc.cg_mode,
                        num_tokens_across_dp=torch.full([self.model_runner.dp_size], num_tokens),
                        batch_descriptor=None,
                        slot_mapping=None,
                    ),
                ):
                    prepare_engram()
            if use_updatable_graph(attn_backend):
                return self._updatable_graph_replay(desc, attn_metadata)
            else:
                # This will be removed once the refactoring is fully complete.
                return self._graph_relay(attn_backend, desc, num_tokens, attn_metadata)
        finally:
            if metadata is not None:
                metadata.finish_replay()

    def _graph_relay(self, attn_backend, desc, num_tokens, attn_metadata):
        self.update_stream.wait_stream(torch.npu.current_stream())
        ret = super().run_fullgraph(desc)

        # refer to vllm.v1.worker.gpu.dp_utils.sync_cudagraph_and_dp_padding to
        # calculate num_tokens_across_dp.
        num_tokens_across_dp = torch.full([self.model_runner.dp_size], num_tokens)
        # sfa_v1.py:AscendSFABackend.get_impl_cls reaches
        # sfa_cp.py:resolve_sfa_impl, whose SFA CP selector reads the current
        # ModelConfig. Publish the target config because set_forward_context()
        # does not update it.
        # TODO: Remove this explicit current-config scope once ACL graph replay
        # passes VllmConfig directly through the graph-update interfaces.
        with (
            set_current_vllm_config(self.vllm_config),
            set_forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=num_tokens,
                cudagraph_runtime_mode=desc.cg_mode,
                num_tokens_across_dp=num_tokens_across_dp,
                batch_descriptor=None,  # Full graph model don't need batch_descriptor
                slot_mapping=None,
            ),
        ):
            forward_context = get_forward_context()
            update_full_graph_params(
                # FIXME(Ronald1995): support hybrid attn backend
                attn_backend,
                self.update_stream,
                forward_context,
                num_tokens,
                self.vllm_config,
                self.model_runner.speculative_config,
            )
        logger.info_once("ACL graph replay is active for the V2 target model (logged once).")
        return ret

    def _updatable_graph_replay(self, desc, attn_metadata):
        graph = self.graphs[desc]
        assert isinstance(graph, UpdatableGraph)
        resolved_tasks = graph.resolve_tasks(ContextSource(attn_metadata))
        self.update_stream.wait_stream(torch.npu.current_stream())
        ret = super().run_fullgraph(desc)
        graph.update(self.update_stream, resolved_tasks)
        return ret

    def capture(
        self,
        model: nn.Module,
        model_state: ModelState,
        input_buffers: InputBuffers,
        intermediate_tensors: IntermediateTensors | None,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        has_lora: bool = False,
        use_aux_hidden_state_outputs: bool = False,
        lora_capture_hook: Callable[[int, int, int], None] | None = None,
        progress_bar_desc: str = "Capturing CUDA graphs",
        # vLLM #53869 supplies PCP slot mappings during graph capture.
        pcp_manager: Any = None,
    ) -> None:
        """Capture CUDA graphs for model forward pass."""
        metadata = getattr(model_state, "device_metadata", None)
        model = ModelWithContext(model, device_metadata=metadata)
        # A piecewise graph must be captured with the batch shape it replays:
        # one request holding the whole bucket. ``prepare_inputs_to_capture``
        # derives the dummy from ``desc.max_query_len``, which stays unset so
        # that dispatch keeps accepting a prefill batch, so substitute the
        # capture-only descriptors for the duration of the capture.
        prefill_graph = getattr(self, "_rwkv7_prefill_graph", False)
        original_descs = self._capture_descs.get(CUDAGraphMode.PIECEWISE)
        if prefill_graph and original_descs:
            self._capture_descs[CUDAGraphMode.PIECEWISE] = [
                replace(
                    desc,
                    num_reqs=rwkv7_prefill_graph.rows_for_bucket(desc.num_tokens, self.max_num_reqs),
                    max_query_len=desc.num_tokens,
                )
                for desc in original_descs
            ]
        try:
            with communicator_switch():
                return super().capture(
                    model,
                    model_state,
                    input_buffers,
                    intermediate_tensors,
                    block_tables,
                    attn_groups,
                    kv_cache_config,
                    pcp_manager=pcp_manager,
                    has_lora=has_lora,
                    use_aux_hidden_state_outputs=use_aux_hidden_state_outputs,
                    lora_capture_hook=lora_capture_hook,
                    progress_bar_desc=progress_bar_desc,
                )
        finally:
            if prefill_graph and original_descs:
                self._capture_descs[CUDAGraphMode.PIECEWISE] = original_descs
            # Input preparation can fail before ModelWithContext.forward runs.
            if metadata is not None:
                metadata.finish()


class ModelWithContext(nn.Module):
    """Define a wrapper model to inject forward context.
    so we can inherit vllm's CudaGraphManager._capture_full_graph.
    """

    def __init__(self, original_model, is_draft_model=False, is_draft_model_prefill=False, device_metadata=None):
        super().__init__()
        self.original_model = original_model
        self.is_draft_model = is_draft_model
        self.is_draft_model_prefill = is_draft_model_prefill
        self.device_metadata = device_metadata

    def forward(self, *args, **kwargs):
        forward_context = get_forward_context()
        # In warmup phase, capturing=False by default.
        # when capturing, we need to set capturing=True in forward context.
        _EXTRA_CTX.capturing = (
            torch.npu.is_current_stream_capturing()
            and forward_context.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
        )
        if self.is_draft_model:
            _EXTRA_CTX.is_draft_model = True
        if self.is_draft_model_prefill:
            _EXTRA_CTX.is_draft_model_prefill = True

        try:
            if self.device_metadata is not None:
                self.device_metadata.begin_forward()
            return self.original_model(*args, **kwargs)
        finally:
            # Warmup and actual capture receive separate prepare_attn calls.
            # Retire each submission, including unused producers, after its
            # consumers; do not wait for metadata at graph entry.
            if self.device_metadata is not None:
                self.device_metadata.finish()

    def get_original_model(self):
        return self.original_model

    def compute_logits(self, hidden_states: torch.Tensor):
        # draft model has `compute_logits`, which is not in ModelWithContext
        return self.original_model.compute_logits(hidden_states)

    def compute_draft_logits(self, hidden_states: torch.Tensor):
        return self.original_model.compute_draft_logits(hidden_states)

    def markov_embed(self, token_ids: torch.Tensor):
        return self.original_model.markov_embed(token_ids)

    def markov_bias(self, markov_embed: torch.Tensor):
        return self.original_model.markov_bias(markov_embed)

    def map_draft_to_target(self, draft_ids: torch.Tensor):
        return self.original_model.map_draft_to_target(draft_ids)

    def embed_input_ids(self, *args, **kwargs):
        return self.original_model.embed_input_ids(*args, **kwargs)

    def compute_confidence(self, head_hidden: torch.Tensor, markov_embed: torch.Tensor):
        return self.original_model.compute_confidence(head_hidden, markov_embed)

    def __getattr__(self, name: str):
        # vLLM #57632 moved the draft context-K/V precompute into the
        # capture path, which reaches model methods through this wrapper.
        try:
            return super().__getattr__(name)
        except AttributeError:
            original_model = self._modules.get("original_model")
            if original_model is None:
                raise
            return getattr(original_model, name)


@contextmanager
def model_capture_wrapper(speculator, is_draft_model_prefill):
    """Context manager to override speculator's model for speculator capturing."""
    try:
        speculator.model = ModelWithContext(speculator.model, True, is_draft_model_prefill)
        yield
    finally:
        speculator.model = speculator.model.get_original_model()
