# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Contributors to the vLLM Ascend project
"""Unit tests for the RWKV7 single-request prefill graph policy.

The captured graph replays the block's prefill branch over a fixed number of
request rows and reads the batch metadata at the addresses that were live at
capture. These tests pin the two pieces that make that safe: the bucket/row
policy, and the metadata plan that pads the real requests with reserved rows.
"""

import pytest
import torch


def _policy():
    from vllm_ascend import rwkv7_prefill_graph

    return rwkv7_prefill_graph


def _plan():
    pytest.importorskip("triton")
    from vllm_ascend.patch.worker import patch_rwkv7

    return patch_rwkv7._apply_stable_prefill_plan, patch_rwkv7.PADDING_SLOT_ID


def test_enabled_by_default_and_can_be_disabled(monkeypatch):
    policy = _policy()
    monkeypatch.delenv("VLLM_ASCEND_RWKV7_PREFILL_CUDAGRAPH", raising=False)
    assert policy.enabled()
    monkeypatch.setenv("VLLM_ASCEND_RWKV7_PREFILL_CUDAGRAPH", "0")
    assert not policy.enabled()


def test_prefill_sizes_default_and_override(monkeypatch):
    policy = _policy()
    monkeypatch.delenv("VLLM_ASCEND_RWKV7_PREFILL_SIZES", raising=False)
    assert policy.prefill_sizes() == policy.DEFAULT_PREFILL_SIZES
    monkeypatch.setenv("VLLM_ASCEND_RWKV7_PREFILL_SIZES", "1024, 64,64,-8")
    assert policy.prefill_sizes() == (64, 1024)


@pytest.mark.parametrize(
    ("bucket", "max_reqs", "expected"),
    [(1, 128, 1), (2, 128, 1), (64, 128, 32), (128, 128, 64), (256, 128, 128), (8192, 128, 128), (256, 8, 8)],
)
def test_rows_for_bucket_keeps_two_tokens_per_dummy_request(bucket, max_reqs, expected):
    # A one-token dummy request is classified as a decode row, so the row count
    # may never exceed half the bucket; the remaining bound is the engine's own
    # concurrency (`max_reqs`). A tighter cap would make wide waves fall back to
    # the eager block for the whole step, which measured far more expensive.
    assert _policy().rows_for_bucket(bucket, max_reqs) == expected


class _FakeBuilder:
    def __init__(self, rows: int) -> None:
        self._rwkv7_pf_state_indices = torch.zeros(rows, dtype=torch.int32)
        self._rwkv7_pf_slot_ids = torch.zeros(rows, dtype=torch.long)
        self._rwkv7_pf_all_slot_ids = torch.zeros(2 * rows, dtype=torch.long)
        self._rwkv7_pf_ckpt_positions = torch.zeros(rows, dtype=torch.long)
        self._rwkv7_pf_ckpt_offsets = torch.zeros(rows + 1, dtype=torch.long)
        self._rwkv7_pf_ckpt_arange = torch.arange(rows + 1, dtype=torch.long)
        self._rwkv7_pf_ckpt_abs_positions = torch.zeros(rows, dtype=torch.long)
        self._rwkv7_pf_has_initial_state = torch.zeros(rows, dtype=torch.bool)


class _Checkpoint:
    def __init__(self, offsets, slots) -> None:
        self.checkpoint_offsets = torch.tensor(offsets, dtype=torch.int32)
        self.state_indices = torch.tensor(slots, dtype=torch.int32)


class _Metadata:
    def __init__(self, real_rows: int, slots, checkpoint) -> None:
        self.num_prefills = real_rows
        self.num_decodes = 0
        self.num_prefill_tokens = 32
        self.state_indices_tensor = torch.tensor(slots, dtype=torch.int32)
        self.checkpoint = checkpoint


class _Common:
    def __init__(self, query_start_loc, seq_lens) -> None:
        # The runner writes the token tail into the whole persistent buffer, so
        # the padded rows are zero-length requests.
        self.query_start_loc = torch.tensor(query_start_loc, dtype=torch.int32)
        self.seq_lens = torch.tensor(seq_lens, dtype=torch.int32)


def test_plan_pads_request_rows_with_reserved_slots(monkeypatch):
    apply_plan, padding_slot = _plan()
    policy = _policy()
    monkeypatch.setattr(policy, "active_rows", lambda: 4)
    builder = _FakeBuilder(rows=8)
    metadata = _Metadata(
        real_rows=2,
        slots=[11, 12],
        checkpoint=_Checkpoint(offsets=[3, 0], slots=[21, 0]),
    )
    # Request 0 has prior context, request 1 starts from scratch.
    common = _Common(query_start_loc=[0, 5, 8, 8, 8, 8, 8], seq_lens=[9, 3])

    apply_plan(builder, metadata, common)

    # Real rows keep their slot, padded rows carry the reserved id.
    assert metadata.state_indices_tensor.tolist() == [11, 12, padding_slot, padding_slot]
    positions, offsets, absolute, all_slots, prefill_slots, qsl, has_initial = metadata.prefill_checkpoint
    assert positions.tolist() == [2, 2, 0, 0]
    assert offsets.tolist() == [0, 1, 2, 3, 4]
    # Row 0 exports its reserved checkpoint (its third token); row 1 has none
    # and falls back to its own last token, which is exported nowhere, so the
    # row count stays fixed at one per request row.
    assert all_slots.tolist() == [21, padding_slot, padding_slot, padding_slot, 11, 12, padding_slot, padding_slot]
    assert prefill_slots.tolist() == [11, 12, padding_slot, padding_slot]
    assert absolute.tolist() == [2, 7, 0, 0]
    assert qsl.tolist() == [0, 5, 8, 8, 8]
    assert has_initial.tolist() == [True, False, False, False]


def test_plan_keeps_the_eager_shape_without_a_captured_graph(monkeypatch):
    apply_plan, _ = _plan()
    monkeypatch.setattr(_policy(), "active_rows", lambda: None)
    builder = _FakeBuilder(rows=8)
    metadata = _Metadata(real_rows=2, slots=[11, 12], checkpoint=None)
    common = _Common(query_start_loc=[0, 5, 8], seq_lens=[5, 3])

    apply_plan(builder, metadata, common)

    assert metadata.state_indices_tensor.tolist() == [11, 12]
    positions, offsets, _, all_slots, prefill_slots, qsl, has_initial = metadata.prefill_checkpoint
    assert positions.tolist() == [4, 2]
    assert offsets.tolist() == [0, 1, 2]
    # No request reserved a checkpoint, so every stand-in row is exported nowhere.
    assert all_slots.tolist() == [-1, -1, 11, 12]
    assert prefill_slots.tolist() == [11, 12]
    assert qsl.tolist() == [0, 5, 8]
    assert has_initial.tolist() == [False, False]


def test_plan_declines_a_mixed_batch_for_the_eager_block(monkeypatch):
    apply_plan, _ = _plan()
    monkeypatch.setattr(_policy(), "active_rows", lambda: None)
    builder = _FakeBuilder(rows=8)
    metadata = _Metadata(real_rows=1, slots=[11], checkpoint=None)
    metadata.num_decodes = 1
    common = _Common(query_start_loc=[0, 1, 5], seq_lens=[5])

    apply_plan(builder, metadata, common)

    # The eager block handles the decode section itself and only routes the
    # tail rows through this plan, so a mixed batch must keep it untouched.
    assert metadata.state_indices_tensor.tolist() == [11]
    assert not hasattr(metadata, "prefill_checkpoint")


def test_plan_flattens_a_mixed_batch_for_the_captured_graph(monkeypatch):
    apply_plan, padding_slot = _plan()
    monkeypatch.setattr(_policy(), "active_rows", lambda: 4)
    builder = _FakeBuilder(rows=8)
    # Decodes first, then prefills: the order the runner hands to the model.
    metadata = _Metadata(real_rows=1, slots=[7, 11], checkpoint=_Checkpoint(offsets=[0, 2], slots=[0, 21]))
    metadata.num_decodes = 1
    common = _Common(query_start_loc=[0, 1, 4, 4, 4], seq_lens=[9, 3])

    apply_plan(builder, metadata, common)

    # The captured graph treats every row as one sequence, so the decode row
    # keeps its slot and prior state instead of being split out.
    assert metadata.state_indices_tensor.tolist() == [7, 11, padding_slot, padding_slot]
    _, offsets, _, all_slots, _, qsl, has_initial = metadata.prefill_checkpoint
    assert offsets.tolist() == [0, 1, 2, 3, 4]
    assert all_slots.tolist() == [padding_slot, 21, padding_slot, padding_slot, 7, 11, padding_slot, padding_slot]
    assert qsl.tolist() == [0, 1, 4, 4, 4]
    assert has_initial.tolist() == [True, False, False, False]
