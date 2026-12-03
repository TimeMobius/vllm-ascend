# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Contributors to the vLLM Ascend project
"""Policy for RWKV7 single-request prefill ACL-graph replay.

``vllm::rwkv7_block_forward`` is one opaque custom op that picks the decode or
the prefill algorithm from host-side attention metadata, so a captured graph
replays whichever branch was live at capture.  With the op registered as a
piecewise *splitting* op it is never captured at all: every prefill step runs
the whole RWKV7 block eagerly between the captured glue pieces, which is a flat
~200 ms of host dispatch per prefill step regardless of the prompt length.

This module names the policy that captures the block inside the piecewise graph
instead.  Capture uses a single-request, ``num_tokens``-token prefill dummy, so
the captured graph holds the prefill branch with one request spanning the whole
bucket; :func:`vllm_ascend.worker.v2.aclgraph_utils.ModelAclGraphManager.dispatch`
then only replays it for a genuine single-request prefill.  Everything else
(multi-request prefill, mixed batches, prompts above the largest bucket) keeps
the eager block.

For the replay to be correct the graph may only read tensors whose address is
stable, so the metadata builder materialises the batch metadata into persistent
buffers (see ``_build_stable_prefill_plan`` in
``vllm_ascend/patch/worker/patch_rwkv7.py``).

Set ``VLLM_ASCEND_RWKV7_PREFILL_CUDAGRAPH=0`` to restore the eager block.
``VLLM_ASCEND_RWKV7_PREFILL_SIZES`` overrides the extra token buckets captured
for prefill (comma separated), which is useful for A/B runs.
"""

from __future__ import annotations

import os
from typing import Final

from vllm_ascend import envs

_ENV_FLAG: Final = "VLLM_ASCEND_RWKV7_PREFILL_CUDAGRAPH"
_ENV_SIZES: Final = "VLLM_ASCEND_RWKV7_PREFILL_SIZES"
_ENV_DEBUG: Final = "VLLM_ASCEND_RWKV7_PREFILL_DEBUG"  # registered in envs.py

#: Token buckets captured for prefill.  The 16/32 rungs matter because an
#: align-mode cold prefill is split at the reusable boundary, so its tail chunk is
#: at most one 16-token block; without a rung that small the tail replays a
#: 64-token bucket and pays 4x the padding on every prefill step.  A prefill batch replays the smallest
#: bucket at or above its token count, and the captured graph carries the bucket's
#: token width, so every token of padding is full device work: a powers-of-two
#: ladder made the average batch replay ~1.5x its real length (128 concurrent
#: prompts are ~10.9k tokens and replayed the 16k bucket).  A 1.5x ladder keeps
#: the padding under 1.5x, i.e. ~25% less prefill time per level, at the cost of
#: one extra graph capture per rung.  The list must reach `--max-num-batched-tokens`: a batch above the
#: largest bucket has no graph at all and falls back to the eager block for the
#: whole step, which at 128 concurrent prompts (~15k tokens in one step) cost
#: 3.4 s of TTFT against 1.4 s when the batch replayed a graph.  Every bucket
#: costs one static-kernel compilation at startup on a cold cache, so the list
#: stays as short as the batched-token budget allows.
DEFAULT_PREFILL_SIZES: Final[tuple[int, ...]] = (
    16,
    32,
    64,
    128,
    192,
    256,
    384,
    512,
    768,
    1024,
    1184,
    1376,
    1568,
    1792,
    2080,
    2400,
    2752,
    3136,
    3616,
    4160,
    4768,
    5504,
    6304,
    7264,
    8352,
    9600,
    11040,
    12704,
    14592,
    16768,
    19296,
    22176,
    25504,
    29344,
    32768,
)


def enabled() -> bool:
    """Whether the single-request prefill graph is requested."""
    return os.getenv(_ENV_FLAG, "1").strip().lower() not in ("", "0", "false", "no", "off")


def prefill_sizes() -> tuple[int, ...]:
    """Token buckets to capture for single-request prefill."""
    raw = os.getenv(_ENV_SIZES)
    if raw is None:
        return DEFAULT_PREFILL_SIZES
    sizes = sorted({int(part) for part in raw.replace(" ", ",").split(",") if part.strip()})
    return tuple(size for size in sizes if size > 0)


#: Metadata row count the piecewise prefill graph being replayed was captured
#: with.  The runner knows it from the dispatched descriptor; the attention
#: metadata builder has to pad the batch metadata to it, because the captured
#: graph's slicing was frozen at that width.  ``None`` means "not a captured
#: prefill step".
_active_rows: int | None = None
#: Whether the current batch will take the block's prefill branch on every row
#: (no decodes), which is the only shape a captured prefill graph can replay.
_pure_prefill: bool = False

_debug_counts: dict[str, int] = {}


def set_active_rows(rows: int | None) -> None:
    """Record the row count of the captured prefill graph that will replay."""
    global _active_rows
    _active_rows = rows


def active_rows() -> int | None:
    """Row count the captured prefill graph expects, if one will replay."""
    return _active_rows


def set_pure_prefill(pure: bool) -> None:
    """Record whether the current batch is a pure prefill."""
    global _pure_prefill
    _pure_prefill = bool(pure)


def pure_prefill() -> bool:
    """Whether the current batch is a pure prefill (every row has >= 2 tokens)."""
    return _pure_prefill


def debug(key: str, message: str, *args: object) -> None:
    """Rate-limited trace of the prefill-graph policy (``..._DEBUG=1``)."""
    if os.getenv(_ENV_DEBUG, "0").strip().lower() in ("", "0", "false", "no", "off"):
        return
    count = _debug_counts.get(key, 0)
    if count >= 8:
        return
    _debug_counts[key] = count + 1
    from vllm.logger import init_logger

    init_logger("vllm_ascend.rwkv7_prefill").info(message, *args)


#: Hard ceiling on the captured request-row width. A batch wider than this has
#: no captured graph and falls back to the *eager* block for the whole step,
#: decode rows included, which is far more expensive than replaying a wide
#: graph: at 128 concurrent requests a 64-row cap cost 871 ms of TTFT and 21.7
#: tok/s per request, against 207 ms and 32.0 tok/s with the cap raised to the
#: engine's concurrency. Default it high enough that `rows_for_bucket`, which
#: also takes `min(..., max_num_reqs)`, always covers the configured
#: `max_num_seqs`; lower it only to shrink capture time on a small box.
MAX_GRAPH_ROWS: Final[int] = envs.VLLM_ASCEND_RWKV7_PREFILL_MAX_ROWS


#: Buckets at or below this width are captured with a single request row.
#: A cold prefill is split at the reusable block boundary, so its tail is at
#: most one block wide (16 tokens). When a prompt length is a multiple of the
#: block size that tail exactly fills the smallest bucket, and the replay gate
#: then refuses it: an exact-size batch has no padding, and with the usual
#: ``bucket // 2`` rows its single request is narrower than the captured row
#: width. The tail consequently ran eagerly -- measured at 187 ms against 10 ms
#: for the same shape replayed. One row makes the exact-size single-request
#: tail compatible, and nothing is lost: a 16-token batch spread over several
#: requests could not replay before either.
_SINGLE_ROW_BUCKET_MAX: Final[int] = 16


def rows_for_bucket(bucket: int, max_num_reqs: int) -> int:
    """Number of request rows a captured prefill bucket is built with.

    Two tokens per dummy request keeps the capture batch on the block's
    prefill branch, so the row count is bounded by half the bucket and by
    :data:`MAX_GRAPH_ROWS`. The smallest bucket keeps one row instead, for the
    exact-size tail described at :data:`_SINGLE_ROW_BUCKET_MAX`.
    """
    rows = 1 if bucket <= _SINGLE_ROW_BUCKET_MAX else max(bucket // 2, 1)
    return min(rows, max_num_reqs, MAX_GRAPH_ROWS)


_step_logs = 0


def debug_step(num_reqs: int, num_tokens: int, wall_ms: float, dummy_run: bool) -> None:
    """Log one engine step's wall time (``..._DEBUG=1``, first 400 steps)."""
    global _step_logs
    if _step_logs >= 400 or os.getenv(_ENV_DEBUG, "0").strip().lower() in ("", "0", "false", "no", "off"):
        return
    _step_logs += 1
    from vllm.logger import init_logger

    init_logger("vllm_ascend.rwkv7_prefill").info(
        "rwkv7 step wall: %.1f ms reqs=%s tokens=%s dummy=%s",
        wall_ms,
        num_reqs,
        num_tokens,
        dummy_run,
    )
