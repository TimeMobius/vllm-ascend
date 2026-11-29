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

_ENV_FLAG: Final = "VLLM_ASCEND_RWKV7_PREFILL_CUDAGRAPH"
_ENV_SIZES: Final = "VLLM_ASCEND_RWKV7_PREFILL_SIZES"
_ENV_DEBUG: Final = "VLLM_ASCEND_RWKV7_PREFILL_DEBUG"

#: Token buckets captured for single-request prefill.  These are the *only*
#: piecewise graphs captured once the block is inside the graph, because a
#: prefill-shaped graph can only serve a single-request prefill.  A prompt
#: replays the smallest bucket at or above its token count, so the stride keeps
#: the wasted padding under 2x.  Every bucket costs one static-kernel
#: compilation at startup (~35 s per bucket on 910B), so the list stays short.
DEFAULT_PREFILL_SIZES: Final[tuple[int, ...]] = (64, 128, 256, 512, 1024, 2048)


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


_debug_counts: dict[str, int] = {}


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
