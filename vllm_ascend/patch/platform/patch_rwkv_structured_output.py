# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This file is a part of the vllm-ascend project.
"""Structured-output support for the RWKV7 byte-level tokenizer.

``XgrammarBackend`` builds its ``TokenizerInfo`` through
``xgr.TokenizerInfo.from_huggingface`` and then derives the JSON compiler's
vocabulary through ``XgrammarBackend._filter_special_tokens``.  Both assume a
HuggingFace tokenizer.  ``RWKVTokenizer`` implements vLLM's ``TokenizerLike``
protocol on top of a custom byte vocabulary, so ``from_huggingface`` raises
``ValueError: Unsupported tokenizer type`` and the request fails with HTTP 500.

This patch redirects the two entry points to the byte-exact builders in
:mod:`vllm_ascend.tokenizers.rwkv_structured_output` when the model tokenizer
is an ``RWKVTokenizer``.  Every other tokenizer keeps the upstream behavior
unchanged.

The byte-vocabulary builder needs an xgrammar release whose ``TokenizerInfo``
accepts ``encoded_vocab: list[bytes]`` and round-trips the bytes unchanged
(``xgrammar>=0.2``; verified with 0.2.8, while the repository floor is still
0.1.30).  Registration therefore probes that capability once at import time.
When the probe fails the hooks are **not** installed and a warning is logged,
so an older xgrammar keeps its original ``Unsupported tokenizer type`` error
instead of failing per request in an unexpected way: guided decoding is
unavailable, but the server and every other tokenizer are unaffected.
"""

from __future__ import annotations

from typing import Any

from vllm.logger import init_logger
from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend

from vllm_ascend.tokenizers.rwkv_structured_output import (
    build_xgrammar_tokenizer_info,
    filter_xgrammar_special_tokens,
    is_rwkv_tokenizer,
)

logger = init_logger(__name__)

_ORIGINAL_FROM_HF_ATTR = "_vllm_ascend_original_xgrammar_from_huggingface"
_ORIGINAL_FILTER_SPECIAL_ATTR = "_vllm_ascend_original_xgrammar_filter_special_tokens"

_MIN_XGRAMMAR = "xgrammar>=0.2 (raw byte vocabulary support; verified with 0.2.8)"

# One-shot capability probe; also cached so a failed probe is not repeated.
_byte_vocab_probe: bool | None = None
_registration_done = False


def _xgrammar_version() -> str:
    try:
        from xgrammar._version import __version__ as version
    except ImportError:
        return "not installed"
    except Exception:  # noqa: BLE001 - an unknown version is fine for the warning
        return "unknown"
    return str(version)


def _probe_byte_vocab_support() -> bool:
    """Return True when xgrammar builds a byte-exact ``TokenizerInfo``.

    Old xgrammar releases only accept ``list[str]`` (and re-encode it through
    UTF-8), which cannot represent an RWKV byte vocabulary.  Probe both the
    call and the round trip: a version that accepts bytes but does not return
    them unchanged would silently corrupt the token mask.
    """
    probe_vocab = [b"a", b"\xff", b""]
    try:
        import xgrammar as xgr

        tokenizer_info = xgr.TokenizerInfo(probe_vocab, xgr.VocabType.RAW)
        return list(tokenizer_info.decoded_vocab) == probe_vocab
    except Exception:  # noqa: BLE001 - any failure means "not supported"
        return False


def _supports_byte_vocab() -> bool:
    global _byte_vocab_probe
    if _byte_vocab_probe is None:
        _byte_vocab_probe = _probe_byte_vocab_support()
    return _byte_vocab_probe


def _patch_xgrammar_from_huggingface() -> None:
    try:
        from xgrammar import TokenizerInfo
    except ImportError:
        # Structured output stays unavailable without xgrammar; leave vLLM's
        # lazy import to report its own error if a request needs it.
        return

    if getattr(TokenizerInfo, _ORIGINAL_FROM_HF_ATTR, None) is not None:
        return

    original_from_huggingface = TokenizerInfo.from_huggingface
    setattr(TokenizerInfo, _ORIGINAL_FROM_HF_ATTR, original_from_huggingface)

    def from_huggingface(
        tokenizer: Any,
        *,
        vocab_size: int | None = None,
        stop_token_ids: int | list[int] | None = None,
    ) -> Any:
        if is_rwkv_tokenizer(tokenizer):
            return build_xgrammar_tokenizer_info(
                tokenizer,
                vocab_size=vocab_size,
                stop_token_ids=stop_token_ids,
            )
        return original_from_huggingface(
            tokenizer,
            vocab_size=vocab_size,
            stop_token_ids=stop_token_ids,
        )

    TokenizerInfo.from_huggingface = staticmethod(from_huggingface)


def _patch_filter_special_tokens() -> None:
    if getattr(XgrammarBackend, _ORIGINAL_FILTER_SPECIAL_ATTR, None) is not None:
        return

    original_filter_special_tokens = XgrammarBackend._filter_special_tokens
    setattr(XgrammarBackend, _ORIGINAL_FILTER_SPECIAL_ATTR, original_filter_special_tokens)

    @staticmethod
    def _filter_special_tokens(tokenizer: Any, tokenizer_info: Any) -> Any:
        if is_rwkv_tokenizer(tokenizer):
            return filter_xgrammar_special_tokens(tokenizer, tokenizer_info)
        return original_filter_special_tokens(tokenizer, tokenizer_info)

    XgrammarBackend._filter_special_tokens = _filter_special_tokens


def apply_patch() -> bool:
    """Install the RWKV structured-output hooks if xgrammar supports them.

    Returns ``True`` when the hooks are installed.  Idempotent; on an
    unsupported xgrammar it only logs a warning once and leaves every class
    untouched, so constrained requests still get xgrammar's upstream
    ``Unsupported tokenizer type`` error.
    """
    global _registration_done
    if _registration_done:
        return True
    if not _supports_byte_vocab():
        logger.warning_once(
            "RWKV7 structured output (guided decoding) is disabled: the available "
            "xgrammar (%s) cannot build a TokenizerInfo from a raw byte vocabulary. "
            "Install %s to enable it. Constrained requests will keep failing with "
            "xgrammar's original 'Unsupported tokenizer type' error.",
            _xgrammar_version(),
            _MIN_XGRAMMAR,
        )
        return False
    _patch_xgrammar_from_huggingface()
    _patch_filter_special_tokens()
    _registration_done = True
    return True


apply_patch()
