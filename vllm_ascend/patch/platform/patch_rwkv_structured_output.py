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
"""

from __future__ import annotations

from typing import Any

from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend

from vllm_ascend.tokenizers.rwkv_structured_output import (
    build_xgrammar_tokenizer_info,
    filter_xgrammar_special_tokens,
    is_rwkv_tokenizer,
)

_ORIGINAL_FROM_HF_ATTR = "_vllm_ascend_original_xgrammar_from_huggingface"
_ORIGINAL_FILTER_SPECIAL_ATTR = "_vllm_ascend_original_xgrammar_filter_special_tokens"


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


_patch_xgrammar_from_huggingface()
_patch_filter_special_tokens()
