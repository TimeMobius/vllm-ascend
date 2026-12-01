# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This file is a part of the vllm-ascend project.
"""xgrammar ``TokenizerInfo`` construction for the RWKV byte-level tokenizer.

RWKV's tokenizer is a custom byte-level vocabulary: every token id maps to a
raw byte sequence (65536 entries in the shipped checkpoints).  It implements
vLLM's ``TokenizerLike`` protocol instead of ``PreTrainedTokenizerBase``, so
xgrammar's ``TokenizerInfo.from_huggingface`` rejects it with
``ValueError: Unsupported tokenizer type``.

That byte-level mapping is exactly what xgrammar needs, so the tokenizer info
is built directly from the vocabulary: ``encoded_vocab`` carries the raw token
bytes and the vocabulary type is ``RAW``.  The model ``vocab_size`` from the
model config must be passed in (not the tokenizer's internal power-of-64
rounded size) so that the token bitmask lines up with the lm_head logits.

The raw-byte form of ``TokenizerInfo`` (``encoded_vocab: list[bytes]`` with
``VocabType.RAW``) requires ``xgrammar>=0.2``; it is verified with 0.2.8 while
the repository floor is still 0.1.30.  The patch layer that installs this
builder probes that capability once and skips installation on older releases
(guided decoding is unavailable, the server is not affected); see
:mod:`vllm_ascend.patch.platform.patch_rwkv_structured_output`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import xgrammar as xgr

    from vllm_ascend.tokenizers.rwkv import RWKVTokenizer


def is_rwkv_tokenizer(tokenizer: Any) -> bool:
    """Return True when *tokenizer* is vllm-ascend's byte-level RWKV tokenizer."""
    from vllm_ascend.tokenizers.rwkv import RWKVTokenizer

    return isinstance(tokenizer, RWKVTokenizer)


def _encoded_vocab(tokenizer: RWKVTokenizer, vocab_size: int) -> list[bytes]:
    """Map token ids to their raw bytes, padded to *vocab_size*.

    Ids the tokenizer does not know (lm_head padding) and ids at or above the
    model vocabulary stay empty: the model cannot emit them, and xgrammar
    treats empty entries as unusable special tokens.
    """
    encoded_vocab: list[bytes] = [b""] * vocab_size
    for token_id, token_bytes in tokenizer.get_vocab_bytes().items():
        if 0 <= token_id < vocab_size:
            encoded_vocab[token_id] = token_bytes
    return encoded_vocab


def _stop_token_ids(
    stop_token_ids: int | list[int] | None,
    vocab_size: int,
) -> list[int] | None:
    if stop_token_ids is None:
        return None
    if isinstance(stop_token_ids, int):
        stop_token_ids = [stop_token_ids]
    stop_ids = sorted({int(token_id) for token_id in stop_token_ids if 0 <= int(token_id) < vocab_size})
    return stop_ids or None


def build_xgrammar_tokenizer_info(
    tokenizer: RWKVTokenizer,
    *,
    vocab_size: int | None = None,
    stop_token_ids: int | list[int] | None = None,
) -> xgr.TokenizerInfo:
    """Build an xgrammar ``TokenizerInfo`` from the RWKV byte vocabulary."""
    import xgrammar as xgr

    if vocab_size is None:
        # ``RWKVTokenizer.vocab_size`` rounds the known slots up to a multiple
        # of 64.  Callers should pass the model config vocab size instead.
        vocab_size = tokenizer.vocab_size
    vocab_size = int(vocab_size)

    if stop_token_ids is None and tokenizer.eos_token_id is not None:
        stop_token_ids = [tokenizer.eos_token_id]

    return xgr.TokenizerInfo(
        _encoded_vocab(tokenizer, vocab_size),
        xgr.VocabType.RAW,
        vocab_size=vocab_size,
        stop_token_ids=_stop_token_ids(stop_token_ids, vocab_size),
        # The RWKV trie never prepends a space to the text it encodes.
        add_prefix_space=False,
    )


def filter_xgrammar_special_tokens(
    tokenizer: RWKVTokenizer,
    tokenizer_info: xgr.TokenizerInfo,
) -> xgr.TokenizerInfo:
    """Return a copy of *tokenizer_info* with all special tokens blanked out.

    JSON grammars must not accept control tokens such as ``<|im_end|>`` in the
    middle of a document, while structural tags may.  vLLM keeps two xgrammar
    compilers for that reason and asks the backend to filter the full-vocabulary
    info for the JSON one.  The upstream implementation round-trips the vocab
    through ``get_vocab()`` and ``TokenizerInfo.from_vocab_and_metadata``; for
    RWKV ``get_vocab()`` returns latin-1 decoded strings, which that path would
    re-encode as UTF-8 and corrupt every non-ASCII token.  Rebuild the info
    from the decoded (byte) vocabulary instead so the bytes stay byte-exact.
    """
    import xgrammar as xgr

    vocab_size = int(tokenizer_info.vocab_size)
    encoded_vocab = list(tokenizer_info.decoded_vocab)

    special_ids = set(tokenizer.all_special_ids)
    # Empty entries (lm_head padding, unused ids) are special as well: they
    # would let the matcher advance without consuming any byte.
    special_ids.update(token_id for token_id, token_bytes in enumerate(encoded_vocab) if not token_bytes)
    for token_id in special_ids:
        if 0 <= token_id < vocab_size:
            encoded_vocab[token_id] = b""

    return xgr.TokenizerInfo(
        encoded_vocab,
        xgr.VocabType.RAW,
        vocab_size=vocab_size,
        stop_token_ids=list(tokenizer_info.stop_token_ids) or None,
        add_prefix_space=False,
    )
