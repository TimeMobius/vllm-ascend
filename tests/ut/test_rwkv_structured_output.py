# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This file is a part of the vllm-ascend project.
"""Unit tests for RWKV7 (XiaoKe) structured-output support.

RWKV's tokenizer is a custom byte-level vocabulary that is not a HuggingFace
``PreTrainedTokenizer``, so xgrammar's ``TokenizerInfo.from_huggingface`` used
to reject it and every guided-decoding request failed.  These tests cover the
byte-exact ``TokenizerInfo`` builder, the special-token filter, and the actual
grammar acceptance for JSON schema / regex / choice / structural tag, without
needing a model checkpoint or an NPU.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

# Importing the tokenizer module pulls in vLLM's tokenizer protocol only; no
# model, no device.
from vllm_ascend.tokenizers.rwkv import RWKVTokenizer
from vllm_ascend.tokenizers.rwkv_structured_output import (
    build_xgrammar_tokenizer_info,
    filter_xgrammar_special_tokens,
    is_rwkv_tokenizer,
)

xgr = pytest.importorskip("xgrammar")

MODEL_VOCAB_SIZE = 512  # stand-in for the model config's lm_head size
EOS_TOKEN = "<|im_end|>"
BOS_TOKEN = "<|endoftext|>"


def _write_synthetic_vocab(path: Path) -> None:
    """Write an RWKV-style vocab txt: ids 1..256 are the 256 single bytes.

    Single-byte tokens are enough to encode any text, exactly like the real
    world vocabulary, and they make token ids independent of the checkpoint.
    """
    lines = []
    for index in range(256):
        token = bytes([index])
        lines.append(f"{index + 1} {token!r} 1")
    ids = {BOS_TOKEN: 257, EOS_TOKEN: 258, "hello": 259}
    for token, token_id in ids.items():
        token_bytes = token.encode("utf-8")
        lines.append(f"{token_id} {token!r} {len(token_bytes)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory: pytest.TempPathFactory) -> RWKVTokenizer:
    vocab_path = tmp_path_factory.mktemp("rwkv_vocab") / "rwkv_vocab_v20260603.txt"
    _write_synthetic_vocab(vocab_path)
    metadata = {
        "ordered_special_tokens": [BOS_TOKEN, EOS_TOKEN],
        "explicit_special_token_ids": {BOS_TOKEN: 257, EOS_TOKEN: 258},
        "special_token_fields": {
            "bos_token": BOS_TOKEN,
            "eos_token": EOS_TOKEN,
            "pad_token": BOS_TOKEN,
        },
        "chat_template": None,
    }
    return RWKVTokenizer(vocab_path, metadata=metadata)


@pytest.fixture(scope="module")
def full_info(tokenizer: RWKVTokenizer):
    return build_xgrammar_tokenizer_info(tokenizer, vocab_size=MODEL_VOCAB_SIZE)


@pytest.fixture(scope="module")
def filtered_info(tokenizer: RWKVTokenizer, full_info):
    return filter_xgrammar_special_tokens(tokenizer, full_info)


@pytest.fixture(scope="module")
def compiler(tokenizer: RWKVTokenizer, filtered_info):
    return xgr.GrammarCompiler(filtered_info, max_threads=1, cache_enabled=False)


@pytest.fixture(scope="module")
def full_compiler(tokenizer: RWKVTokenizer, full_info):
    return xgr.GrammarCompiler(full_info, max_threads=1, cache_enabled=False)


def _accepts(grammar_matcher: xgr.GrammarMatcher, tokenizer: RWKVTokenizer, text: str) -> bool:
    """True when ``text`` followed by EOS is accepted by the compiled grammar."""
    for token_id in tokenizer.encode(text):
        if not grammar_matcher.accept_token(token_id):
            return False
    if grammar_matcher.is_terminated():
        return True
    return grammar_matcher.accept_token(tokenizer.eos_token_id) and grammar_matcher.is_terminated()


# ---------------------------------------------------------------------------
# TokenizerInfo construction
# ---------------------------------------------------------------------------


def test_is_rwkv_tokenizer(tokenizer: RWKVTokenizer) -> None:
    assert is_rwkv_tokenizer(tokenizer)
    assert not is_rwkv_tokenizer(object())


def test_get_vocab_bytes_matches_world_vocabulary(tokenizer: RWKVTokenizer) -> None:
    vocab_bytes = tokenizer.get_vocab_bytes()
    assert vocab_bytes[1] == b"\x00"
    assert vocab_bytes[256] == b"\xff"
    assert vocab_bytes[257] == BOS_TOKEN.encode()
    assert vocab_bytes[258] == EOS_TOKEN.encode()
    # get_vocab() keeps working the way the text path expects it to.
    assert tokenizer.get_vocab()[BOS_TOKEN] == 257


def test_tokenizer_info_uses_model_vocab_size(tokenizer: RWKVTokenizer, full_info) -> None:
    # The tokenizer rounds its internal size up (259 known slots -> 320), the
    # model config says 512.  The mask must follow the model, not the rounding.
    assert tokenizer.vocab_size == 320
    assert full_info.vocab_size == MODEL_VOCAB_SIZE
    assert full_info.vocab_type is xgr.VocabType.RAW
    assert full_info.stop_token_ids == [258]

    decoded_vocab = full_info.decoded_vocab
    assert len(decoded_vocab) == MODEL_VOCAB_SIZE
    for token_id in range(1, 257):
        assert decoded_vocab[token_id] == bytes([token_id - 1])
    assert decoded_vocab[257] == BOS_TOKEN.encode()
    # Padding ids are empty: the model cannot emit them and xgrammar must not
    # let the matcher advance on them.
    assert decoded_vocab[0] == b""
    for token_id in range(260, MODEL_VOCAB_SIZE):
        assert decoded_vocab[token_id] == b""


def test_tokenizer_info_drops_ids_above_model_vocab(tokenizer: RWKVTokenizer) -> None:
    info = build_xgrammar_tokenizer_info(tokenizer, vocab_size=200, stop_token_ids=[199])
    assert info.vocab_size == 200
    assert info.stop_token_ids == [199]
    assert info.decoded_vocab[1] == b"\x00"
    # The tokenizer knows ids up to 259, but a 200-row lm_head can only emit
    # ids below 200, so the mask must not contain the rest.
    assert len(info.decoded_vocab) == 200


def test_filter_special_tokens_blanks_specials_in_byte_space(
    tokenizer: RWKVTokenizer, full_info, filtered_info
) -> None:
    assert filtered_info.vocab_size == full_info.vocab_size == MODEL_VOCAB_SIZE
    assert filtered_info.stop_token_ids == [258]

    full_vocab = full_info.decoded_vocab
    filtered_vocab = filtered_info.decoded_vocab
    # Special tokens are not accepted inside a JSON document.
    assert full_vocab[257] == BOS_TOKEN.encode()
    assert filtered_vocab[257] == b""
    assert full_vocab[258] == EOS_TOKEN.encode()
    assert filtered_vocab[258] == b""
    # Non-special tokens stay byte-exact, including non-UTF-8 byte pieces.
    for token_id in range(1, 257):
        assert filtered_vocab[token_id] == full_vocab[token_id]
    # Empty entries stay empty.
    assert filtered_vocab[0] == b""


def test_patch_routes_rwkv_tokenizer_to_byte_builder(tokenizer: RWKVTokenizer) -> None:
    import vllm_ascend.patch.platform.patch_rwkv_structured_output  # noqa: F401

    info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=MODEL_VOCAB_SIZE)
    assert info.vocab_size == MODEL_VOCAB_SIZE
    assert info.vocab_type is xgr.VocabType.RAW
    assert info.decoded_vocab[1] == b"\x00"
    assert info.decoded_vocab[100] == b"c"


def test_patch_keeps_upstream_path_for_other_tokenizers() -> None:
    import vllm_ascend.patch.platform.patch_rwkv_structured_output  # noqa: F401

    # xgrammar must still reject a tokenizer that is neither HF nor RWKV.
    class _NotAHfTokenizer:
        def get_vocab(self) -> dict[str, int]:
            return {"a": 0}

    with pytest.raises(ValueError, match="Unsupported tokenizer type"):
        xgr.TokenizerInfo.from_huggingface(_NotAHfTokenizer())

    # ... and the upstream special-token filter keeps working.
    class _FakeHfTokenizer:
        added_tokens_decoder: dict = {}

        def get_vocab(self) -> dict[str, int]:
            return {"a": 0, "b": 1}

    info = xgr.TokenizerInfo([b"a", b"b"], xgr.VocabType.RAW, vocab_size=2)
    from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend

    filtered = XgrammarBackend._filter_special_tokens(_FakeHfTokenizer(), info)
    assert filtered.decoded_vocab == [b"a", b"b"]


# ---------------------------------------------------------------------------
# JSON schema
# ---------------------------------------------------------------------------

JSON_SCHEMAS = [
    (
        {
            "type": "object",
            "properties": {"city": {"type": "string"}, "temp_c": {"type": "integer"}},
            "required": ["city", "temp_c"],
            "additionalProperties": False,
        },
        [
            '{"city": "Beijing", "temp_c": -3}',
            '{"city": "上海", "temp_c": 0}',
        ],
        ['{"city": "Beijing"}', '{"temp_c": 3}'],
    ),
    (
        {
            "type": "object",
            "properties": {
                "user": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    },
                    "required": ["name", "tags"],
                    "additionalProperties": False,
                },
                "level": {"type": "string", "enum": ["low", "mid", "high"]},
                "age": {"type": "integer", "minimum": 18, "maximum": 99},
            },
            "required": ["user", "level", "age"],
            "additionalProperties": False,
        },
        [
            '{"user": {"name": "小可", "tags": ["a", "b"]}, "level": "high", "age": 42}',
            '{"user": {"name": "x", "tags": ["only"]}, "level": "low", "age": 18}',
        ],
        [
            '{"user": {"name": "x", "tags": ["a"]}, "level": "high", "age": 7}',
            '{"user": {"name": "x", "tags": ["a"]}, "level": "ultra", "age": 42}',
            '{"user": {"name": "x", "tags": []}, "level": "low", "age": 42}',
        ],
    ),
    (
        {
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "score": {"type": "number"},
                "note": {"type": ["string", "null"]},
            },
            "required": ["ok", "score", "note"],
            "additionalProperties": False,
        },
        ['{"ok": true, "score": 1.5, "note": null}', '{"ok": false, "score": -2, "note": "好"}'],
        ['{"ok": "yes", "score": 1, "note": "x"}', '{"ok": true, "score": 1}'],
    ),
    (
        {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"id": {"type": "integer", "minimum": 0}},
                        "required": ["id"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["items"],
            "additionalProperties": False,
        },
        ['{"items": [{"id": 0}, {"id": 100}]}', '{"items": []}'],
        ['{"items": [{"id": -1}]}', '{"items": [{"name": "x"}]}'],
    ),
    (
        {
            "type": "object",
            "properties": {
                "text": {"type": "string", "minLength": 2, "maxLength": 16},
                "kind": {"type": "string", "enum": ["a", "b"]},
            },
            "required": ["text", "kind"],
            "additionalProperties": False,
        },
        ['{"text": "你好🎉", "kind": "a"}', '{"text": "ab", "kind": "b"}'],
        ['{"text": "a", "kind": "a"}', '{"text": "abcdefghijklmnopq", "kind": "b"}', '{"text": "ab", "kind": "c"}'],
    ),
]


@pytest.mark.parametrize(
    "schema,valid,invalid",
    JSON_SCHEMAS,
    ids=["weather", "nested_array_enum_range", "boolean_number_null", "array_of_objects", "string_length_enum"],
)
def test_json_schema_accepts_valid_instances(compiler, tokenizer: RWKVTokenizer, schema, valid, invalid) -> None:
    ctx = compiler.compile_json_schema(json.dumps(schema))
    for text in valid:
        assert _accepts(xgr.GrammarMatcher(ctx), tokenizer, text), text
    for text in invalid:
        assert not _accepts(xgr.GrammarMatcher(ctx), tokenizer, text), text


# ---------------------------------------------------------------------------
# Regex
# ---------------------------------------------------------------------------


def test_regex_hex_colour(compiler, tokenizer: RWKVTokenizer) -> None:
    ctx = compiler.compile_regex(r"^#[0-9a-f]{6}$")
    rng = random.Random(0)
    for _ in range(10):
        text = "#" + "".join(rng.choice("0123456789abcdef") for _ in range(6))
        assert _accepts(xgr.GrammarMatcher(ctx), tokenizer, text), text
    for bad in ("#12345", "#1234567", "#ABCDEF", "123456", "#gggggg"):
        assert not _accepts(xgr.GrammarMatcher(ctx), tokenizer, bad), bad


def test_regex_date(compiler, tokenizer: RWKVTokenizer) -> None:
    ctx = compiler.compile_regex(r"^\d{4}-\d{2}-\d{2}$")
    assert _accepts(xgr.GrammarMatcher(ctx), tokenizer, "2026-12-01")
    assert not _accepts(xgr.GrammarMatcher(ctx), tokenizer, "2026-12-1")


# ---------------------------------------------------------------------------
# Choice
# ---------------------------------------------------------------------------


def test_choice(compiler, tokenizer: RWKVTokenizer) -> None:
    ctx = compiler.compile_grammar('root ::= "yes" | "no" | "maybe"')
    for text in ("yes", "no", "maybe"):
        assert _accepts(xgr.GrammarMatcher(ctx), tokenizer, text), text
    for bad in ("perhaps", "yes please", "YES"):
        assert not _accepts(xgr.GrammarMatcher(ctx), tokenizer, bad), bad


# ---------------------------------------------------------------------------
# JSON object and structural tag
# ---------------------------------------------------------------------------


def test_json_object(compiler, tokenizer: RWKVTokenizer) -> None:
    ctx = compiler.compile_json_schema('{"type": "object"}')
    assert _accepts(xgr.GrammarMatcher(ctx), tokenizer, '{"a": [1, 2.5, null, true], "b": {"c": "d"}}')
    assert not _accepts(xgr.GrammarMatcher(ctx), tokenizer, "[1, 2]")


def test_structural_tag(full_compiler, tokenizer: RWKVTokenizer) -> None:
    schema = json.dumps({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
    tags = [xgr.StructuralTagItem(begin="<tool_call>", schema=schema, end="</tool_call>")]
    ctx = full_compiler.compile_structural_tag(tags, ["<tool_call>"])
    assert _accepts(xgr.GrammarMatcher(ctx), tokenizer, '<tool_call>{"name": "get_weather"}</tool_call>')
    assert not _accepts(xgr.GrammarMatcher(ctx), tokenizer, '<tool_call>{"name": 3}</tool_call>')


# ---------------------------------------------------------------------------
# Version guard: an old xgrammar must degrade gracefully instead of crashing
# ---------------------------------------------------------------------------


def test_byte_vocab_probe_accepts_current_xgrammar() -> None:
    from vllm_ascend.patch.platform import patch_rwkv_structured_output as patch_mod

    assert patch_mod._probe_byte_vocab_support() is True
    assert patch_mod._supports_byte_vocab() is True


def test_apply_patch_registers_when_probe_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend

    from vllm_ascend.patch.platform import patch_rwkv_structured_output as patch_mod

    calls: list[str] = []
    monkeypatch.setattr(patch_mod, "_registration_done", False)
    monkeypatch.setattr(patch_mod, "_supports_byte_vocab", lambda: True)
    monkeypatch.setattr(patch_mod, "_patch_xgrammar_from_huggingface", lambda: calls.append("from_huggingface"))
    monkeypatch.setattr(patch_mod, "_patch_filter_special_tokens", lambda: calls.append("filter_special_tokens"))

    assert patch_mod.apply_patch() is True
    assert calls == ["from_huggingface", "filter_special_tokens"]
    assert patch_mod._registration_done is True
    # The import-time registration really installed both hooks.
    assert getattr(xgr.TokenizerInfo, patch_mod._ORIGINAL_FROM_HF_ATTR, None) is not None
    assert getattr(XgrammarBackend, patch_mod._ORIGINAL_FILTER_SPECIAL_ATTR, None) is not None


def test_apply_patch_skips_registration_with_old_xgrammar(
    monkeypatch: pytest.MonkeyPatch, tokenizer: RWKVTokenizer
) -> None:
    from vllm_ascend.patch.platform import patch_rwkv_structured_output as patch_mod

    warned: list[tuple[str, tuple]] = []
    calls: list[str] = []
    monkeypatch.setattr(patch_mod, "_registration_done", False)
    monkeypatch.setattr(patch_mod, "_supports_byte_vocab", lambda: False)
    monkeypatch.setattr(patch_mod, "_patch_xgrammar_from_huggingface", lambda: calls.append("from_huggingface"))
    monkeypatch.setattr(patch_mod, "_patch_filter_special_tokens", lambda: calls.append("filter_special_tokens"))
    monkeypatch.setattr(
        patch_mod.logger,
        "warning_once",
        lambda message, *args: warned.append((message, args)),
    )

    # Put the upstream constructor back to model the pre-patch (old) world.
    upstream_from_huggingface = getattr(xgr.TokenizerInfo, patch_mod._ORIGINAL_FROM_HF_ATTR)
    monkeypatch.setattr(xgr.TokenizerInfo, "from_huggingface", upstream_from_huggingface)

    assert patch_mod.apply_patch() is False
    assert calls == []
    assert len(warned) == 1
    message, args = warned[0]
    assert "RWKV7 structured output" in message
    assert "xgrammar" in message
    assert args  # installed xgrammar version + minimum version hint

    # Degradation: a constrained request gets xgrammar's original error, for
    # RWKV and for every other tokenizer, instead of failing unexpectedly.
    with pytest.raises(ValueError, match="Unsupported tokenizer type"):
        xgr.TokenizerInfo.from_huggingface(tokenizer)

    class _NotAHfTokenizer:
        def get_vocab(self) -> dict[str, int]:
            return {"a": 0}

    with pytest.raises(ValueError, match="Unsupported tokenizer type"):
        xgr.TokenizerInfo.from_huggingface(_NotAHfTokenizer())
