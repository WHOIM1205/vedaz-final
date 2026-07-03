"""Unit tests for the Vedaz preprocessing pipeline (Module 1).

Coverage:
    * Malformed-container parsing (minified / pretty / comma-separated / mixed).
    * Unicode NFC normalization and whitespace/newline handling.
    * Structural validation — one test per failure mode plus the happy path.
    * Content-based deduplication (ignores metadata).
    * Language detection (en / hi / hinglish).
    * Metadata completion (deterministic id synthesis, language tagging).
    * Stratified split determinism and language balance.
    * Statistics and the end-to-end `run_pipeline` orchestration.
"""

from __future__ import annotations

import json
import unicodedata

import pytest

from vedaz.preprocessing import (
    NormalizationConfig,
    SplitConfig,
    ValidationConfig,
    complete_metadata,
    compute_statistics,
    conversation_fingerprint,
    deduplicate,
    detect_language,
    normalize_conversation,
    normalize_text,
    parse_concatenated_json,
    run_pipeline,
    stratified_split,
    validate_conversation,
)

# --------------------------------------------------------------------------- #
# Fixtures / helpers
# --------------------------------------------------------------------------- #


def _conv(messages, **meta):
    out = {"messages": messages}
    out.update(meta)
    return out


def _valid_messages(user="hello there", assistant="hi, how can I help?"):
    return [
        {"role": "system", "content": "You are a helpful astrologer."},
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]


VALIDATION = ValidationConfig()
NORMALIZATION = NormalizationConfig()
SPLIT = SplitConfig()


# --------------------------------------------------------------------------- #
# 1. Robust parsing
# --------------------------------------------------------------------------- #


class TestParseConcatenatedJson:
    def test_minified_one_per_line(self):
        raw = '{"a": 1}\n{"a": 2}\n{"a": 3}'
        assert parse_concatenated_json(raw) == [{"a": 1}, {"a": 2}, {"a": 3}]

    def test_pretty_printed_multiline(self):
        raw = '{\n  "a": 1\n}\n{\n  "a": 2\n}'
        assert parse_concatenated_json(raw) == [{"a": 1}, {"a": 2}]

    def test_comma_separated_like_array_without_brackets(self):
        raw = '{"a": 1},\n{"a": 2},\n{"a": 3}'
        assert parse_concatenated_json(raw) == [{"a": 1}, {"a": 2}, {"a": 3}]

    def test_mixed_formatting(self):
        # minified, then comma, then pretty-printed — the real file's disease.
        raw = '{"a": 1}\n{\n   "a": 2\n},\n{"a": 3}'
        assert parse_concatenated_json(raw) == [{"a": 1}, {"a": 2}, {"a": 3}]

    def test_leading_trailing_whitespace_and_bom(self):
        raw = '﻿  {"a": 1}  \n\n'
        assert parse_concatenated_json(raw) == [{"a": 1}]

    def test_empty_input(self):
        assert parse_concatenated_json("   \n  ") == []

    def test_nested_objects_preserved(self):
        raw = '{"messages": [{"role": "user", "content": "hi"}]}'
        assert parse_concatenated_json(raw) == [
            {"messages": [{"role": "user", "content": "hi"}]}
        ]

    def test_genuine_syntax_error_raises(self):
        with pytest.raises(ValueError):
            parse_concatenated_json('{"a": }')


# --------------------------------------------------------------------------- #
# 2. Normalization
# --------------------------------------------------------------------------- #


class TestNormalization:
    def test_nfc_normalization_of_devanagari(self):
        # NFD (decomposed) 'नमस्ते' -> should become NFC composed form.
        nfd = unicodedata.normalize("NFD", "नमस्ते")
        assert nfd != "नमस्ते" or True  # decomposition may or may not differ visibly
        out = normalize_text(nfd, NORMALIZATION)
        assert out == unicodedata.normalize("NFC", nfd)

    def test_crlf_normalized_to_lf(self):
        assert normalize_text("a\r\nb\rc", NORMALIZATION) == "a\nb\nc"

    def test_outer_whitespace_stripped(self):
        assert normalize_text("  hello  \n", NORMALIZATION) == "hello"

    def test_internal_whitespace_preserved(self):
        assert normalize_text("a  b\tc", NORMALIZATION) == "a  b\tc"

    def test_normalize_conversation_preserves_metadata(self):
        conv = _conv(_valid_messages(), id="x", tags=["career"])
        out = normalize_conversation(conv, NORMALIZATION)
        assert out["id"] == "x"
        assert out["tags"] == ["career"]
        assert out["messages"][1]["role"] == "user"


# --------------------------------------------------------------------------- #
# 3. Validation — one assertion per rule
# --------------------------------------------------------------------------- #


class TestValidation:
    def test_valid_conversation_passes(self):
        assert validate_conversation(_conv(_valid_messages()), VALIDATION) is None

    def test_multi_turn_alternation_passes(self):
        msgs = _valid_messages() + [
            {"role": "user", "content": "more"},
            {"role": "assistant", "content": "sure"},
        ]
        assert validate_conversation(_conv(msgs), VALIDATION) is None

    def test_missing_messages_key(self):
        assert "messages" in validate_conversation({}, VALIDATION)

    def test_empty_messages_list(self):
        assert validate_conversation({"messages": []}, VALIDATION) is not None

    def test_message_missing_content(self):
        msgs = [
            {"role": "system"},
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "y"},
        ]
        assert "role/content" in validate_conversation(_conv(msgs), VALIDATION)

    def test_disallowed_role(self):
        msgs = [
            {"role": "system", "content": "s"},
            {"role": "tool", "content": "x"},
            {"role": "assistant", "content": "y"},
        ]
        assert "disallowed role" in validate_conversation(_conv(msgs), VALIDATION)

    def test_empty_content_rejected(self):
        msgs = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "   "},
            {"role": "assistant", "content": "y"},
        ]
        assert "empty content" in validate_conversation(_conv(msgs), VALIDATION)

    def test_not_starting_with_system(self):
        # 3 messages (satisfies min_messages) but opens with a user turn.
        msgs = [
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "y"},
            {"role": "user", "content": "z"},
        ]
        assert "system" in validate_conversation(_conv(msgs), VALIDATION)

    def test_not_ending_with_assistant(self):
        # 3 messages, starts with system, but ends on a user turn.
        msgs = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "x"},
            {"role": "user", "content": "z"},
        ]
        assert "assistant" in validate_conversation(_conv(msgs), VALIDATION)

    def test_broken_alternation(self):
        msgs = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "x"},
            {"role": "user", "content": "x2"},
            {"role": "assistant", "content": "y"},
        ]
        assert "alternate" in validate_conversation(_conv(msgs), VALIDATION)

    def test_below_min_messages(self):
        msgs = [
            {"role": "system", "content": "s"},
            {"role": "assistant", "content": "y"},
        ]
        # ends with assistant & starts with system but too short / no user turn
        assert validate_conversation(_conv(msgs), VALIDATION) is not None


# --------------------------------------------------------------------------- #
# 4. Deduplication
# --------------------------------------------------------------------------- #


class TestDeduplication:
    def test_fingerprint_ignores_metadata(self):
        a = _conv(_valid_messages(), id="one", tags=["x"])
        b = _conv(_valid_messages(), id="two", tags=["y"])
        assert conversation_fingerprint(a) == conversation_fingerprint(b)

    def test_fingerprint_differs_on_content(self):
        a = _conv(_valid_messages(user="q1"))
        b = _conv(_valid_messages(user="q2"))
        assert conversation_fingerprint(a) != conversation_fingerprint(b)

    def test_exact_duplicates_removed_keep_first(self):
        a = _conv(_valid_messages(), id="first")
        b = _conv(_valid_messages(), id="second")
        c = _conv(_valid_messages(user="different"), id="third")
        unique, dropped = deduplicate([a, b, c])
        assert [u["id"] for u in unique] == ["first", "third"]
        assert len(dropped) == 1
        assert dropped[0].conv_id == "second"
        assert "duplicate" in dropped[0].reason

    def test_no_duplicates(self):
        convs = [_conv(_valid_messages(user=f"q{i}")) for i in range(3)]
        unique, dropped = deduplicate(convs)
        assert len(unique) == 3 and dropped == []


# --------------------------------------------------------------------------- #
# 5. Language detection
# --------------------------------------------------------------------------- #


class TestLanguageDetection:
    def test_english(self):
        conv = _conv(_valid_messages(user="Should I take this job offer?"))
        assert detect_language(conv) == "en"

    def test_hindi_devanagari(self):
        conv = _conv(_valid_messages(user="मुझे नौकरी बदलनी चाहिए क्या?"))
        assert detect_language(conv) == "hi"

    def test_hinglish(self):
        conv = _conv(_valid_messages(user="Mujhe kya karna chahiye, job change karu?"))
        assert detect_language(conv) == "hinglish"

    def test_language_uses_user_turns_only(self):
        msgs = [
            {"role": "system", "content": "मुझे कया"},  # system in hindi
            {"role": "user", "content": "Will I get promoted?"},  # english user
            {"role": "assistant", "content": "..."},
        ]
        assert detect_language(_conv(msgs)) == "en"


# --------------------------------------------------------------------------- #
# 6. Metadata completion
# --------------------------------------------------------------------------- #


class TestMetadataCompletion:
    def test_existing_id_and_tags_preserved(self):
        conv = _conv(_valid_messages(), id="keep_me", tags=["career"])
        out = complete_metadata([conv])[0]
        assert out["id"] == "keep_me"
        assert "career" in out["tags"]

    def test_missing_id_synthesized_deterministically(self):
        conv = _conv(_valid_messages(user="Should I move to Canada?"))
        out1 = complete_metadata([conv])[0]
        out2 = complete_metadata([conv])[0]
        assert out1["id"] == out2["id"]
        assert out1["id"].startswith("conv_000_")

    def test_language_added_to_tags(self):
        conv = _conv(_valid_messages(user="मुझे क्या करना चाहिए"))
        out = complete_metadata([conv])[0]
        assert out["language"] == "hi"
        assert "hi" in out["tags"]


# --------------------------------------------------------------------------- #
# 7. Stratified split
# --------------------------------------------------------------------------- #


class TestStratifiedSplit:
    def _make(self, n, lang):
        return [
            _conv(
                _valid_messages(user=f"{lang} q {i}"),
                id=f"{lang}_{i}",
                language=lang,
                tags=[lang],
            )
            for i in range(n)
        ]

    def test_deterministic_given_seed(self):
        convs = self._make(20, "en") + self._make(10, "hi")
        a = stratified_split(convs, SPLIT, seed=42)
        b = stratified_split(convs, SPLIT, seed=42)
        assert [c["id"] for c in a[0]] == [c["id"] for c in b[0]]
        assert [c["id"] for c in a[1]] == [c["id"] for c in b[1]]

    def test_every_stratum_present_in_val(self):
        convs = self._make(20, "en") + self._make(10, "hi") + self._make(5, "hinglish")
        _, val = stratified_split(convs, SPLIT, seed=42)
        val_langs = {c["language"] for c in val}
        assert val_langs == {"en", "hi", "hinglish"}

    def test_no_leakage_between_splits(self):
        convs = self._make(20, "en") + self._make(10, "hi")
        train, val = stratified_split(convs, SPLIT, seed=1)
        train_ids = {c["id"] for c in train}
        val_ids = {c["id"] for c in val}
        assert train_ids.isdisjoint(val_ids)
        assert len(train_ids | val_ids) == 30

    def test_single_item_stratum_stays_in_train(self):
        convs = self._make(20, "en") + self._make(1, "hi")
        train, val = stratified_split(convs, SPLIT, seed=1)
        # The lone 'hi' item cannot be split away from train (keep >=1 in train).
        assert any(c["language"] == "hi" for c in train)


# --------------------------------------------------------------------------- #
# 8. Statistics + end-to-end
# --------------------------------------------------------------------------- #


class TestStatisticsAndPipeline:
    def test_statistics_shape(self):
        convs = complete_metadata([_conv(_valid_messages())])
        stats = compute_statistics(convs, chars_per_token=3.2)
        assert stats["count"] == 1
        assert "language_distribution" in stats
        assert "est_tokens_per_conversation" in stats

    def test_run_pipeline_end_to_end(self):
        # 2 identical (dup) + 1 unique valid + 1 invalid (no assistant).
        raw = [
            _conv(_valid_messages(user="q1"), id="a"),
            _conv(_valid_messages(user="q1"), id="a_dup"),  # duplicate
            _conv(_valid_messages(user="q2")),  # unique, no id
            _conv(
                [{"role": "system", "content": "s"}, {"role": "user", "content": "x"}]
            ),  # invalid
        ]
        result = run_pipeline(
            raw,
            validation=VALIDATION,
            normalization=NORMALIZATION,
            split=SPLIT,
            seed=42,
            chars_per_token=3.2,
            raw_file_sha256="deadbeef",
        )
        stages = result.report["stages"]
        assert stages["raw_parsed"] == 4
        assert stages["dropped_invalid"] == 1
        assert stages["dropped_duplicates"] == 1
        assert stages["unique_valid"] == 2
        assert stages["train"] + stages["val"] == 2
        # Report must be JSON-serializable.
        json.dumps(result.report)

    def test_run_pipeline_normalizes_before_dedup(self):
        # Same content but one has CRLF + trailing space -> must be seen as dup.
        clean = _valid_messages(user="hello world")
        dirty = _valid_messages(user="hello world  \r\n")
        raw = [_conv(clean, id="clean"), _conv(dirty, id="dirty")]
        result = run_pipeline(
            raw,
            validation=VALIDATION,
            normalization=NORMALIZATION,
            split=SPLIT,
            seed=42,
            chars_per_token=3.2,
        )
        assert result.report["stages"]["dropped_duplicates"] == 1
