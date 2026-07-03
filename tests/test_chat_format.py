"""Unit tests for Qwen ChatML formatting and assistant-only masking."""

from __future__ import annotations

import pytest
from fake_tokenizer import FakeTokenizer

from vedaz.chat_format import (
    IGNORE_INDEX,
    TokenizerProtocol,
    apply_truncation,
    build_input_and_labels,
    encode_conversation,
    render_chatml,
)


def _conv(*turns):
    return {"messages": [{"role": r, "content": c} for r, c in turns], "id": "t"}


SYS = ("system", "You are Vedaz's astrologer.")
USER = ("user", "Will I get the job?")
ASST = ("assistant", "Astrology offers guidance, not guarantees.")


# --------------------------------------------------------------------------- #
# ChatML rendering
# --------------------------------------------------------------------------- #


class TestRenderChatML:
    def test_exact_format(self):
        out = render_chatml([{"role": "user", "content": "hi"}])
        assert out == "<|im_start|>user\nhi<|im_end|>\n"

    def test_multi_turn_order(self):
        out = render_chatml([{"role": r, "content": c} for r, c in (SYS, USER, ASST)])
        assert out.index("system") < out.index("user") < out.index("assistant")

    def test_generation_prompt_appended(self):
        out = render_chatml(
            [{"role": "user", "content": "hi"}], add_generation_prompt=True
        )
        assert out.endswith("<|im_start|>assistant\n")


# --------------------------------------------------------------------------- #
# Fake tokenizer satisfies the protocol
# --------------------------------------------------------------------------- #


def test_fake_tokenizer_is_protocol():
    assert isinstance(FakeTokenizer(), TokenizerProtocol)


# --------------------------------------------------------------------------- #
# Assistant-only masking — the core contract
# --------------------------------------------------------------------------- #


class TestMasking:
    def test_input_ids_and_labels_same_length(self):
        tok = FakeTokenizer()
        ids, labels = build_input_and_labels(_conv(SYS, USER, ASST)["messages"], tok)
        assert len(ids) == len(labels)

    def test_system_and_user_fully_masked(self):
        tok = FakeTokenizer()
        msgs = _conv(SYS, USER, ASST)["messages"]
        ids, labels = build_input_and_labels(msgs, tok)

        # Reconstruct which positions belong to the assistant content/end.
        asst_content_ids = tok.encode_ordinary(ASST[1])
        # Every non-ignored label must be part of the assistant turn.
        trained_ids = [i for i, l in zip(ids, labels) if l != IGNORE_INDEX]
        # All trained tokens are assistant content or the im_end token (id 2).
        assert set(trained_ids).issubset(set(asst_content_ids) | {tok.im_end_id})

    def test_labels_equal_input_at_trained_positions(self):
        tok = FakeTokenizer()
        ids, labels = build_input_and_labels(_conv(SYS, USER, ASST)["messages"], tok)
        for i, l in zip(ids, labels):
            if l != IGNORE_INDEX:
                assert l == i  # trained label is the token id itself

    def test_assistant_header_is_masked(self):
        # The '<|im_start|>assistant\n' cue must NOT be trained.
        tok = FakeTokenizer()
        ids, labels = build_input_and_labels(_conv(SYS, USER, ASST)["messages"], tok)
        # id for the word 'assistant' inside a header:
        assistant_word_id = tok.encode_ordinary("assistant\n")[0]
        header_positions = [i for i, x in enumerate(ids) if x == assistant_word_id]
        assert header_positions
        for p in header_positions:
            assert labels[p] == IGNORE_INDEX

    def test_im_end_of_assistant_is_trained(self):
        tok = FakeTokenizer()
        ids, labels = build_input_and_labels(_conv(SYS, USER, ASST)["messages"], tok)
        # The LAST im_end (closing the assistant turn) must be trained.
        last_im_end = max(i for i, x in enumerate(ids) if x == tok.im_end_id)
        assert labels[last_im_end] == tok.im_end_id

    def test_multi_turn_trains_every_assistant_turn(self):
        tok = FakeTokenizer()
        msgs = _conv(
            SYS,
            USER,
            ASST,
            ("user", "and money?"),
            ("assistant", "Focus on effort."),
        )["messages"]
        ids, labels = build_input_and_labels(msgs, tok)
        trained = {i for i, l in zip(ids, labels) if l != IGNORE_INDEX}
        # tokens from BOTH assistant replies should be trained
        assert set(tok.encode_ordinary(ASST[1])) & trained
        assert set(tok.encode_ordinary("Focus on effort.")) & trained

    def test_ablation_train_on_everything(self):
        tok = FakeTokenizer()
        ids, labels = build_input_and_labels(
            _conv(SYS, USER, ASST)["messages"], tok, train_on_assistant_only=False
        )
        # Only structural header/sep are masked now; user content is trained.
        user_ids = set(tok.encode_ordinary(USER[1]))
        trained = {i for i, l in zip(ids, labels) if l != IGNORE_INDEX}
        assert user_ids & trained


# --------------------------------------------------------------------------- #
# Truncation
# --------------------------------------------------------------------------- #


class TestTruncation:
    def test_no_truncation_when_short(self):
        ids, labels = [1, 2, 3], [1, 2, 3]
        out = apply_truncation(ids, labels, max_seq_length=10, policy="drop")
        assert out == (ids, labels, False)

    def test_drop_policy_returns_none(self):
        ids = list(range(20))
        assert apply_truncation(ids, ids, 10, "drop") is None

    def test_left_policy_keeps_tail(self):
        ids = list(range(20))
        out_ids, out_labels, trunc = apply_truncation(ids, ids, 10, "left")
        assert trunc and out_ids == list(range(10, 20))

    def test_right_policy_keeps_head(self):
        ids = list(range(20))
        out_ids, out_labels, trunc = apply_truncation(ids, ids, 10, "right")
        assert trunc and out_ids == list(range(10))

    def test_unknown_policy_raises(self):
        with pytest.raises(ValueError):
            apply_truncation([1] * 20, [1] * 20, 10, "bogus")


# --------------------------------------------------------------------------- #
# encode_conversation
# --------------------------------------------------------------------------- #


class TestEncodeConversation:
    def test_returns_sample(self):
        tok = FakeTokenizer()
        s = encode_conversation(_conv(SYS, USER, ASST), tok, max_seq_length=1000)
        assert s is not None
        assert len(s.input_ids) == len(s.labels) == len(s.attention_mask)
        assert set(s.attention_mask) == {1}
        assert s.conv_id == "t"

    def test_drop_returns_none(self):
        tok = FakeTokenizer()
        s = encode_conversation(
            _conv(SYS, USER, ASST), tok, max_seq_length=3, truncation_policy="drop"
        )
        assert s is None
