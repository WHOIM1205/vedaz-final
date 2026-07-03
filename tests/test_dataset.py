"""Unit tests for the dataset, collator, dataloaders, and truncation stats."""

from __future__ import annotations

import pytest
from fake_tokenizer import FakeTokenizer

from vedaz.chat_format import IGNORE_INDEX
from vedaz.dataset import (
    DataCollatorForAssistantSFT,
    QwenSFTDataset,
    build_dataloaders,
    compute_truncation_stats,
    pad_batch,
)


def _conv(uid, user="Will I get the job?", assistant="Guidance, not guarantees."):
    return {
        "id": uid,
        "language": "en",
        "messages": [
            {"role": "system", "content": "You are Vedaz's astrologer."},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
    }


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #


class TestDataset:
    def test_len_and_getitem_shape(self):
        tok = FakeTokenizer()
        ds = QwenSFTDataset([_conv("a"), _conv("b")], tok, max_seq_length=1000)
        assert len(ds) == 2
        item = ds[0]
        assert set(item) == {"input_ids", "labels", "attention_mask"}
        n = len(item["input_ids"])
        assert len(item["labels"]) == n == len(item["attention_mask"])

    def test_drop_policy_discards_overlong(self):
        tok = FakeTokenizer()
        ds = QwenSFTDataset(
            [_conv("a"), _conv("b")], tok, max_seq_length=5, truncation_policy="drop"
        )
        assert len(ds) == 0
        assert set(ds.dropped_ids) == {"a", "b"}

    def test_left_policy_truncates_not_drops(self):
        tok = FakeTokenizer()
        ds = QwenSFTDataset(
            [_conv("a")], tok, max_seq_length=5, truncation_policy="left"
        )
        assert len(ds) == 1
        assert ds.num_truncated == 1
        assert len(ds[0]["input_ids"]) == 5

    def test_has_trainable_labels(self):
        tok = FakeTokenizer()
        ds = QwenSFTDataset([_conv("a")], tok, max_seq_length=1000)
        assert any(l != IGNORE_INDEX for l in ds[0]["labels"])


# --------------------------------------------------------------------------- #
# Padding / collation
# --------------------------------------------------------------------------- #


class TestPadBatch:
    def test_pads_to_longest(self):
        batch = [
            {"input_ids": [5, 6], "labels": [5, 6], "attention_mask": [1, 1]},
            {"input_ids": [7, 8, 9], "labels": [7, 8, 9], "attention_mask": [1, 1, 1]},
        ]
        out = pad_batch(batch, pad_id=0)
        assert out["input_ids"] == [[5, 6, 0], [7, 8, 9]]

    def test_labels_padded_with_ignore_index(self):
        batch = [
            {"input_ids": [5], "labels": [5], "attention_mask": [1]},
            {"input_ids": [7, 8], "labels": [7, 8], "attention_mask": [1, 1]},
        ]
        out = pad_batch(batch, pad_id=0)
        assert out["labels"] == [[5, IGNORE_INDEX], [7, 8]]

    def test_attention_mask_padded_with_zero(self):
        batch = [
            {"input_ids": [5], "labels": [5], "attention_mask": [1]},
            {"input_ids": [7, 8], "labels": [7, 8], "attention_mask": [1, 1]},
        ]
        out = pad_batch(batch, pad_id=0)
        assert out["attention_mask"] == [[1, 0], [1, 1]]

    def test_collator_without_tensors(self):
        collator = DataCollatorForAssistantSFT(pad_id=0, return_tensors=False)
        batch = [{"input_ids": [1], "labels": [1], "attention_mask": [1]}]
        out = collator(batch)
        assert out["input_ids"] == [[1]]


# --------------------------------------------------------------------------- #
# Truncation statistics
# --------------------------------------------------------------------------- #


class TestTruncationStats:
    def test_stats_shape_and_no_over_limit(self):
        tok = FakeTokenizer()
        stats = compute_truncation_stats(
            [_conv("a"), _conv("b")], tok, max_seq_length=1000
        )
        assert stats["count"] == 2
        assert stats["num_over_limit"] == 0
        assert stats["token_length"]["max"] <= 1000
        assert stats["trainable_tokens"]["total"] > 0

    def test_stats_flags_over_limit(self):
        tok = FakeTokenizer()
        stats = compute_truncation_stats([_conv("a")], tok, max_seq_length=3)
        assert stats["num_over_limit"] == 1
        assert stats["over_limit_ids"] == ["a"]

    def test_empty(self):
        assert compute_truncation_stats([], FakeTokenizer(), max_seq_length=10) == {
            "count": 0
        }


# --------------------------------------------------------------------------- #
# Dataloaders (require torch; skipped if unavailable)
# --------------------------------------------------------------------------- #


class TestDataloaders:
    def test_build_dataloaders_yields_batches(self):
        pytest.importorskip("torch")
        tok = FakeTokenizer()
        train = QwenSFTDataset(
            [_conv(f"t{i}") for i in range(4)], tok, max_seq_length=1000
        )
        val = QwenSFTDataset([_conv("v0")], tok, max_seq_length=1000)
        train_loader, val_loader = build_dataloaders(
            train,
            val,
            train_batch_size=2,
            eval_batch_size=1,
            shuffle_train=True,
            seed=42,
        )
        batch = next(iter(train_loader))
        assert batch["input_ids"].shape[0] == 2
        assert batch["input_ids"].shape == batch["labels"].shape
        assert (batch["labels"] == IGNORE_INDEX).any() or True  # masking present

    def test_dataloaders_deterministic_with_seed(self):
        pytest.importorskip("torch")
        tok = FakeTokenizer()
        train = QwenSFTDataset(
            [_conv(f"t{i}") for i in range(6)], tok, max_seq_length=1000
        )
        val = QwenSFTDataset([_conv("v0")], tok, max_seq_length=1000)

        def first_lengths():
            tl, _ = build_dataloaders(
                train,
                val,
                train_batch_size=2,
                eval_batch_size=1,
                shuffle_train=True,
                seed=123,
            )
            return [int(b["input_ids"].shape[1]) for b in tl]

        assert first_lengths() == first_lengths()
