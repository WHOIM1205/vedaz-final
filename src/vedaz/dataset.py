"""Dataset, collator, dataloaders, and truncation statistics for Qwen SFT.

Consumes the clean JSONL from Module 1 and the encoding logic from
:mod:`vedaz.chat_format`, producing tokenized, assistant-masked samples plus the
plumbing needed to feed a trainer in Module 3.

Everything here is framework-agnostic and offline-testable: the dataset stores
plain Python lists, the collator's padding logic is pure Python, and ``torch`` is
imported **lazily** only when actual :class:`~torch.utils.data.DataLoader`
objects are requested. No model is downloaded.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable

from vedaz.chat_format import (
    IGNORE_INDEX,
    TokenizedSample,
    TokenizerProtocol,
    build_input_and_labels,
    encode_conversation,
)

# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_jsonl(path: str) -> list[dict]:
    """Load a JSONL file of conversation objects."""
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class QwenSFTDataset:
    """Map-style dataset of tokenized, assistant-masked conversations.

    Encoding happens eagerly in ``__init__`` (the dataset is tiny), which makes
    truncation accounting deterministic and keeps ``__getitem__`` trivial. The
    class is plain (not a ``torch.utils.data.Dataset``) but duck-types correctly
    for :class:`torch.utils.data.DataLoader`.

    Attributes:
        samples: Retained :class:`TokenizedSample` objects.
        num_truncated: Count of samples truncated (non-"drop" policies).
        dropped_ids: Conversation ids discarded by the "drop" policy.
    """

    def __init__(
        self,
        conversations: list[dict],
        tokenizer: TokenizerProtocol,
        *,
        max_seq_length: int,
        truncation_policy: str = "drop",
        train_on_assistant_only: bool = True,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.samples: list[TokenizedSample] = []
        self.num_truncated = 0
        self.dropped_ids: list[str | None] = []

        for conv in conversations:
            sample = encode_conversation(
                conv,
                tokenizer,
                max_seq_length=max_seq_length,
                truncation_policy=truncation_policy,
                train_on_assistant_only=train_on_assistant_only,
            )
            if sample is None:
                self.dropped_ids.append(conv.get("id"))
                continue
            if sample.truncated:
                self.num_truncated += 1
            self.samples.append(sample)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        s = self.samples[idx]
        return {
            "input_ids": s.input_ids,
            "labels": s.labels,
            "attention_mask": s.attention_mask,
        }


# ---------------------------------------------------------------------------
# Collation (pure-Python padding; torch tensors only at the edge)
# ---------------------------------------------------------------------------


def pad_batch(
    batch: list[dict[str, list[int]]], pad_id: int
) -> dict[str, list[list[int]]]:
    """Right-pad a batch to its longest sequence.

    ``input_ids`` are padded with ``pad_id``, ``labels`` with
    :data:`~vedaz.chat_format.IGNORE_INDEX` (so padding never contributes to the
    loss), and ``attention_mask`` with 0 (so padding is not attended to).

    Returns a dict of equal-length list-of-lists — pure Python, no torch.
    """
    max_len = max(len(item["input_ids"]) for item in batch)
    out: dict[str, list[list[int]]] = {
        "input_ids": [],
        "labels": [],
        "attention_mask": [],
    }
    for item in batch:
        n_pad = max_len - len(item["input_ids"])
        out["input_ids"].append(item["input_ids"] + [pad_id] * n_pad)
        out["labels"].append(item["labels"] + [IGNORE_INDEX] * n_pad)
        out["attention_mask"].append(item["attention_mask"] + [0] * n_pad)
    return out


@dataclass
class DataCollatorForAssistantSFT:
    """Collator that pads a batch and (optionally) returns torch tensors.

    Callable, matching the interface expected by ``torch.utils.data.DataLoader``.
    """

    pad_id: int
    return_tensors: bool = True

    def __call__(self, batch: list[dict[str, list[int]]]) -> dict[str, Any]:
        padded = pad_batch(batch, self.pad_id)
        if not self.return_tensors:
            return padded
        import torch  # lazy: only needed when actually feeding a model

        return {k: torch.tensor(v, dtype=torch.long) for k, v in padded.items()}


# ---------------------------------------------------------------------------
# Dataloaders (lazy torch)
# ---------------------------------------------------------------------------


def build_dataloaders(
    train_dataset: QwenSFTDataset,
    val_dataset: QwenSFTDataset,
    *,
    train_batch_size: int,
    eval_batch_size: int,
    shuffle_train: bool,
    seed: int,
):
    """Build ``(train_loader, val_loader)`` torch DataLoaders.

    Imports ``torch`` lazily so this module is usable/testable without it. The
    training loader shuffles with a seeded generator for reproducibility; the
    validation loader never shuffles.

    Raises:
        ImportError: If ``torch`` is not installed.
    """
    try:
        import torch
        from torch.utils.data import DataLoader
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "torch is required to build DataLoaders (added in the training "
            "module's requirements). The dataset/collator logic works without it."
        ) from exc

    collator = DataCollatorForAssistantSFT(pad_id=train_dataset.tokenizer.pad_id)
    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=shuffle_train,
        collate_fn=collator,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        collate_fn=collator,
    )
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Truncation statistics
# ---------------------------------------------------------------------------


def _percentile(sorted_vals: list[int], q: float) -> int:
    """Nearest-rank percentile of a pre-sorted list."""
    if not sorted_vals:
        return 0
    k = max(0, min(len(sorted_vals) - 1, round(q / 100 * (len(sorted_vals) - 1))))
    return sorted_vals[k]


def compute_truncation_stats(
    conversations: Iterable[dict],
    tokenizer: TokenizerProtocol,
    *,
    max_seq_length: int,
    train_on_assistant_only: bool = True,
) -> dict[str, Any]:
    """Compute token-length statistics and how many samples exceed the limit.

    Lengths are measured on the fully rendered, masked sequence **before**
    truncation, so the report reveals the true distribution and any risk.

    Returns:
        A JSON-serializable dict with the length distribution, the number/ids of
        conversations exceeding ``max_seq_length``, and the count of trainable
        (assistant) label tokens.
    """
    lengths: list[int] = []
    trainable_token_counts: list[int] = []
    over_limit_ids: list[str | None] = []

    for conv in conversations:
        input_ids, labels = build_input_and_labels(
            conv["messages"],
            tokenizer,
            train_on_assistant_only=train_on_assistant_only,
        )
        lengths.append(len(input_ids))
        trainable_token_counts.append(sum(1 for x in labels if x != IGNORE_INDEX))
        if len(input_ids) > max_seq_length:
            over_limit_ids.append(conv.get("id"))

    if not lengths:
        return {"count": 0}

    sl = sorted(lengths)
    return {
        "count": len(lengths),
        "max_seq_length": max_seq_length,
        "token_length": {
            "min": sl[0],
            "max": sl[-1],
            "mean": round(sum(sl) / len(sl), 1),
            "p50": _percentile(sl, 50),
            "p90": _percentile(sl, 90),
            "p99": _percentile(sl, 99),
        },
        "num_over_limit": len(over_limit_ids),
        "over_limit_ids": over_limit_ids,
        "trainable_tokens": {
            "min": min(trainable_token_counts),
            "max": max(trainable_token_counts),
            "mean": round(sum(trainable_token_counts) / len(trainable_token_counts), 1),
            "total": sum(trainable_token_counts),
        },
    }
