"""A deterministic, dependency-free tokenizer for tests.

Implements :class:`vedaz.chat_format.TokenizerProtocol` so the whole conversion
layer can be tested offline with **no model download** and no ``transformers``.

It is a simple reversible word/space/newline tokenizer:
    * ``<|im_start|>`` -> id 1, ``<|im_end|>`` -> id 2, pad -> id 0.
    * ordinary text is split into ``\\n`` and whitespace-delimited chunks, each
      mapped to a stable id >= 1000 (assigned on first sight).

Predictable token counts make masking/truncation assertions exact.
"""

from __future__ import annotations

import re

_SPLIT = re.compile(r"\n| +|[^\s]+")


class FakeTokenizer:
    """Minimal deterministic tokenizer implementing TokenizerProtocol."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._next = 1000  # ordinary token ids start here; specials are 0..2

    @property
    def im_start_id(self) -> int:
        return 1

    @property
    def im_end_id(self) -> int:
        return 2

    @property
    def pad_id(self) -> int:
        return 0

    def encode_ordinary(self, text: str) -> list[int]:
        if text == "":
            return []
        ids: list[int] = []
        for chunk in _SPLIT.findall(text):
            if chunk not in self._vocab:
                self._vocab[chunk] = self._next
                self._next += 1
            ids.append(self._vocab[chunk])
        return ids
