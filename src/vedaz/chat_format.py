"""Qwen (ChatML) formatting and assistant-only loss masking.

This module converts a validated conversation (list of role/content messages)
into ``(input_ids, labels)`` ready for causal-LM SFT, using Qwen2.5's ChatML
format:

    <|im_start|>system
    {system}<|im_end|>
    <|im_start|>user
    {user}<|im_end|>
    <|im_start|>assistant
    {assistant}<|im_end|>

Two properties make this module portable and testable **without downloading any
model**:

    1. The ChatML structure is rendered natively (pure Python).
    2. Tokenization is delegated to an injected object implementing
       :class:`TokenizerProtocol`. Tests pass a deterministic fake tokenizer;
       real runs pass an adapter around the HF Qwen tokenizer
       (:func:`load_qwen_tokenizer`).

Masking policy (assistant-only):
    * Everything up to and including each assistant header
      ``<|im_start|>assistant\\n`` is masked (label ``-100``).
    * The assistant **content** and its closing ``<|im_end|>`` are trained.
    * System and user turns are always masked.
    * Segment boundaries fall on the atomic special tokens ``<|im_start|>`` /
      ``<|im_end|>`` and on ``\\n``, which are natural BPE merge barriers, so
      segment-wise encoding is faithful.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

IGNORE_INDEX = -100  # standard "ignore this position" label for CrossEntropyLoss

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"


@runtime_checkable
class TokenizerProtocol(Protocol):
    """Minimal tokenizer interface this module depends on.

    Deliberately tiny so a fake tokenizer (tests) and the real Qwen tokenizer
    (runtime) are interchangeable.
    """

    @property
    def im_start_id(self) -> int:
        """Token id of the atomic ``<|im_start|>`` special token."""

    @property
    def im_end_id(self) -> int:
        """Token id of the atomic ``<|im_end|>`` special token."""

    @property
    def pad_id(self) -> int:
        """Token id used for right-padding batches."""

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode plain text to ids **without** adding any special tokens."""


@dataclass
class TokenizedSample:
    """A single tokenized conversation."""

    input_ids: list[int]
    labels: list[int]
    attention_mask: list[int]
    truncated: bool
    conv_id: str | None = None

    def __len__(self) -> int:
        return len(self.input_ids)


# ---------------------------------------------------------------------------
# Native ChatML rendering (human-readable; used for inspection + parity checks)
# ---------------------------------------------------------------------------


def render_chatml(
    messages: list[dict[str, str]], add_generation_prompt: bool = False
) -> str:
    """Render messages to the exact Qwen ChatML string.

    Args:
        messages: Role/content dicts.
        add_generation_prompt: If True, append a trailing ``<|im_start|>assistant\\n``
            (the inference-time cue). Used to demonstrate train/inference parity.

    Returns:
        The ChatML-formatted string.
    """
    parts = [f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n" for m in messages]
    if add_generation_prompt:
        parts.append(f"{IM_START}assistant\n")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Tokenization + assistant-only masking
# ---------------------------------------------------------------------------


def build_input_and_labels(
    messages: list[dict[str, str]],
    tokenizer: TokenizerProtocol,
    *,
    train_on_assistant_only: bool = True,
) -> tuple[list[int], list[int]]:
    """Tokenize a conversation and build assistant-only masked labels.

    For each message the tokens are assembled as four segments::

        header : <|im_start|> + "{role}\\n"     -> always masked
        body   : "{content}"                     -> trained iff assistant
        end    : <|im_end|>                      -> trained iff assistant
        sep    : "\\n"                            -> always masked

    Args:
        messages: Validated role/content messages.
        tokenizer: Object implementing :class:`TokenizerProtocol`.
        train_on_assistant_only: If False, every non-structural token is trained
            (kept for ablation; the pipeline default is True).

    Returns:
        ``(input_ids, labels)`` of equal length. In ``labels`` every masked
        position holds :data:`IGNORE_INDEX`; trained positions hold the token id.
    """
    input_ids: list[int] = []
    labels: list[int] = []

    def extend(ids: list[int], trainable: bool) -> None:
        input_ids.extend(ids)
        labels.extend(ids if trainable else [IGNORE_INDEX] * len(ids))

    for m in messages:
        role, content = m["role"], m["content"]
        is_assistant = role == "assistant"
        trainable = is_assistant or not train_on_assistant_only

        header = [tokenizer.im_start_id] + tokenizer.encode_ordinary(f"{role}\n")
        body = tokenizer.encode_ordinary(content)
        end = [tokenizer.im_end_id]
        sep = tokenizer.encode_ordinary("\n")

        extend(header, trainable=False)  # header is the fixed cue, never trained
        extend(body, trainable=trainable)  # the response text
        extend(end, trainable=trainable)  # teach the model to STOP
        extend(sep, trainable=False)  # structural separator

    return input_ids, labels


def apply_truncation(
    input_ids: list[int],
    labels: list[int],
    max_seq_length: int,
    policy: str,
) -> tuple[list[int], list[int], bool] | None:
    """Apply the configured truncation policy.

    Returns:
        ``(input_ids, labels, was_truncated)`` — or ``None`` when the policy is
        ``"drop"`` and the sample is over length (signal to discard it).

    Raises:
        ValueError: On an unknown policy.
    """
    if len(input_ids) <= max_seq_length:
        return input_ids, labels, False

    if policy == "drop":
        return None
    if policy == "right":
        return input_ids[:max_seq_length], labels[:max_seq_length], True
    if policy == "left":
        return input_ids[-max_seq_length:], labels[-max_seq_length:], True
    raise ValueError(f"Unknown truncation_policy: {policy!r}")


def encode_conversation(
    conversation: dict,
    tokenizer: TokenizerProtocol,
    *,
    max_seq_length: int,
    truncation_policy: str = "drop",
    train_on_assistant_only: bool = True,
) -> TokenizedSample | None:
    """Full single-conversation encoding: render -> mask -> truncate.

    Returns:
        A :class:`TokenizedSample`, or ``None`` if the sample was dropped by the
        ``"drop"`` truncation policy.
    """
    input_ids, labels = build_input_and_labels(
        conversation["messages"],
        tokenizer,
        train_on_assistant_only=train_on_assistant_only,
    )
    result = apply_truncation(input_ids, labels, max_seq_length, truncation_policy)
    if result is None:
        return None
    input_ids, labels, truncated = result
    return TokenizedSample(
        input_ids=input_ids,
        labels=labels,
        attention_mask=[1] * len(input_ids),
        truncated=truncated,
        conv_id=conversation.get("id"),
    )


# ---------------------------------------------------------------------------
# Real Qwen tokenizer adapter (lazy import; NOT used in tests)
# ---------------------------------------------------------------------------


class HFQwenTokenizerAdapter:
    """Adapts a Hugging Face Qwen tokenizer to :class:`TokenizerProtocol`.

    Wraps ``transformers.AutoTokenizer`` so the rest of the pipeline never
    depends on ``transformers`` directly. Instantiated only in real runs
    (Module 3); importing this class does not import ``transformers``.
    """

    def __init__(self, hf_tokenizer) -> None:
        self._tok = hf_tokenizer
        self._im_start = hf_tokenizer.convert_tokens_to_ids(IM_START)
        self._im_end = hf_tokenizer.convert_tokens_to_ids(IM_END)
        pad = hf_tokenizer.pad_token_id
        self._pad = pad if pad is not None else hf_tokenizer.eos_token_id

    @property
    def im_start_id(self) -> int:
        return self._im_start

    @property
    def im_end_id(self) -> int:
        return self._im_end

    @property
    def pad_id(self) -> int:
        return self._pad

    @property
    def hf_tokenizer(self):
        """The underlying Hugging Face tokenizer (for the Trainer / saving)."""
        return self._tok

    def encode_ordinary(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False)


def load_qwen_tokenizer(model_id: str) -> HFQwenTokenizerAdapter:
    """Load the real Qwen tokenizer and wrap it in the protocol adapter.

    Lazily imports ``transformers`` so preprocessing/tokenization logic and its
    tests never require the dependency. Downloads only tokenizer files (vocab,
    merges, config) — never model weights.

    Raises:
        ImportError: If ``transformers`` is not installed, with guidance.
    """
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "transformers is required to load the real Qwen tokenizer. "
            "Install it (added in the training module's requirements) or use a "
            "TokenizerProtocol stub. This does not download model weights."
        ) from exc
    hf_tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    return HFQwenTokenizerAdapter(hf_tok)
