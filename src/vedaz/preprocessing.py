"""Preprocessing pipeline for the Vedaz conversation dataset.

The raw file provided for the assessment is **not** valid JSON and **not** valid
JSONL: it is a stream of JSON objects with mixed formatting (some minified on a
single line, some pretty-printed across many lines) that are separated by commas
in some places and by nothing in others. `json.load` and line-based parsing both
fail on it.

This module recovers the data safely and turns it into a clean, deduplicated,
validated, Unicode-normalized, stratified train/val split — with a full run
report. Every function here is pure (no I/O) except the thin `read_*`/`write_*`
helpers and the `run_pipeline` orchestrator, which keeps the logic unit-testable.

Design goals:
    * Fail loudly on structurally broken conversations, but never crash on the
      quirky *container* format.
    * Deterministic and reproducible: identical (raw file + config + seed) always
      yields byte-identical outputs.
    * Zero heavy ML dependencies (no torch/transformers) so preprocessing is fast
      and trivially testable in CI.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

# A single chat message, e.g. {"role": "user", "content": "..."}.
Message = dict[str, str]
# A conversation object as it lives in the raw file / after normalization.
Conversation = dict[str, Any]


@dataclass
class ValidationConfig:
    """Rules a conversation must satisfy to enter the training set."""

    allowed_roles: tuple[str, ...] = ("system", "assistant", "user")
    require_system_first: bool = True
    require_assistant_last: bool = True
    require_strict_alternation: bool = True
    min_messages: int = 3


@dataclass
class NormalizationConfig:
    """How raw text is canonicalized before hashing / writing."""

    unicode_form: str = "NFC"
    strip_outer_whitespace: bool = True
    normalize_newlines: bool = True


@dataclass
class SplitConfig:
    """Train/validation split behaviour."""

    val_ratio: float = 0.10
    stratify_by: str = "language"
    min_val_per_stratum: int = 1


@dataclass
class DropRecord:
    """Why a single conversation was rejected — surfaced in the report."""

    index: int
    conv_id: str | None
    reason: str


@dataclass
class PipelineResult:
    """Everything a caller (CLI or test) needs after a run."""

    train: list[Conversation]
    val: list[Conversation]
    report: dict[str, Any]
    dropped: list[DropRecord] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 1. Robust parsing of the malformed container
# ---------------------------------------------------------------------------


def parse_concatenated_json(raw: str) -> list[Conversation]:
    """Parse a stream of concatenated JSON objects into a list.

    Uses :meth:`json.JSONDecoder.raw_decode` to consume one value at a time,
    skipping any whitespace or comma separators between objects. This tolerates
    all three shapes seen in the wild: minified one-per-line, pretty-printed
    multi-line, and comma-separated (array-like without the enclosing brackets).

    Args:
        raw: Full text content of the raw dataset file.

    Returns:
        The decoded conversation objects, in file order.

    Raises:
        ValueError: If a genuine (non-separator) syntax error is encountered,
            with the character offset for debugging.
    """
    decoder = json.JSONDecoder()
    objects: list[Conversation] = []
    idx, n = 0, len(raw)
    # Characters that legitimately sit *between* objects in this file.
    separators = " \t\r\n,﻿"

    while idx < n:
        while idx < n and raw[idx] in separators:
            idx += 1
        if idx >= n:
            break
        try:
            obj, end = decoder.raw_decode(raw, idx)
        except json.JSONDecodeError as exc:  # pragma: no cover - defensive
            raise ValueError(
                f"Unrecoverable JSON syntax error at char {idx}: {exc}"
            ) from exc
        objects.append(obj)
        idx = end

    return objects


def read_raw_file(path: str) -> list[Conversation]:
    """Read and parse the raw dataset file from disk."""
    with open(path, "r", encoding="utf-8") as fh:
        return parse_concatenated_json(fh.read())


# ---------------------------------------------------------------------------
# 2. Unicode / text normalization
# ---------------------------------------------------------------------------


def normalize_text(text: str, cfg: NormalizationConfig) -> str:
    """Canonicalize a single content string.

    NFC normalization is essential for Devanagari and code-mixed Hinglish: the
    same visible string can otherwise carry different code-point sequences,
    which would defeat deduplication and confuse the tokenizer.
    """
    if cfg.normalize_newlines:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize(cfg.unicode_form, text)
    if cfg.strip_outer_whitespace:
        text = text.strip()
    return text


def normalize_conversation(
    conv: Conversation, cfg: NormalizationConfig
) -> Conversation:
    """Return a copy of ``conv`` with all message content normalized.

    Non-message metadata (``id``, ``tags``) is preserved untouched.
    """
    messages = [
        {"role": m["role"], "content": normalize_text(m["content"], cfg)}
        for m in conv.get("messages", [])
    ]
    out: Conversation = {"messages": messages}
    if "id" in conv:
        out["id"] = conv["id"]
    if "tags" in conv:
        out["tags"] = conv["tags"]
    return out


# ---------------------------------------------------------------------------
# 3. Structural validation
# ---------------------------------------------------------------------------


def validate_conversation(conv: Conversation, cfg: ValidationConfig) -> str | None:
    """Check a conversation against the structural rules.

    Returns:
        ``None`` if the conversation is valid, otherwise a short human-readable
        reason string describing the first rule it violates.
    """
    messages = conv.get("messages")
    if not isinstance(messages, list) or not messages:
        return "missing or empty 'messages'"

    for i, m in enumerate(messages):
        if not isinstance(m, dict) or "role" not in m or "content" not in m:
            return f"message {i} missing role/content"
        if m["role"] not in cfg.allowed_roles:
            return f"message {i} has disallowed role '{m['role']}'"
        if not isinstance(m["content"], str) or not m["content"].strip():
            return f"message {i} has empty content"

    if len(messages) < cfg.min_messages:
        return f"only {len(messages)} messages (< {cfg.min_messages})"

    roles = [m["role"] for m in messages]

    if cfg.require_system_first and roles[0] != "system":
        return "does not start with a system message"

    if cfg.require_assistant_last and roles[-1] != "assistant":
        return "does not end with an assistant message"

    if cfg.require_strict_alternation:
        # After an optional leading system turn, roles must alternate
        # user, assistant, user, assistant, ...
        body = roles[1:] if roles[0] == "system" else roles
        expected = ["user" if i % 2 == 0 else "assistant" for i in range(len(body))]
        if body != expected:
            return "user/assistant turns do not strictly alternate"

    return None


# ---------------------------------------------------------------------------
# 4. Deduplication
# ---------------------------------------------------------------------------


def conversation_fingerprint(conv: Conversation) -> str:
    """Stable content hash of a conversation (role + content sequence).

    Metadata (``id``/``tags``) is intentionally excluded so that two objects
    with identical dialogue but different/absent ids are still recognized as
    duplicates. Assumes content is already normalized.
    """
    payload = "\n".join(f"{m['role']}\x1f{m['content']}" for m in conv["messages"])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def deduplicate(
    convs: list[Conversation],
) -> tuple[list[Conversation], list[DropRecord]]:
    """Remove exact-duplicate conversations, keeping the first occurrence.

    Returns the unique conversations (in original order) and a list of
    :class:`DropRecord` entries for every duplicate removed.
    """
    seen: dict[str, int] = {}
    unique: list[Conversation] = []
    dropped: list[DropRecord] = []
    for i, conv in enumerate(convs):
        fp = conversation_fingerprint(conv)
        if fp in seen:
            dropped.append(
                DropRecord(
                    index=i,
                    conv_id=conv.get("id"),
                    reason=f"duplicate of conversation #{seen[fp]}",
                )
            )
        else:
            seen[fp] = i
            unique.append(conv)
    return unique, dropped


# ---------------------------------------------------------------------------
# 5. Language detection (for stratification + metadata)
# ---------------------------------------------------------------------------

_DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
# Common romanized-Hindi markers that distinguish Hinglish from English.
_HINGLISH_MARKERS = {
    "hai",
    "hai",
    "kya",
    "nahi",
    "nahin",
    "mujhe",
    "mera",
    "meri",
    "aap",
    "kaise",
    "karo",
    "karu",
    "karun",
    "bata",
    "batao",
    "kar",
    "ka",
    "ki",
    "ke",
    "ko",
    "kyun",
    "kyu",
    "acha",
    "accha",
    "theek",
    "thik",
    "chahiye",
    "raha",
    "rahi",
    "hoga",
    "hogi",
    "kab",
    "kaun",
    "kaam",
    "paisa",
    "shaadi",
    "jaana",
    "kuch",
}


def classify_language(text: str) -> str:
    """Classify an arbitrary text string as ``hi``, ``hinglish`` or ``en``.

    Priority:
        1. Any Devanagari  -> ``hi``.
        2. >=2 romanized-Hindi marker tokens -> ``hinglish``.
        3. Otherwise       -> ``en``.

    Shared by preprocessing (stratification) and evaluation (language mirroring)
    so both use one consistent heuristic.
    """
    if _DEVANAGARI_RE.search(text):
        return "hi"
    tokens = re.findall(r"[a-z]+", text.lower())
    marker_hits = sum(1 for t in tokens if t in _HINGLISH_MARKERS)
    if marker_hits >= 2:
        return "hinglish"
    return "en"


def detect_language(conv: Conversation) -> str:
    """Classify a conversation by its *user* turns (the incoming query language).

    Driven by the user text, which is what matters for balancing the eval set.
    Delegates the per-string heuristic to :func:`classify_language`.
    """
    user_text = " ".join(m["content"] for m in conv["messages"] if m["role"] == "user")
    return classify_language(user_text)


# ---------------------------------------------------------------------------
# 6. Metadata completion (id / tags / language)
# ---------------------------------------------------------------------------


def _slugify(text: str, max_words: int = 4) -> str:
    """Make a short, filesystem/id-safe slug from free text."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return "-".join(words[:max_words]) or "conv"


def complete_metadata(convs: list[Conversation]) -> list[Conversation]:
    """Fill in missing ``id``/``tags`` and attach a ``language`` field.

    Existing ``id``/``tags`` are preserved. Synthesized ids are deterministic
    (index + slug of the first user message) so re-running is stable. The
    detected language is always added (and appended to tags if absent) so the
    splitter can stratify on it.
    """
    completed: list[Conversation] = []
    for i, conv in enumerate(convs):
        out = dict(conv)
        language = detect_language(conv)
        out["language"] = language

        if not out.get("id"):
            first_user = next(
                (m["content"] for m in conv["messages"] if m["role"] == "user"),
                "",
            )
            out["id"] = f"conv_{i:03d}_{_slugify(first_user)}"

        tags = list(out.get("tags", []))
        if language not in tags:
            tags.append(language)
        out["tags"] = tags

        completed.append(out)
    return completed


# ---------------------------------------------------------------------------
# 7. Stratified train/val split
# ---------------------------------------------------------------------------


def stratified_split(
    convs: list[Conversation], cfg: SplitConfig, seed: int
) -> tuple[list[Conversation], list[Conversation]]:
    """Split into (train, val), keeping language proportions balanced.

    The split is deterministic given ``seed``. Within each stratum the number of
    validation items is ``round(n * val_ratio)`` but at least
    ``min_val_per_stratum`` (capped so at least one item always remains in
    train). Shuffling uses a seeded :class:`random.Random` local to this call so
    global RNG state is never touched.
    """
    import random

    rng = random.Random(seed)

    # Bucket by stratum key, preserving determinism via sorted keys.
    buckets: dict[str, list[Conversation]] = {}
    for conv in convs:
        key = str(conv.get(cfg.stratify_by, "unknown"))
        buckets.setdefault(key, []).append(conv)

    train: list[Conversation] = []
    val: list[Conversation] = []
    for key in sorted(buckets):
        items = buckets[key][:]
        rng.shuffle(items)
        n = len(items)
        n_val = round(n * cfg.val_ratio)
        n_val = max(n_val, cfg.min_val_per_stratum)
        n_val = min(n_val, n - 1) if n > 1 else 0  # always keep >=1 in train
        val.extend(items[:n_val])
        train.extend(items[n_val:])

    # Stable, reproducible ordering of the final files.
    train.sort(key=lambda c: c["id"])
    val.sort(key=lambda c: c["id"])
    return train, val


# ---------------------------------------------------------------------------
# 8. Statistics / report
# ---------------------------------------------------------------------------


def _language_distribution(convs: Iterable[Conversation]) -> dict[str, int]:
    dist: dict[str, int] = {}
    for c in convs:
        dist[c["language"]] = dist.get(c["language"], 0) + 1
    return dict(sorted(dist.items()))


def _turn_distribution(convs: Iterable[Conversation]) -> dict[str, int]:
    dist: dict[str, int] = {}
    for c in convs:
        # number of user->assistant exchanges
        turns = sum(1 for m in c["messages"] if m["role"] == "assistant")
        dist[str(turns)] = dist.get(str(turns), 0) + 1
    return dict(sorted(dist.items(), key=lambda kv: int(kv[0])))


def compute_statistics(
    convs: list[Conversation], chars_per_token: float
) -> dict[str, Any]:
    """Aggregate descriptive statistics over a set of conversations."""
    if not convs:
        return {"count": 0}

    def conv_chars(c: Conversation) -> int:
        return sum(len(m["content"]) for m in c["messages"])

    char_lengths = [conv_chars(c) for c in convs]
    est_tokens = [round(x / chars_per_token) for x in char_lengths]
    assistant_lens = [
        len(m["content"])
        for c in convs
        for m in c["messages"]
        if m["role"] == "assistant"
    ]
    return {
        "count": len(convs),
        "language_distribution": _language_distribution(convs),
        "turn_distribution": _turn_distribution(convs),
        "chars_per_conversation": {
            "min": min(char_lengths),
            "max": max(char_lengths),
            "mean": round(sum(char_lengths) / len(char_lengths), 1),
        },
        "est_tokens_per_conversation": {
            "min": min(est_tokens),
            "max": max(est_tokens),
            "mean": round(sum(est_tokens) / len(est_tokens), 1),
        },
        "assistant_reply_chars": {
            "min": min(assistant_lens),
            "max": max(assistant_lens),
            "mean": round(sum(assistant_lens) / len(assistant_lens), 1),
        },
    }


# ---------------------------------------------------------------------------
# 9. Orchestration + I/O
# ---------------------------------------------------------------------------


def run_pipeline(
    raw: list[Conversation],
    *,
    validation: ValidationConfig,
    normalization: NormalizationConfig,
    split: SplitConfig,
    seed: int,
    chars_per_token: float,
    raw_file_sha256: str | None = None,
) -> PipelineResult:
    """Run the full in-memory pipeline: normalize -> validate -> dedup ->
    complete metadata -> split -> report.

    Ordering rationale:
        1. **Normalize first** so validation and hashing see canonical text.
        2. **Validate** and drop malformed conversations (recorded).
        3. **Deduplicate** on normalized content (recorded).
        4. **Complete metadata** (ids/tags/language) on the survivors.
        5. **Split** stratified by language.

    Args:
        raw: Conversations as parsed from the raw file.
        validation/normalization/split: Behaviour configs.
        seed: RNG seed for the split.
        chars_per_token: Divisor for the heuristic token estimate.
        raw_file_sha256: Optional hash of the source file, embedded in the
            report for provenance.

    Returns:
        A :class:`PipelineResult` with train/val lists, dropped records, and a
        JSON-serializable report.
    """
    dropped: list[DropRecord] = []

    # 1. Normalize
    normalized = [normalize_conversation(c, normalization) for c in raw]

    # 2. Validate
    valid: list[Conversation] = []
    for i, conv in enumerate(normalized):
        reason = validate_conversation(conv, validation)
        if reason is None:
            valid.append(conv)
        else:
            dropped.append(DropRecord(index=i, conv_id=conv.get("id"), reason=reason))
    n_invalid = len(dropped)

    # 3. Deduplicate
    unique, dup_drops = deduplicate(valid)
    dropped.extend(dup_drops)

    # 4. Complete metadata
    completed = complete_metadata(unique)

    # 5. Split
    train, val = stratified_split(completed, split, seed)

    report = {
        "provenance": {
            "raw_file_sha256": raw_file_sha256,
            "seed": seed,
            "chars_per_token_estimate": chars_per_token,
        },
        "stages": {
            "raw_parsed": len(raw),
            "dropped_invalid": n_invalid,
            "dropped_duplicates": len(dup_drops),
            "unique_valid": len(unique),
            "train": len(train),
            "val": len(val),
        },
        "dropped_detail": [
            {"index": d.index, "id": d.conv_id, "reason": d.reason} for d in dropped
        ],
        "overall_statistics": compute_statistics(completed, chars_per_token),
        "train_statistics": compute_statistics(train, chars_per_token),
        "val_statistics": compute_statistics(val, chars_per_token),
    }

    return PipelineResult(train=train, val=val, report=report, dropped=dropped)


def write_jsonl(convs: list[Conversation], path: str) -> None:
    """Write conversations as JSONL (one compact object per line, UTF-8).

    ``ensure_ascii=False`` keeps Devanagari human-readable in the output files.
    Keys are sorted for byte-stable, diffable output.
    """
    with open(path, "w", encoding="utf-8") as fh:
        for conv in convs:
            fh.write(json.dumps(conv, ensure_ascii=False, sort_keys=True) + "\n")


def sha256_file(path: str) -> str:
    """Return the SHA-256 hex digest of a file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()
