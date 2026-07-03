#!/usr/bin/env python3
"""Reproducible raw-dataset inspection for the Vedaz assessment.

This script re-derives, from scratch, the facts used to design the pipeline:
the true object count, schema, role usage, metadata coverage, duplicates, and
language mix. It reads the *raw* file directly so the malformed-format handling
is exercised end-to-end.

Usage:
    python scripts/inspect_data.py [--path data/raw/chat_data.json]
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from vedaz.preprocessing import (  # noqa: E402
    conversation_fingerprint,
    detect_language,
    read_raw_file,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect the raw Vedaz dataset.")
    parser.add_argument("--path", default=str(_REPO_ROOT / "data/raw/chat_data.json"))
    args = parser.parse_args(argv)

    convs = read_raw_file(args.path)

    top_keys = Counter(k for c in convs for k in c)
    roles = Counter(m["role"] for c in convs for m in c["messages"])
    msg_keys = Counter(k for c in convs for m in c["messages"] for k in m)
    turn_counts = Counter(
        sum(1 for m in c["messages"] if m["role"] == "assistant") for c in convs
    )
    langs = Counter(detect_language(c) for c in convs)

    fingerprints = Counter(conversation_fingerprint(c) for c in convs)
    duplicates = sum(v - 1 for v in fingerprints.values() if v > 1)

    print("RAW DATASET INSPECTION")
    print("-" * 40)
    print(f"objects parsed        : {len(convs)}")
    print(f"unique conversations  : {len(fingerprints)}")
    print(f"exact duplicates      : {duplicates}")
    print(f"top-level key coverage: {dict(top_keys)}")
    print(f"message keys          : {dict(msg_keys)}")
    print(f"role counts           : {dict(roles)}")
    print(f"assistant-turns / conv: {dict(sorted(turn_counts.items()))}")
    print(f"language mix           : {dict(langs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
