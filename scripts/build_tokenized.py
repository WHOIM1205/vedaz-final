#!/usr/bin/env python3
"""CLI for Module 2 — build Qwen-ready tokenized samples + truncation report.

Loads the clean JSONL (Module 1), applies Qwen ChatML formatting with
assistant-only masking, and reports token-length / truncation statistics using
the **real** Qwen tokenizer.

Downloads only tokenizer files (never model weights). If ``transformers`` is not
installed (e.g. before the training module is set up), it exits with clear
guidance rather than failing cryptically — the conversion logic itself is fully
exercised by the unit tests with a deterministic stub tokenizer.

Usage:
    python scripts/build_tokenized.py                 # uses config/data_config.yaml
    python scripts/build_tokenized.py --config x.yaml
    python scripts/build_tokenized.py --peek 1        # print one masked sample
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from vedaz.chat_format import (  # noqa: E402
    IGNORE_INDEX,
    build_input_and_labels,
    load_qwen_tokenizer,
    render_chatml,
)
from vedaz.dataset import (  # noqa: E402
    QwenSFTDataset,
    compute_truncation_stats,
    load_jsonl,
)


def _load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _print_stats(tag: str, stats: dict) -> None:
    if not stats.get("count"):
        print(f"  [{tag}] (empty)")
        return
    tl = stats["token_length"]
    tt = stats["trainable_tokens"]
    print(
        f"  [{tag}] n={stats['count']}  "
        f"tokens min/p50/p90/max = {tl['min']}/{tl['p50']}/{tl['p90']}/{tl['max']}  "
        f"(limit {stats['max_seq_length']})"
    )
    print(
        f"        over-limit: {stats['num_over_limit']}  {stats['over_limit_ids'] or ''}"
    )
    print(
        f"        trainable (assistant) tokens: total={tt['total']} mean/sample={tt['mean']}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Qwen tokenized samples.")
    parser.add_argument(
        "--config", default=str(_REPO_ROOT / "config" / "data_config.yaml")
    )
    parser.add_argument(
        "--peek",
        type=int,
        default=0,
        help="Print N masked sample(s) for inspection and exit.",
    )
    args = parser.parse_args(argv)

    cfg = _load_config(Path(args.config))
    train = load_jsonl(str(_REPO_ROOT / cfg["paths"]["train_jsonl"]))
    val = load_jsonl(str(_REPO_ROOT / cfg["paths"]["val_jsonl"]))

    try:
        tokenizer = load_qwen_tokenizer(cfg["model_id"])
    except ImportError as exc:
        print("=" * 68)
        print("  Real tokenizer unavailable in this environment.")
        print(f"  {exc}")
        print("  The conversion logic is verified offline by the unit tests")
        print("  (tests/test_chat_format.py, tests/test_dataset.py).")
        print("=" * 68)
        return 2

    max_len = cfg["max_seq_length"]
    policy = cfg["truncation_policy"]
    mask_only = cfg["masking"]["train_on_assistant_only"]

    if args.peek:
        for conv in train[: args.peek]:
            ids, labels = build_input_and_labels(
                conv["messages"], tokenizer, train_on_assistant_only=mask_only
            )
            trained = sum(1 for x in labels if x != IGNORE_INDEX)
            print("-" * 68)
            print(f"id={conv['id']}  tokens={len(ids)}  trained(assistant)={trained}")
            print(render_chatml(conv["messages"])[:400], "...")
        return 0

    train_stats = compute_truncation_stats(
        train, tokenizer, max_seq_length=max_len, train_on_assistant_only=mask_only
    )
    val_stats = compute_truncation_stats(
        val, tokenizer, max_seq_length=max_len, train_on_assistant_only=mask_only
    )

    # Exercise the full dataset build (applies the truncation policy).
    train_ds = QwenSFTDataset(
        train,
        tokenizer,
        max_seq_length=max_len,
        truncation_policy=policy,
        train_on_assistant_only=mask_only,
    )
    val_ds = QwenSFTDataset(
        val,
        tokenizer,
        max_seq_length=max_len,
        truncation_policy=policy,
        train_on_assistant_only=mask_only,
    )

    print("\n" + "=" * 68)
    print("  VEDAZ TOKENIZATION — TRUNCATION REPORT")
    print("=" * 68)
    _print_stats("train", train_stats)
    _print_stats("val  ", val_stats)
    print(
        f"\n  policy='{policy}'  ->  train kept {len(train_ds)}/{len(train)} "
        f"(dropped {train_ds.dropped_ids}), val kept {len(val_ds)}/{len(val)}"
    )
    print("=" * 68 + "\n")

    report = {
        "model_id": cfg["model_id"],
        "max_seq_length": max_len,
        "truncation_policy": policy,
        "train": train_stats,
        "val": val_stats,
        "kept": {"train": len(train_ds), "val": len(val_ds)},
        "dropped_ids": {"train": train_ds.dropped_ids, "val": val_ds.dropped_ids},
    }
    out = _REPO_ROOT / cfg["paths"]["tokenized_report_out"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(f"Wrote {out.relative_to(_REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
