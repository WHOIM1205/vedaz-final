#!/usr/bin/env python3
"""CLI entry point for Module 1 — dataset preprocessing.

Reads the malformed raw dataset and the YAML config, runs the full preprocessing
pipeline, writes ``train.jsonl`` / ``val.jsonl`` / ``preprocess_report.json``, and
prints a human-readable summary.

Usage:
    python scripts/preprocess.py                      # uses config/preprocess_config.yaml
    python scripts/preprocess.py --config path.yaml   # custom config
    python scripts/preprocess.py --dry-run            # compute + print, write nothing
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

# Make ``src`` importable whether run from the repo root or elsewhere.
_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from vedaz.preprocessing import (  # noqa: E402
    NormalizationConfig,
    SplitConfig,
    ValidationConfig,
    read_raw_file,
    run_pipeline,
    sha256_file,
    write_jsonl,
)


def _load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _build_configs(
    cfg: dict,
) -> tuple[ValidationConfig, NormalizationConfig, SplitConfig]:
    v = cfg["validation"]
    validation = ValidationConfig(
        allowed_roles=tuple(v["allowed_roles"]),
        require_system_first=v["require_system_first"],
        require_assistant_last=v["require_assistant_last"],
        require_strict_alternation=v["require_strict_alternation"],
        min_messages=v["min_messages"],
    )
    n = cfg["normalization"]
    normalization = NormalizationConfig(
        unicode_form=n["unicode_form"],
        strip_outer_whitespace=n["strip_outer_whitespace"],
        normalize_newlines=n["normalize_newlines"],
    )
    s = cfg["split"]
    split = SplitConfig(
        val_ratio=s["val_ratio"],
        stratify_by=s["stratify_by"],
        min_val_per_stratum=s["min_val_per_stratum"],
    )
    return validation, normalization, split


def _print_summary(report: dict) -> None:
    """Pretty-print the key statistics to stdout."""
    st = report["stages"]
    print("\n" + "=" * 68)
    print("  VEDAZ PREPROCESSING — SUMMARY")
    print("=" * 68)
    print(f"  raw objects parsed      : {st['raw_parsed']}")
    print(f"  dropped (invalid)       : {st['dropped_invalid']}")
    print(f"  dropped (duplicates)    : {st['dropped_duplicates']}")
    print(f"  unique & valid          : {st['unique_valid']}")
    print(f"  -> train / val          : {st['train']} / {st['val']}")

    def _dist(tag: str, block: dict) -> None:
        if block.get("count"):
            print(f"\n  {tag} language dist    : {block['language_distribution']}")
            print(f"  {tag} turn dist        : {block['turn_distribution']}")
            print(
                f"  {tag} est tokens (mean) : {block['est_tokens_per_conversation']['mean']}"
                f"  (max {block['est_tokens_per_conversation']['max']})"
            )

    _dist("overall", report["overall_statistics"])
    _dist("train  ", report["train_statistics"])
    _dist("val    ", report["val_statistics"])

    if report["dropped_detail"]:
        print("\n  Dropped conversations:")
        for d in report["dropped_detail"]:
            print(f"    - #{d['index']} [{d['id']}]: {d['reason']}")
    print("=" * 68 + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Vedaz dataset preprocessing.")
    parser.add_argument(
        "--config",
        default=str(_REPO_ROOT / "config" / "preprocess_config.yaml"),
        help="Path to the preprocessing YAML config.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute and print statistics without writing any files.",
    )
    args = parser.parse_args(argv)

    cfg = _load_config(Path(args.config))
    validation, normalization, split = _build_configs(cfg)
    paths = cfg["paths"]

    raw_path = _REPO_ROOT / paths["raw_input"]
    raw = read_raw_file(str(raw_path))

    result = run_pipeline(
        raw,
        validation=validation,
        normalization=normalization,
        split=split,
        seed=cfg["seed"],
        chars_per_token=cfg["token_estimate_chars_per_token"],
        raw_file_sha256=sha256_file(str(raw_path)),
    )

    _print_summary(result.report)

    if args.dry_run:
        print("[dry-run] No files written.")
        return 0

    train_out = _REPO_ROOT / paths["train_out"]
    val_out = _REPO_ROOT / paths["val_out"]
    report_out = _REPO_ROOT / paths["report_out"]
    for p in (train_out, val_out, report_out):
        p.parent.mkdir(parents=True, exist_ok=True)

    write_jsonl(result.train, str(train_out))
    write_jsonl(result.val, str(val_out))
    with open(report_out, "w", encoding="utf-8") as fh:
        json.dump(result.report, fh, ensure_ascii=False, indent=2)

    print(f"Wrote {train_out.relative_to(_REPO_ROOT)}  ({len(result.train)} rows)")
    print(f"Wrote {val_out.relative_to(_REPO_ROOT)}  ({len(result.val)} rows)")
    print(f"Wrote {report_out.relative_to(_REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
