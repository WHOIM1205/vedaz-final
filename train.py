#!/usr/bin/env python3
"""Module 3 entry point — QLoRA fine-tuning of Qwen2.5-7B-Instruct.

Runs the full training pipeline defined in :mod:`vedaz.trainer`:
seed everything -> load 4-bit base + tokenizer -> attach LoRA -> train with TRL
SFTTrainer -> save the adapter (and optionally a merged fp16 model).

This script requires a CUDA GPU and the training dependencies
(``torch``, ``transformers``, ``peft``, ``trl``, ``bitsandbytes``, ``accelerate``,
``datasets``). It downloads the base model on first run. The pure configuration
logic is covered by ``tests/test_trainer.py`` and runs without any of these.

Usage:
    python train.py                          # uses config/training_config.yaml
    python train.py --config path.yaml
    python train.py --no-resume              # ignore existing checkpoints
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from vedaz.trainer import run_training  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QLoRA fine-tune Qwen2.5-7B-Instruct.")
    parser.add_argument(
        "--config",
        default=str(_REPO_ROOT / "config" / "training_config.yaml"),
        help="Path to the training YAML config.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh, ignoring any existing checkpoints.",
    )
    args = parser.parse_args(argv)

    adapters_dir = run_training(args.config, resume=not args.no_resume)
    print(f"\n✅ Training complete. Adapter saved to: {adapters_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
