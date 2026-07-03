"""Logging utilities for the training pipeline.

Provides:
    * :func:`setup_logging` — console + rotating file logger.
    * :func:`append_jsonl` — append a structured record to a JSONL log.
    * :func:`build_run_metadata` — a reproducible snapshot of the run
      (timestamp, resolved precision, library versions, config).
    * :func:`make_jsonl_metric_callback` — a TRL/Transformers ``TrainerCallback``
      (lazy import) that mirrors every training log line into JSONL.

The pure helpers have no heavy dependencies so they are unit-testable offline.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_LIBS_OF_INTEREST = (
    "torch",
    "transformers",
    "peft",
    "trl",
    "bitsandbytes",
    "accelerate",
    "datasets",
)


def setup_logging(log_dir: str, level: int = logging.INFO) -> logging.Logger:
    """Configure a console + file logger and return it.

    Args:
        log_dir: Directory for ``train.log`` (created if missing).
        level: Logging level.

    Returns:
        The configured ``vedaz.train`` logger.
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("vedaz.train")
    logger.setLevel(level)
    logger.handlers.clear()  # idempotent across repeated setup calls
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s")

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logger.addHandler(console)

    file_handler = logging.FileHandler(Path(log_dir) / "train.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def append_jsonl(path: str, record: dict[str, Any]) -> None:
    """Append one JSON record as a line to ``path`` (creating parents)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _library_versions() -> dict[str, str | None]:
    """Best-effort version snapshot of the training stack.

    Missing libraries map to ``None`` (so this works even before the training
    dependencies are installed).
    """
    import importlib

    versions: dict[str, str | None] = {}
    for name in _LIBS_OF_INTEREST:
        try:
            versions[name] = getattr(
                importlib.import_module(name), "__version__", "unknown"
            )
        except Exception:  # pragma: no cover - import failure is environment dependent
            versions[name] = None
    return versions


def build_run_metadata(
    config: dict[str, Any],
    precision: dict[str, Any],
    *,
    resume_from: str | None = None,
) -> dict[str, Any]:
    """Assemble a reproducible snapshot of the run for provenance.

    Returns a JSON-serializable dict capturing UTC timestamp, resolved
    precision, the ``PYTHONHASHSEED`` env, library versions, and the full config.
    """
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "precision": precision,
        "resume_from": resume_from,
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "library_versions": _library_versions(),
        "config": config,
    }


def make_jsonl_metric_callback(jsonl_path: str):
    """Create a ``TrainerCallback`` that mirrors log metrics into JSONL.

    Lazily imports ``transformers`` so this module stays importable without it.

    Args:
        jsonl_path: File to append per-log-step metric records to.

    Returns:
        An instance of a ``TrainerCallback`` subclass.

    Raises:
        ImportError: If ``transformers`` is unavailable.
    """
    try:
        from transformers import TrainerCallback
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("transformers is required for the metric callback.") from exc

    class _JsonlMetricCallback(TrainerCallback):
        def __init__(self, path: str) -> None:
            self._path = path

        def on_log(self, args, state, control, logs=None, **kwargs):  # noqa: D401
            if logs:
                record = {"step": state.global_step, "epoch": state.epoch, **logs}
                append_jsonl(self._path, record)

    return _JsonlMetricCallback(jsonl_path)
