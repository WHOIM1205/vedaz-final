"""QLoRA training pipeline for Qwen2.5-7B-Instruct (Module 3).

Design: **pure config-building logic is separated from heavy library calls.**
Functions like :func:`resolve_precision`, :func:`build_bnb_kwargs`,
:func:`build_lora_kwargs`, :func:`build_sft_kwargs`, and
:func:`find_last_checkpoint` are dependency-free and unit-tested offline. The
functions that actually touch ``torch`` / ``transformers`` / ``peft`` / ``trl`` /
``bitsandbytes`` import them lazily, so this module imports cleanly even before
those packages are installed and never downloads a model at import time.

This module builds the training pipeline only — no inference, no evaluation,
no vLLM.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from vedaz.chat_format import load_qwen_tokenizer
from vedaz.dataset import QwenSFTDataset, load_jsonl

# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def load_config(path: str) -> dict[str, Any]:
    """Load the training YAML config into a dict."""
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# ---------------------------------------------------------------------------
# Precision resolution (pure)
# ---------------------------------------------------------------------------


def resolve_precision(
    prefer_bf16: bool, cuda_available: bool, bf16_supported: bool
) -> dict[str, Any]:
    """Decide bf16 vs. fp16 vs. cpu from device capabilities.

    Rules:
        * No CUDA          -> neither (float32 compute; QLoRA still needs a GPU
          to run, but this keeps the resolver total and testable).
        * CUDA + bf16 ok + preferred -> bf16 (no loss scaling, numerically safe).
        * CUDA otherwise   -> fp16 fallback (e.g. T4).

    Returns:
        ``{"bf16": bool, "fp16": bool, "compute_dtype": str}`` where
        ``compute_dtype`` names a torch dtype used for the 4-bit compute path.
    """
    if not cuda_available:
        return {"bf16": False, "fp16": False, "compute_dtype": "float32"}
    if prefer_bf16 and bf16_supported:
        return {"bf16": True, "fp16": False, "compute_dtype": "bfloat16"}
    return {"bf16": False, "fp16": True, "compute_dtype": "float16"}


def detect_precision(prefer_bf16: bool) -> dict[str, Any]:
    """Resolve precision against the real device (lazy torch)."""
    import torch

    cuda = torch.cuda.is_available()
    bf16_ok = bool(cuda and torch.cuda.is_bf16_supported())
    return resolve_precision(prefer_bf16, cuda, bf16_ok)


# ---------------------------------------------------------------------------
# Config-object kwargs (pure) — converted to library objects lazily
# ---------------------------------------------------------------------------


def build_bnb_kwargs(quant_cfg: dict[str, Any], compute_dtype: str) -> dict[str, Any]:
    """Kwargs for ``transformers.BitsAndBytesConfig`` (QLoRA 4-bit)."""
    return {
        "load_in_4bit": quant_cfg["load_in_4bit"],
        "bnb_4bit_quant_type": quant_cfg["bnb_4bit_quant_type"],
        "bnb_4bit_use_double_quant": quant_cfg["bnb_4bit_use_double_quant"],
        "bnb_4bit_compute_dtype": compute_dtype,  # dtype string; resolved in maker
    }


def build_lora_kwargs(lora_cfg: dict[str, Any]) -> dict[str, Any]:
    """Kwargs for ``peft.LoraConfig``."""
    return {
        "r": lora_cfg["r"],
        "lora_alpha": lora_cfg["lora_alpha"],
        "lora_dropout": lora_cfg["lora_dropout"],
        "bias": lora_cfg["bias"],
        "task_type": lora_cfg["task_type"],
        "target_modules": list(lora_cfg["target_modules"]),
    }


def build_sft_kwargs(cfg: dict[str, Any], precision: dict[str, Any]) -> dict[str, Any]:
    """Kwargs for TRL ``SFTConfig`` (a ``TrainingArguments`` superset).

    Assembles every training hyperparameter plus the flags that make the run
    reproducible and adapter-only. ``remove_unused_columns=False`` is critical:
    our dataset already carries ``input_ids``/``labels``/``attention_mask`` and
    TRL must pass them through untouched.
    """
    t = cfg["training"]
    out = cfg["output"]
    log = cfg["logging"]
    return {
        "output_dir": out["output_dir"],
        "num_train_epochs": t["num_train_epochs"],
        "per_device_train_batch_size": t["per_device_train_batch_size"],
        "gradient_accumulation_steps": t["gradient_accumulation_steps"],
        "learning_rate": float(t["learning_rate"]),
        "lr_scheduler_type": t["lr_scheduler_type"],
        "warmup_ratio": t["warmup_ratio"],
        "weight_decay": t["weight_decay"],
        "max_grad_norm": t["max_grad_norm"],
        "optim": t["optim"],
        "bf16": precision["bf16"],
        "fp16": precision["fp16"],
        "gradient_checkpointing": cfg["model"]["gradient_checkpointing"],
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "max_seq_length": t["max_seq_length"],
        "packing": t["packing"],
        "logging_steps": out["logging_steps"],
        "save_strategy": out["save_strategy"],
        "save_total_limit": out["save_total_limit"],
        "eval_strategy": "no",  # evaluation is Module 5, not here
        "seed": t["seed"],
        "data_seed": t["data_seed"],
        "report_to": log["report_to"],
        "remove_unused_columns": False,  # keep our pre-tokenized columns
        "label_names": ["labels"],
        "dataset_kwargs": {"skip_prepare_dataset": True},  # we pre-tokenized
    }


# ---------------------------------------------------------------------------
# Checkpoint discovery / resume (pure filesystem)
# ---------------------------------------------------------------------------

_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


def find_last_checkpoint(output_dir: str) -> str | None:
    """Return the highest-step ``checkpoint-N`` dir in ``output_dir``, or None.

    Mirrors the Hugging Face checkpoint naming so training can resume.
    """
    root = Path(output_dir)
    if not root.is_dir():
        return None
    best_step, best_path = -1, None
    for child in root.iterdir():
        m = _CKPT_RE.match(child.name)
        if child.is_dir() and m:
            step = int(m.group(1))
            if step > best_step:
                best_step, best_path = step, str(child)
    return best_path


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def set_reproducibility(seed: int) -> None:
    """Seed all RNGs and request deterministic kernels.

    Sets ``PYTHONHASHSEED``, stdlib ``random``, ``numpy``, and (lazily) ``torch``
    CPU/CUDA seeds plus cuDNN determinism. Torch parts are skipped silently if
    torch is unavailable, so this is safe to call anywhere.
    """
    import os
    import random

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:  # pragma: no cover - torch optional here
        pass


# ---------------------------------------------------------------------------
# Data loading (reuses Modules 1 & 2)
# ---------------------------------------------------------------------------


def build_hf_dataset(qwen_ds: QwenSFTDataset):
    """Convert a :class:`QwenSFTDataset` into a ``datasets.Dataset``.

    Emits the exact columns the collator expects. Lazy ``datasets`` import.
    """
    from datasets import Dataset

    rows = [qwen_ds[i] for i in range(len(qwen_ds))]
    return Dataset.from_list(rows)


def load_training_data(cfg: dict[str, Any], tokenizer) -> tuple[Any, QwenSFTDataset]:
    """Load + tokenize the training split (val is loaded for provenance only).

    Returns:
        ``(hf_train_dataset, qwen_train_dataset)`` — the latter exposes
        truncation/drop accounting for logging.
    """
    data = cfg["data"]
    train_rows = load_jsonl(data["train_jsonl"])
    qwen_train = QwenSFTDataset(
        train_rows,
        tokenizer,
        max_seq_length=cfg["training"]["max_seq_length"],
        truncation_policy=data["truncation_policy"],
        train_on_assistant_only=data["train_on_assistant_only"],
    )
    return build_hf_dataset(qwen_train), qwen_train


# ---------------------------------------------------------------------------
# Model / trainer construction (lazy heavy imports)
# ---------------------------------------------------------------------------


def load_model(
    model_id: str,
    bnb_kwargs: dict[str, Any],
    *,
    gradient_checkpointing: bool,
    attn_implementation: str,
):
    """Load the 4-bit base model and prepare it for k-bit LoRA training."""
    import torch
    from peft import prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    resolved = dict(bnb_kwargs)
    resolved["bnb_4bit_compute_dtype"] = getattr(
        torch, bnb_kwargs["bnb_4bit_compute_dtype"]
    )
    bnb_config = BitsAndBytesConfig(**resolved)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        attn_implementation=attn_implementation,
    )
    model.config.use_cache = False  # incompatible with gradient checkpointing
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=gradient_checkpointing
    )
    return model


def build_trainer(cfg: dict[str, Any], *, precision: dict[str, Any], logger=None):
    """Assemble the TRL ``SFTTrainer`` with QLoRA + LoRA + pre-tokenized data.

    Returns:
        ``(trainer, qwen_train_dataset, tokenizer_adapter)``.
    """
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    from vedaz.dataset import DataCollatorForAssistantSFT
    from vedaz.logging_utils import make_jsonl_metric_callback

    tok_adapter = load_qwen_tokenizer(cfg["model"]["model_id"])
    hf_train, qwen_train = load_training_data(cfg, tok_adapter)
    if logger:
        logger.info(
            "train samples kept: %d (dropped: %s)",
            len(qwen_train),
            qwen_train.dropped_ids,
        )

    bnb_kwargs = build_bnb_kwargs(cfg["quantization"], precision["compute_dtype"])
    model = load_model(
        cfg["model"]["model_id"],
        bnb_kwargs,
        gradient_checkpointing=cfg["model"]["gradient_checkpointing"],
        attn_implementation=cfg["model"]["attn_implementation"],
    )

    lora_config = LoraConfig(**build_lora_kwargs(cfg["lora"]))
    sft_config = SFTConfig(**build_sft_kwargs(cfg, precision))
    collator = DataCollatorForAssistantSFT(pad_id=tok_adapter.pad_id)

    callbacks = []
    jsonl_path = str(Path(cfg["logging"]["log_dir"]) / "metrics.jsonl")
    callbacks.append(make_jsonl_metric_callback(jsonl_path))

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=hf_train,
        data_collator=collator,
        peft_config=lora_config,
        processing_class=tok_adapter.hf_tokenizer,
        callbacks=callbacks,
    )
    return trainer, qwen_train, tok_adapter


# ---------------------------------------------------------------------------
# Adapter saving + optional merged export
# ---------------------------------------------------------------------------


def save_adapter(trainer, adapters_dir: str, tokenizer_hf) -> None:
    """Persist the trained LoRA adapter (weights only) + tokenizer."""
    Path(adapters_dir).mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(adapters_dir)  # adapter_model.safetensors only
    tokenizer_hf.save_pretrained(adapters_dir)


def export_merged(
    model_id: str,
    adapters_dir: str,
    merged_dir: str,
    tokenizer_hf,
    *,
    dtype: str = "float16",
) -> None:
    """Optionally merge the adapter into fp16 base weights for serving.

    Loads the base model in the given dtype (NOT 4-bit), applies the adapter,
    merges, and saves a standalone model directory suitable for vLLM (Module 6).
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=getattr(torch, dtype), device_map="cpu"
    )
    merged = PeftModel.from_pretrained(base, adapters_dir).merge_and_unload()
    Path(merged_dir).mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer_hf.save_pretrained(merged_dir)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def run_training(config_path: str, *, resume: bool = True) -> str:
    """End-to-end training run: seed -> log -> build -> train -> save.

    Args:
        config_path: Path to ``training_config.yaml``.
        resume: If True, resume from the latest checkpoint in ``output_dir``.

    Returns:
        The directory the final adapter was written to.
    """
    from vedaz.logging_utils import append_jsonl, build_run_metadata, setup_logging

    cfg = load_config(config_path)
    set_reproducibility(cfg["training"]["seed"])
    logger = setup_logging(cfg["logging"]["log_dir"])

    precision = detect_precision(cfg["model"]["prefer_bf16"])
    logger.info("resolved precision: %s", precision)

    resume_from = find_last_checkpoint(cfg["output"]["output_dir"]) if resume else None
    if resume_from:
        logger.info("resuming from checkpoint: %s", resume_from)

    append_jsonl(
        str(Path(cfg["logging"]["log_dir"]) / "run_metadata.jsonl"),
        build_run_metadata(cfg, precision, resume_from=resume_from),
    )

    trainer, _qwen_train, tok_adapter = build_trainer(
        cfg, precision=precision, logger=logger
    )
    trainer.train(resume_from_checkpoint=resume_from)

    adapters_dir = cfg["output"]["adapters_dir"]
    save_adapter(trainer, adapters_dir, tok_adapter.hf_tokenizer)
    logger.info("saved adapter to %s", adapters_dir)

    if cfg["output"].get("merged_export"):
        export_merged(
            cfg["model"]["model_id"],
            adapters_dir,
            cfg["output"]["merged_dir"],
            tok_adapter.hf_tokenizer,
        )
        logger.info("exported merged model to %s", cfg["output"]["merged_dir"])

    return adapters_dir
