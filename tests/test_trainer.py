"""Unit tests for the training pipeline's pure logic (Module 3).

These exercise everything that does NOT require torch/transformers/peft/trl:
precision resolution, LoRA/BnB/SFT kwarg construction, checkpoint discovery,
reproducibility seeding, and the logging helpers. The heavy model/trainer
construction is covered by integration in a GPU environment.
"""

from __future__ import annotations

import json
import random

import pytest

from vedaz.logging_utils import append_jsonl, build_run_metadata
from vedaz.trainer import (
    build_bnb_kwargs,
    build_lora_kwargs,
    build_sft_kwargs,
    find_last_checkpoint,
    load_config,
    resolve_precision,
    set_reproducibility,
)

REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config" / "training_config.yaml"


@pytest.fixture()
def cfg():
    return load_config(str(CONFIG_PATH))


# --------------------------------------------------------------------------- #
# Config file sanity
# --------------------------------------------------------------------------- #


class TestConfigFile:
    def test_locked_architecture(self, cfg):
        assert cfg["model"]["model_id"] == "Qwen/Qwen2.5-7B-Instruct"
        assert cfg["quantization"]["load_in_4bit"] is True
        assert cfg["quantization"]["bnb_4bit_quant_type"] == "nf4"
        assert cfg["training"]["optim"] == "paged_adamw_8bit"
        assert cfg["training"]["lr_scheduler_type"] == "cosine"

    def test_target_modules_cover_attention_and_mlp(self, cfg):
        tm = set(cfg["lora"]["target_modules"])
        assert {"q_proj", "k_proj", "v_proj", "o_proj"} <= tm  # attention
        assert {"gate_proj", "up_proj", "down_proj"} <= tm  # MLP


# --------------------------------------------------------------------------- #
# Precision resolution
# --------------------------------------------------------------------------- #


class TestPrecision:
    def test_bf16_when_supported_and_preferred(self):
        p = resolve_precision(
            prefer_bf16=True, cuda_available=True, bf16_supported=True
        )
        assert p == {"bf16": True, "fp16": False, "compute_dtype": "bfloat16"}

    def test_fp16_fallback_when_bf16_unsupported(self):
        p = resolve_precision(
            prefer_bf16=True, cuda_available=True, bf16_supported=False
        )
        assert p == {"bf16": False, "fp16": True, "compute_dtype": "float16"}

    def test_fp16_when_bf16_not_preferred(self):
        p = resolve_precision(
            prefer_bf16=False, cuda_available=True, bf16_supported=True
        )
        assert p["fp16"] is True and p["bf16"] is False

    def test_cpu_disables_both(self):
        p = resolve_precision(
            prefer_bf16=True, cuda_available=False, bf16_supported=False
        )
        assert p == {"bf16": False, "fp16": False, "compute_dtype": "float32"}

    def test_mutually_exclusive_always(self):
        for pref in (True, False):
            for cuda in (True, False):
                for bf in (True, False):
                    p = resolve_precision(pref, cuda, bf)
                    assert not (p["bf16"] and p["fp16"])


# --------------------------------------------------------------------------- #
# BnB / LoRA / SFT kwargs
# --------------------------------------------------------------------------- #


class TestKwargBuilders:
    def test_bnb_kwargs(self, cfg):
        k = build_bnb_kwargs(cfg["quantization"], "bfloat16")
        assert k["load_in_4bit"] is True
        assert k["bnb_4bit_quant_type"] == "nf4"
        assert k["bnb_4bit_use_double_quant"] is True
        assert k["bnb_4bit_compute_dtype"] == "bfloat16"

    def test_lora_kwargs(self, cfg):
        k = build_lora_kwargs(cfg["lora"])
        assert k["r"] == 16
        assert k["lora_alpha"] == 32
        assert k["lora_dropout"] == 0.05
        assert k["bias"] == "none"
        assert k["task_type"] == "CAUSAL_LM"
        assert len(k["target_modules"]) == 7

    def test_sft_kwargs_core(self, cfg):
        precision = {"bf16": True, "fp16": False, "compute_dtype": "bfloat16"}
        k = build_sft_kwargs(cfg, precision)
        assert k["num_train_epochs"] == 3
        assert k["per_device_train_batch_size"] == 1
        assert k["gradient_accumulation_steps"] == 4
        assert k["learning_rate"] == pytest.approx(2e-4)
        assert isinstance(k["learning_rate"], float)
        assert k["lr_scheduler_type"] == "cosine"
        assert k["optim"] == "paged_adamw_8bit"
        assert k["gradient_checkpointing"] is True

    def test_sft_kwargs_reproducibility_and_passthrough(self, cfg):
        precision = {"bf16": False, "fp16": True, "compute_dtype": "float16"}
        k = build_sft_kwargs(cfg, precision)
        assert k["seed"] == 42 and k["data_seed"] == 42
        assert k["remove_unused_columns"] is False  # keep pre-tokenized columns
        assert k["label_names"] == ["labels"]
        assert k["eval_strategy"] == "no"  # no evaluation in Module 3
        assert k["dataset_kwargs"] == {"skip_prepare_dataset": True}

    def test_sft_kwargs_precision_follows_input(self, cfg):
        k = build_sft_kwargs(
            cfg, {"bf16": True, "fp16": False, "compute_dtype": "bfloat16"}
        )
        assert k["bf16"] is True and k["fp16"] is False


# --------------------------------------------------------------------------- #
# Checkpoint discovery / resume
# --------------------------------------------------------------------------- #


class TestCheckpointDiscovery:
    def test_none_when_missing_dir(self, tmp_path):
        assert find_last_checkpoint(str(tmp_path / "nope")) is None

    def test_none_when_no_checkpoints(self, tmp_path):
        (tmp_path / "logs").mkdir()
        assert find_last_checkpoint(str(tmp_path)) is None

    def test_returns_highest_step(self, tmp_path):
        for step in (2, 10, 100):
            (tmp_path / f"checkpoint-{step}").mkdir()
        (tmp_path / "not-a-checkpoint").mkdir()
        result = find_last_checkpoint(str(tmp_path))
        assert result.endswith("checkpoint-100")

    def test_ignores_files_named_like_checkpoints(self, tmp_path):
        (tmp_path / "checkpoint-5").write_text("x")  # a file, not a dir
        assert find_last_checkpoint(str(tmp_path)) is None


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #


class TestReproducibility:
    def test_python_random_is_seeded(self):
        set_reproducibility(123)
        a = [random.random() for _ in range(5)]
        set_reproducibility(123)
        b = [random.random() for _ in range(5)]
        assert a == b

    def test_sets_pythonhashseed(self):
        import os

        set_reproducibility(7)
        assert os.environ["PYTHONHASHSEED"] == "7"

    def test_numpy_is_seeded(self):
        np = pytest.importorskip("numpy")
        set_reproducibility(99)
        a = np.random.rand(4)
        set_reproducibility(99)
        b = np.random.rand(4)
        assert (a == b).all()


# --------------------------------------------------------------------------- #
# Logging utilities
# --------------------------------------------------------------------------- #


class TestLogging:
    def test_append_jsonl_roundtrip(self, tmp_path):
        path = tmp_path / "m.jsonl"
        append_jsonl(str(path), {"step": 1, "loss": 0.5})
        append_jsonl(str(path), {"step": 2, "loss": 0.4})
        lines = [json.loads(l) for l in path.read_text().splitlines()]
        assert [r["step"] for r in lines] == [1, 2]

    def test_run_metadata_shape(self, cfg):
        precision = {"bf16": True, "fp16": False, "compute_dtype": "bfloat16"}
        meta = build_run_metadata(cfg, precision, resume_from=None)
        assert "timestamp_utc" in meta
        assert meta["precision"]["bf16"] is True
        assert "library_versions" in meta
        # config is embedded verbatim for provenance
        assert meta["config"]["model"]["model_id"] == "Qwen/Qwen2.5-7B-Instruct"

    def test_metadata_is_json_serializable(self, cfg):
        meta = build_run_metadata(
            cfg, {"bf16": False, "fp16": True, "compute_dtype": "float16"}
        )
        json.dumps(meta)  # must not raise
