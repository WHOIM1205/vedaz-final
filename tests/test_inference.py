"""Unit tests for the inference pure logic (Module 4).

Covers generation-kwarg resolution (deterministic vs. sampling), settings
overrides, system-prompt handling, and prompt construction. The model wrapper
(:class:`vedaz.inference.VedazChatModel`) requires a GPU + weights and is not
unit-tested here.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from vedaz.inference import (
    GenerationSettings,
    build_generation_kwargs,
    build_prompt,
    ensure_system,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config" / "inference_config.yaml"


@pytest.fixture()
def cfg():
    with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# --------------------------------------------------------------------------- #
# Config file
# --------------------------------------------------------------------------- #


class TestConfigFile:
    def test_defaults_match_qwen_recommendations(self, cfg):
        g = cfg["generation"]
        assert g["temperature"] == 0.7
        assert g["top_p"] == 0.8
        assert g["top_k"] == 20
        assert g["repetition_penalty"] == 1.05

    def test_has_default_system_prompt(self, cfg):
        assert "Vedaz" in cfg["default_system_prompt"]

    def test_from_config_roundtrip(self, cfg):
        s = GenerationSettings.from_config(cfg["generation"])
        assert s.temperature == 0.7 and s.top_k == 20 and s.max_new_tokens == 512


# --------------------------------------------------------------------------- #
# Settings + overrides
# --------------------------------------------------------------------------- #


class TestSettingsOverrides:
    def test_overrides_apply(self):
        s = GenerationSettings().with_overrides(temperature=0.2, top_k=5)
        assert s.temperature == 0.2 and s.top_k == 5

    def test_none_overrides_ignored(self):
        s = GenerationSettings(temperature=0.7).with_overrides(temperature=None)
        assert s.temperature == 0.7

    def test_unknown_keys_ignored(self):
        s = GenerationSettings().with_overrides(bogus=123)
        assert not hasattr(s, "bogus")

    def test_override_returns_new_instance(self):
        a = GenerationSettings()
        b = a.with_overrides(seed=1)
        assert a.seed is None and b.seed == 1


# --------------------------------------------------------------------------- #
# Generation kwargs
# --------------------------------------------------------------------------- #


class TestGenerationKwargs:
    def test_sampling_mode_includes_all_knobs(self):
        s = GenerationSettings(deterministic=False)
        k = build_generation_kwargs(s)
        assert k["do_sample"] is True
        assert k["temperature"] == s.temperature
        assert k["top_p"] == s.top_p
        assert k["top_k"] == s.top_k
        assert k["repetition_penalty"] == s.repetition_penalty
        assert k["max_new_tokens"] == s.max_new_tokens

    def test_deterministic_mode_is_greedy(self):
        s = GenerationSettings(deterministic=True)
        k = build_generation_kwargs(s)
        assert k["do_sample"] is False
        assert k["num_beams"] == 1
        # sampling knobs must NOT be present (contradictory with greedy)
        assert "temperature" not in k
        assert "top_p" not in k
        assert "top_k" not in k

    def test_repetition_penalty_and_max_tokens_in_both_modes(self):
        for det in (True, False):
            k = build_generation_kwargs(GenerationSettings(deterministic=det))
            assert "repetition_penalty" in k
            assert "max_new_tokens" in k

    def test_max_new_tokens_override_flows_through(self):
        s = GenerationSettings().with_overrides(max_new_tokens=64)
        assert build_generation_kwargs(s)["max_new_tokens"] == 64


# --------------------------------------------------------------------------- #
# System prompt handling
# --------------------------------------------------------------------------- #


class TestEnsureSystem:
    def test_prepends_default_when_absent(self):
        out = ensure_system([{"role": "user", "content": "hi"}], "SYS")
        assert out[0] == {"role": "system", "content": "SYS"}
        assert out[1]["role"] == "user"

    def test_respects_existing_system(self):
        msgs = [
            {"role": "system", "content": "custom"},
            {"role": "user", "content": "hi"},
        ]
        out = ensure_system(msgs, "DEFAULT")
        assert out[0]["content"] == "custom"

    def test_does_not_mutate_input(self):
        msgs = [{"role": "user", "content": "hi"}]
        ensure_system(msgs, "SYS")
        assert len(msgs) == 1  # original list untouched

    def test_empty_messages_gets_system(self):
        out = ensure_system([], "SYS")
        assert out == [{"role": "system", "content": "SYS"}]


# --------------------------------------------------------------------------- #
# Prompt construction
# --------------------------------------------------------------------------- #


class TestBuildPrompt:
    def test_ends_with_assistant_generation_cue(self):
        msgs = ensure_system([{"role": "user", "content": "hi"}], "SYS")
        prompt = build_prompt(msgs)
        assert prompt.endswith("<|im_start|>assistant\n")

    def test_contains_system_and_user(self):
        msgs = ensure_system([{"role": "user", "content": "hello"}], "GUARD")
        prompt = build_prompt(msgs)
        assert "GUARD" in prompt and "hello" in prompt
        assert prompt.index("system") < prompt.index("user")

    def test_no_generation_prompt_when_disabled(self):
        msgs = [{"role": "assistant", "content": "done"}]
        prompt = build_prompt(msgs, add_generation_prompt=False)
        assert not prompt.endswith("<|im_start|>assistant\n")
