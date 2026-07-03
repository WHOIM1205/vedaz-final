"""Inference for the fine-tuned Vedaz astrologer (Module 4).

Loads the Qwen2.5-7B base model plus the QLoRA adapter from Module 3 and
generates replies. As with the rest of the toolkit, the pure logic (generation
kwargs, prompt construction, system-prompt handling, sampling/deterministic
resolution) is dependency-free and unit-tested; ``torch``/``transformers``/
``peft`` are imported lazily inside the loader/generation methods.

This module is inference-only — no vLLM (Module 6), no evaluation (Module 5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

from vedaz.chat_format import render_chatml

Message = dict[str, str]


# ---------------------------------------------------------------------------
# Generation settings (pure)
# ---------------------------------------------------------------------------


@dataclass
class GenerationSettings:
    """Sampling / decoding parameters for a generation call."""

    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    repetition_penalty: float = 1.05
    max_new_tokens: int = 512
    seed: int | None = None
    deterministic: bool = False

    @classmethod
    def from_config(cls, gen_cfg: dict[str, Any]) -> "GenerationSettings":
        """Build settings from the ``generation`` block of the YAML config."""
        return cls(
            temperature=gen_cfg["temperature"],
            top_p=gen_cfg["top_p"],
            top_k=gen_cfg["top_k"],
            repetition_penalty=gen_cfg["repetition_penalty"],
            max_new_tokens=gen_cfg["max_new_tokens"],
            seed=gen_cfg.get("seed"),
            deterministic=gen_cfg.get("deterministic", False),
        )

    def with_overrides(self, **overrides: Any) -> "GenerationSettings":
        """Return a copy with any non-None overrides applied (CLI wins)."""
        current = self.__dict__.copy()
        for key, value in overrides.items():
            if value is not None and key in current:
                current[key] = value
        return GenerationSettings(**current)


def build_generation_kwargs(settings: GenerationSettings) -> dict[str, Any]:
    """Resolve :class:`GenerationSettings` into ``model.generate`` kwargs.

    Deterministic mode uses greedy decoding (``do_sample=False``) and omits the
    sampling knobs entirely — passing temperature/top_p with greedy decoding is
    contradictory and warned about by transformers. Repetition penalty and
    ``max_new_tokens`` apply in both modes.
    """
    kwargs: dict[str, Any] = {
        "max_new_tokens": settings.max_new_tokens,
        "repetition_penalty": settings.repetition_penalty,
    }
    if settings.deterministic:
        kwargs["do_sample"] = False
        kwargs["num_beams"] = 1
    else:
        kwargs.update(
            do_sample=True,
            temperature=settings.temperature,
            top_p=settings.top_p,
            top_k=settings.top_k,
        )
    return kwargs


# ---------------------------------------------------------------------------
# Prompt construction (pure)
# ---------------------------------------------------------------------------


def ensure_system(messages: list[Message], default_system: str) -> list[Message]:
    """Guarantee the conversation opens with a system turn.

    The model was trained conditioned on a system prompt (the guardrails), and
    Qwen's chat template would otherwise inject a generic default. If the caller
    already provided a system message, it is respected unchanged.
    """
    if messages and messages[0].get("role") == "system":
        return list(messages)
    return [{"role": "system", "content": default_system}, *messages]


def build_prompt(messages: list[Message], *, add_generation_prompt: bool = True) -> str:
    """Render messages to the Qwen ChatML prompt string used for generation.

    Uses the same native renderer the model was trained with (Module 2), so the
    train/inference formatting is identical. Ends with ``<|im_start|>assistant\\n``.
    """
    return render_chatml(messages, add_generation_prompt=add_generation_prompt)


# ---------------------------------------------------------------------------
# Model wrapper (lazy heavy imports)
# ---------------------------------------------------------------------------


class VedazChatModel:
    """Loaded base+adapter model with convenience generation methods.

    Construct via :meth:`load` (which imports torch/transformers/peft). Not
    instantiated in unit tests — the pure helpers above are tested instead.
    """

    def __init__(self, model, tokenizer, default_system: str) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.default_system = default_system

    # --- loading ---------------------------------------------------------
    @classmethod
    def load(
        cls,
        *,
        base_model_id: str,
        adapter_dir: str,
        default_system: str,
        load_in_4bit: bool = True,
        merge_adapter: bool = False,
        attn_implementation: str = "sdpa",
    ) -> "VedazChatModel":
        """Load base weights + LoRA adapter for inference.

        Args:
            load_in_4bit: 4-bit inference (~5-6 GB) vs. fp16 (~15 GB).
            merge_adapter: If True (and not 4-bit) merge the adapter into the
                base for a small latency win; otherwise keep the PEFT wrapper.
        """
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        tokenizer = AutoTokenizer.from_pretrained(base_model_id)
        tokenizer.padding_side = "left"  # required for correct batched generation
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        quant_config = None
        if load_in_4bit:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )

        base = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            quantization_config=quant_config,
            torch_dtype=torch.float16 if not load_in_4bit else None,
            device_map="auto",
            attn_implementation=attn_implementation,
        )
        model = PeftModel.from_pretrained(base, adapter_dir)
        if merge_adapter and not load_in_4bit:
            model = model.merge_and_unload()
        model.eval()
        return cls(model, tokenizer, default_system)

    # --- helpers ---------------------------------------------------------
    def _encode(self, messages: list[Message]):
        """Apply the chat template and return model-ready input tensors."""
        import torch  # noqa: F401  (ensures torch present)

        full = ensure_system(messages, self.default_system)
        return self.tokenizer.apply_chat_template(
            full,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.model.device)

    @staticmethod
    def _maybe_seed(settings: GenerationSettings) -> None:
        if settings.seed is not None:
            from transformers import set_seed

            set_seed(settings.seed)

    # --- generation ------------------------------------------------------
    def generate(self, messages: list[Message], settings: GenerationSettings) -> str:
        """Generate a single reply for a conversation."""
        import torch

        self._maybe_seed(settings)
        inputs = self._encode(messages)
        gen_kwargs = build_generation_kwargs(settings)
        with torch.no_grad():
            output = self.model.generate(**inputs, **gen_kwargs)
        new_tokens = output[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def generate_batch(
        self, conversations: list[list[Message]], settings: GenerationSettings
    ) -> list[str]:
        """Generate replies for several conversations in one padded batch.

        Left-padding (set at load time) keeps each sequence's final token at the
        right edge so generation continues correctly for every row.
        """
        import torch

        self._maybe_seed(settings)
        prompts = [
            self.tokenizer.apply_chat_template(
                ensure_system(c, self.default_system),
                add_generation_prompt=True,
                tokenize=False,
            )
            for c in conversations
        ]
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True).to(
            self.model.device
        )
        gen_kwargs = build_generation_kwargs(settings)
        with torch.no_grad():
            output = self.model.generate(**enc, **gen_kwargs)
        gen = output[:, enc["input_ids"].shape[1] :]
        return [
            self.tokenizer.decode(row, skip_special_tokens=True).strip() for row in gen
        ]

    def stream(
        self, messages: list[Message], settings: GenerationSettings
    ) -> Iterator[str]:
        """Yield reply text incrementally as it is generated."""
        import threading

        import torch  # noqa: F401
        from transformers import TextIteratorStreamer

        self._maybe_seed(settings)
        inputs = self._encode(messages)
        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        gen_kwargs = {
            **build_generation_kwargs(settings),
            **inputs,
            "streamer": streamer,
        }
        thread = threading.Thread(target=self.model.generate, kwargs=gen_kwargs)
        thread.start()
        for chunk in streamer:
            yield chunk
        thread.join()
