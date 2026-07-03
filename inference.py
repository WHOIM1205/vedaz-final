#!/usr/bin/env python3
"""Module 4 entry point — chat with the fine-tuned Vedaz astrologer.

Modes:
    * interactive REPL (default): multi-turn chat with streaming output.
    * single prompt:  --prompt "..."
    * batch:          --input-file prompts.txt   (one user prompt per line)

All generation parameters are exposed as flags and override the config defaults.
Requires a GPU + the training/inference dependencies and the trained adapter.
The pure logic is covered by tests/test_inference.py (no GPU needed).

Usage:
    python inference.py                                   # interactive chat
    python inference.py --prompt "Will I get the job?"
    python inference.py --prompt "..." --deterministic    # greedy, reproducible
    python inference.py --input-file prompts.txt --temperature 0.5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from vedaz.inference import GenerationSettings, VedazChatModel  # noqa: E402


def _load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Chat with the Vedaz astrologer.")
    p.add_argument(
        "--config", default=str(_REPO_ROOT / "config" / "inference_config.yaml")
    )
    p.add_argument("--adapter-dir", default=None, help="Override adapter path.")
    p.add_argument(
        "--prompt", default=None, help="Single-turn prompt; prints one reply."
    )
    p.add_argument(
        "--input-file", default=None, help="File of prompts (one per line) for batch."
    )
    p.add_argument("--system", default=None, help="Override the system prompt.")
    p.add_argument(
        "--no-stream", action="store_true", help="Disable token streaming in REPL."
    )
    # Generation overrides (None -> fall back to config).
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-p", type=float, default=None, dest="top_p")
    p.add_argument("--top-k", type=int, default=None, dest="top_k")
    p.add_argument("--max-new-tokens", type=int, default=None, dest="max_new_tokens")
    p.add_argument(
        "--repetition-penalty", type=float, default=None, dest="repetition_penalty"
    )
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--deterministic",
        action="store_true",
        default=None,
        help="Greedy decoding (reproducible).",
    )
    return p


def _resolve_settings(cfg: dict, args: argparse.Namespace) -> GenerationSettings:
    base = GenerationSettings.from_config(cfg["generation"])
    return base.with_overrides(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_new_tokens=args.max_new_tokens,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
        deterministic=args.deterministic,
    )


def _run_single(model, settings, prompt: str) -> None:
    reply = model.generate([{"role": "user", "content": prompt}], settings)
    print(reply)


def _run_batch(model, settings, input_file: str) -> None:
    prompts = [
        l.strip()
        for l in Path(input_file).read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    convs = [[{"role": "user", "content": p}] for p in prompts]
    for prompt, reply in zip(prompts, model.generate_batch(convs, settings)):
        print(f"USER: {prompt}\nVEDAZ: {reply}\n{'-' * 60}")


def _run_repl(model, settings, stream: bool) -> None:
    print("Vedaz astrologer — type 'exit' to quit, 'reset' to clear history.\n")
    history: list[dict] = []
    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user.lower() in {"exit", "quit"}:
            break
        if user.lower() == "reset":
            history = []
            print("(history cleared)\n")
            continue
        if not user:
            continue
        history.append({"role": "user", "content": user})
        print("Vedaz: ", end="", flush=True)
        if stream:
            chunks = []
            for chunk in model.stream(history, settings):
                print(chunk, end="", flush=True)
                chunks.append(chunk)
            reply = "".join(chunks)
            print("\n")
        else:
            reply = model.generate(history, settings)
            print(reply + "\n")
        history.append({"role": "assistant", "content": reply})


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cfg = _load_config(Path(args.config))
    settings = _resolve_settings(cfg, args)

    model = VedazChatModel.load(
        base_model_id=cfg["model"]["base_model_id"],
        adapter_dir=args.adapter_dir or cfg["model"]["adapter_dir"],
        default_system=args.system or cfg["default_system_prompt"],
        load_in_4bit=cfg["model"]["load_in_4bit"],
        merge_adapter=cfg["model"]["merge_adapter"],
        attn_implementation=cfg["model"]["attn_implementation"],
    )

    if args.prompt is not None:
        _run_single(model, settings, args.prompt)
    elif args.input_file is not None:
        _run_batch(model, settings, args.input_file)
    else:
        _run_repl(model, settings, stream=not args.no_stream)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
