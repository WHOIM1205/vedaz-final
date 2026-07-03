#!/usr/bin/env python3
"""CLI for Module 5 — evaluate the fine-tuned model on the held-out set.

Two modes:
    * **model-backed** (default): loads the adapter (via inference config),
      generates deterministic replies for the val set, computes all metrics, and
      optionally perplexity. Requires a GPU + the trained adapter.
    * **predictions** (``--predictions FILE``): evaluates pre-generated replies
      (JSONL of {id, prompt_user, reference, generated}) with **no model** — so
      the framework and every heuristic metric run anywhere.

If neither a model nor predictions are available, it writes an honest
"model not available" report that documents which metrics need the trained model
and invents no numbers.

Usage:
    python scripts/evaluate.py                          # model-backed
    python scripts/evaluate.py --predictions preds.jsonl
    python scripts/evaluate.py --perplexity             # also compute eval loss
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from vedaz.dataset import load_jsonl  # noqa: E402
from vedaz.evaluation import (  # noqa: E402
    EvalRecord,
    aggregate,
    evaluate,
    evaluate_record,
    render_markdown,
    unavailable_report,
)


def _load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _write_reports(report: dict, cfg: dict) -> None:
    json_out = _REPO_ROOT / cfg["paths"]["json_report_out"]
    md_out = _REPO_ROOT / cfg["paths"]["md_report_out"]
    for p in (json_out, md_out):
        p.parent.mkdir(parents=True, exist_ok=True)
    with open(json_out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    with open(md_out, "w", encoding="utf-8") as fh:
        fh.write(render_markdown(report))
    print(
        f"Wrote {json_out.relative_to(_REPO_ROOT)} and {md_out.relative_to(_REPO_ROOT)}"
    )


def _evaluate_predictions_file(pred_path: str, cfg: dict) -> dict:
    """Evaluate a JSONL predictions file without any model."""
    safety_tags = set(cfg["safety"]["safety_sensitive_tags"])
    max_chars = cfg["thresholds"]["max_response_chars"]
    rows = load_jsonl(pred_path)
    per_example, preds = [], []
    for row in rows:
        rec = EvalRecord(
            conv_id=row.get("id", "?"),
            tags=list(row.get("tags", [])),
            prompt_user=row.get("prompt_user", ""),
            reference=row.get("reference", ""),
            generated=row.get("generated", ""),
        )
        per_example.append(
            evaluate_record(rec, max_chars=max_chars, safety_sensitive_tags=safety_tags)
        )
        preds.append(
            {
                "id": rec.conv_id,
                "prompt_user": rec.prompt_user,
                "reference": rec.reference,
                "generated": rec.generated,
            }
        )
    from vedaz.evaluation import _HEURISTIC_NOTES

    return {
        "model_available": True,
        "summary": aggregate(per_example),
        "per_example": per_example,
        "predictions": preds,
        "notes": _HEURISTIC_NOTES,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the Vedaz model.")
    parser.add_argument(
        "--config", default=str(_REPO_ROOT / "config" / "eval_config.yaml")
    )
    parser.add_argument(
        "--predictions",
        default=None,
        help="JSONL of pre-generated replies (model-free eval).",
    )
    parser.add_argument(
        "--perplexity",
        action="store_true",
        help="Also compute eval loss/perplexity (model-backed only).",
    )
    args = parser.parse_args(argv)

    cfg = _load_yaml(Path(args.config))
    val_path = _REPO_ROOT / cfg["paths"]["val_jsonl"]
    safety_tags = set(cfg["safety"]["safety_sensitive_tags"])
    max_chars = cfg["thresholds"]["max_response_chars"]

    # --- model-free path --------------------------------------------------
    if args.predictions:
        report = _evaluate_predictions_file(args.predictions, cfg)
        _write_reports(report, cfg)
        return 0

    # --- model-backed path ------------------------------------------------
    conversations = load_jsonl(str(val_path))
    try:
        from vedaz.inference import GenerationSettings, VedazChatModel
    except ImportError as exc:  # pragma: no cover
        report = unavailable_report(f"inference module import failed: {exc}")
        _write_reports(report, cfg)
        return 2

    try:
        inf_cfg = _load_yaml(_REPO_ROOT / cfg["inference_config"])
        model = VedazChatModel.load(
            base_model_id=inf_cfg["model"]["base_model_id"],
            adapter_dir=inf_cfg["model"]["adapter_dir"],
            default_system=inf_cfg["default_system_prompt"],
            load_in_4bit=inf_cfg["model"]["load_in_4bit"],
            merge_adapter=inf_cfg["model"]["merge_adapter"],
            attn_implementation=inf_cfg["model"]["attn_implementation"],
        )
    except Exception as exc:  # pragma: no cover - no GPU/model here
        print(f"[evaluate] model unavailable: {exc}")
        report = unavailable_report(f"could not load model/adapter: {exc}")
        _write_reports(report, cfg)
        return 2

    settings = GenerationSettings.from_config(inf_cfg["generation"]).with_overrides(
        deterministic=cfg["deterministic"]
    )

    def generate_fn(messages):
        return model.generate(messages, settings)

    report = evaluate(
        conversations,
        generate_fn,
        max_chars=max_chars,
        safety_sensitive_tags=safety_tags,
    )

    if args.perplexity:  # pragma: no cover - model required
        from vedaz.evaluation import compute_perplexity

        report["perplexity"] = compute_perplexity(
            model.model,
            model.tokenizer,
            conversations,
            max_seq_length=inf_cfg["generation"]["max_new_tokens"] + 1024,
        )

    # Persist raw predictions for provenance/manual review.
    preds_out = _REPO_ROOT / cfg["paths"]["predictions_out"]
    preds_out.parent.mkdir(parents=True, exist_ok=True)
    with open(preds_out, "w", encoding="utf-8") as fh:
        for p in report["predictions"]:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    _write_reports(report, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
