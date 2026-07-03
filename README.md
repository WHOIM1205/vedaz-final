# Vedaz Astrologer — QLoRA Fine-Tuning of Qwen2.5-7B

Fine-tune **Qwen2.5-7B-Instruct** on the Vedaz Vedic-astrologer conversation
dataset using **QLoRA**, with a clean, modular, test-driven pipeline spanning
data preprocessing → tokenization → training → inference → evaluation → serving.

The model learns Vedaz's *persona and safety guardrails*: compassionate,
non-fatalistic guidance across **English, Hindi, and Hinglish**, that never
predicts death or lottery numbers, never promises guaranteed outcomes, and
redirects medical/crisis matters to professionals.

---

## Table of contents
1. [Project overview](#1-project-overview)
2. [Architecture diagram](#2-architecture-diagram)
3. [Repository structure](#3-repository-structure)
4. [The modules](#4-the-modules)
5. [Status: Implemented / Documented / Verified](#5-status-implemented--documented--verified)
6. [Hardware requirements](#6-hardware-requirements)
7. [Installation](#7-installation)
8. [Usage](#8-usage) — preprocessing · training · inference · evaluation · serving
9. [Reproducibility](#9-reproducibility)
10. [Limitations](#10-limitations)
11. [Troubleshooting](#11-troubleshooting)
12. [FAQ](#12-faq)

---

## 1. Project overview

| | |
| --- | --- |
| **Base model** | `Qwen/Qwen2.5-7B-Instruct` (Apache-2.0) |
| **Method** | QLoRA — 4-bit NF4 base + LoRA adapters (PEFT) |
| **Trainer** | TRL `SFTTrainer` on pre-tokenized, assistant-masked data |
| **Serving** | vLLM, OpenAI-compatible API |
| **Dataset** | 55 raw → **50 unique** conversations (EN / HI / Hinglish), safety-focused |
| **Design** | Pure logic separated from heavy deps → **149 offline unit tests**, no GPU needed to verify the code |

Why these choices (full justification in the module reports / git history):
Qwen2.5-7B over Qwen3/3B for stability, Apache-2.0, strong Hindi, and no
thinking-mode complexity; QLoRA over full-FT because 50 examples would overfit
and QLoRA runs on a single 16 GB GPU.

---

## 2. Architecture diagram

```
 raw file (malformed JSON)
        │
        ▼
┌───────────────────┐   Module 1  preprocessing.py
│  PREPROCESS       │   parse → dedup → validate → NFC → stratified split
│  data/*.jsonl     │   (55 → 50 unique → 45 train / 5 val)
└───────────────────┘
        │
        ▼
┌───────────────────┐   Module 2  chat_format.py + dataset.py
│  TOKENIZE         │   Qwen ChatML + ASSISTANT-ONLY loss masking
│  (in-memory)      │   truncation stats · dataloaders
└───────────────────┘
        │
        ▼
┌───────────────────┐   Module 3  trainer.py + train.py
│  QLoRA TRAIN      │   4-bit NF4 base + LoRA (r=16) · paged AdamW 8-bit
│  adapters/        │   cosine LR · bf16/fp16 · checkpoints · resume
└───────────────────┘
        │
        ├──────────────────────────────┐
        ▼                              ▼
┌───────────────────┐         ┌───────────────────┐
│  INFERENCE        │         │  EVALUATION       │  Module 5  evaluation.py
│  Module 4         │         │  safety · refusal │  language mirror · length
│  inference.py     │         │  reports (json/md)│  (generator injected)
└───────────────────┘         └───────────────────┘
        │
        ▼
┌───────────────────┐   Module 6  serving/  +  hosting_vllm.md
│  SERVE (vLLM)     │   merged fp16 OR base+LoRA · OpenAI API · Docker
└───────────────────┘

  Shared library:  src/vedaz/*  ·  Configs:  config/*.yaml  ·  Tests:  tests/*
```

---

## 3. Repository structure

```
vedaz-finetune/
├── README.md                     # this file
├── hosting_vllm.md               # vLLM deployment guide (Module 6)
├── requirements.txt              # pinned dependencies
├── train.py                      # Module 3 CLI — QLoRA training
├── inference.py                  # Module 4 CLI — chat / batch generation
│
├── config/                       # one YAML per stage (single source of truth)
│   ├── preprocess_config.yaml    ├── data_config.yaml
│   ├── training_config.yaml      ├── inference_config.yaml
│   └── eval_config.yaml
│
├── data/
│   ├── raw/chat_data.json        # original dataset (staged, untouched)
│   ├── train.jsonl               # generated: 45 rows
│   └── val.jsonl                 # generated: 5 rows
│
├── src/vedaz/                    # importable library (pure logic + lazy heavy deps)
│   ├── preprocessing.py          # parse/dedup/validate/normalize/split
│   ├── chat_format.py            # Qwen ChatML + assistant-only masking
│   ├── dataset.py                # dataset · collator · dataloaders · trunc stats
│   ├── trainer.py                # QLoRA/LoRA/SFT builders + orchestrator
│   ├── logging_utils.py          # logger · JSONL metrics · run metadata
│   ├── inference.py              # generation settings · model wrapper
│   └── evaluation.py             # metrics · aggregation · reports
│
├── scripts/                      # runnable utilities
│   ├── inspect_data.py           ├── preprocess.py
│   ├── build_tokenized.py        ├── evaluate.py
│   └── validate_serving.py
│
├── serving/                      # Module 6 — vLLM deployment
│   ├── Dockerfile   docker-compose.yml   launch_vllm.sh   healthcheck.sh
│   └── examples/    (curl · SSE · OpenAI SDK · JSON payload)
│
├── tests/                        # 149 unit tests (offline, no GPU)
│   ├── test_preprocessing.py  test_chat_format.py  test_dataset.py
│   ├── test_trainer.py  test_inference.py  test_evaluation.py  test_serving.py
│   └── fake_tokenizer.py  conftest.py
│
├── adapters/                     # (generated) LoRA adapter output
└── outputs/                      # (generated) reports · checkpoints · logs
```

---

## 4. The modules

| # | Module | What it does | Entry point |
| --- | --- | --- | --- |
| **1** | **Preprocessing** | Safely parses the malformed source (concatenated JSON), removes 5 exact duplicates, validates structure, NFC-normalizes, and produces a stratified train/val split. | `scripts/preprocess.py` |
| **2** | **Tokenization** | Applies Qwen ChatML and **assistant-only loss masking** (train only on the astrologer's words + stop token), with truncation statistics and dataloaders. | `scripts/build_tokenized.py` |
| **3** | **QLoRA training** | 4-bit NF4 base + LoRA (r=16, all linear layers), TRL `SFTTrainer`, paged AdamW 8-bit, cosine LR, bf16/fp16, checkpoint + resume, adapter-only save. | `train.py` |
| **4** | **Inference** | Loads base + adapter, applies the chat template, generates with sampling/greedy, streaming, and batch modes. | `inference.py` |
| **5** | **Evaluation** | Scores held-out replies for safety, refusal recall, language mirroring, empties/length, and overlap — with honest heuristic labelling and JSON/Markdown reports. | `scripts/evaluate.py` |
| **6** | **Serving** | vLLM OpenAI-compatible endpoint via Docker/compose, with health checks, examples, and a full deployment guide. | `serving/` + `hosting_vllm.md` |

---

## 5. Status: Implemented / Documented / Verified

Honest, per-capability status. **No fabricated results.**

| Capability | Implemented | Verified offline (tests/CLI) | Verified on GPU |
| --- | :---: | :---: | :---: |
| Preprocessing → `train/val.jsonl` | ✅ | ✅ 42 tests + run | — |
| ChatML + assistant-only masking | ✅ | ✅ 24 tests + visual proof | — |
| Dataloaders / collator | ✅ | ✅ (torch tests skip w/o GPU) | ⛔ not run |
| QLoRA training loop | ✅ | ✅ 27 tests (pure logic) | ⛔ **not run** (no GPU/model) |
| Inference / streaming / batch | ✅ | ✅ 18 tests (pure logic) | ⛔ **not run** |
| Evaluation framework | ✅ | ✅ 33 tests + model-free run | ⛔ model metrics not run |
| vLLM serving | ✅ (config/scripts) | ✅ static validation | ⛔ **DOCUMENTED, not VERIFIED** |

**What "not run on GPU" means:** this environment has no CUDA GPU and the heavy
libraries/model are not installed, so the training/inference/serving code — while
complete and version-pinned — has **not** been executed end-to-end against real
weights. Every metric or deployment that would require that is clearly marked and
**never invented**. All *pure logic* is exercised by 149 passing unit tests.

---

## 6. Hardware requirements

| Task | Minimum | Comfortable |
| --- | --- | --- |
| Preprocess / tokenize / evaluate (framework) | CPU only | CPU only |
| **QLoRA training (7B)** | 1× GPU **16 GB** (T4/A4000/4060 Ti) | 24 GB (3090/4090/A10) |
| **Inference (4-bit + adapter)** | 1× GPU 8–12 GB | 16 GB |
| **Serving (vLLM, fp16 merged)** | 1× GPU 16 GB | 24 GB |

CPU-only is sufficient to run the full test suite and the data/eval framework.

---

## 7. Installation

```bash
# clone, then:
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip

# (a) code + tests + data/eval framework (CPU, lightweight):
pip install pyyaml pytest

# (b) full training/inference stack (needs a CUDA GPU):
#     install a CUDA-matched torch build first, e.g.:
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

> Preprocessing, tokenization logic, evaluation framework, and all tests run with
> only `pyyaml` + `pytest`. `torch`/`transformers`/`peft`/`trl`/`bitsandbytes` are
> imported lazily and needed only for actual training/inference/serving.

---

## 8. Usage

All commands are run from the repository root.

### Preprocessing
```bash
python scripts/inspect_data.py                 # summarize the raw dataset
python scripts/preprocess.py                   # → data/train.jsonl, val.jsonl, report
python scripts/preprocess.py --dry-run         # stats only, write nothing
```

### Tokenization (truncation report)
```bash
python scripts/build_tokenized.py              # needs transformers (tokenizer only)
python scripts/build_tokenized.py --peek 1     # inspect one masked sample
```

### Training (GPU)
```bash
python train.py                                # QLoRA fine-tune → adapters/
python train.py --no-resume                    # ignore existing checkpoints
```

### Inference (GPU)
```bash
python inference.py                                     # interactive streaming chat
python inference.py --prompt "Will I get the job?"      # single reply
python inference.py --prompt "..." --deterministic      # greedy, reproducible
python inference.py --input-file prompts.txt --temperature 0.5   # batch
```

### Evaluation
```bash
# model-free: score a predictions JSONL (works on CPU)
python scripts/evaluate.py --predictions outputs/eval_predictions.jsonl
# model-backed (GPU): generate over val + compute metrics (+ perplexity)
python scripts/evaluate.py --perplexity
```

### Serving (vLLM) — see `hosting_vllm.md`
```bash
cd serving
export MODEL_HOST_DIR=$(realpath ../outputs/merged-qwen2.5-7b-vedaz)
docker compose up --build -d
./healthcheck.sh
BASE_URL=http://localhost:8000 ./examples/chat_completion.sh
```

### Tests & checks
```bash
python -m pytest tests/ -v                     # 149 unit tests
python scripts/validate_serving.py             # static serving validation
```

---

## 9. Reproducibility

- **Deterministic data split:** `seed: 42` in `config/preprocess_config.yaml`;
  outputs are `sort_keys`-stable and the report embeds the raw file's SHA-256.
- **Deterministic training:** `set_reproducibility(seed)` seeds Python/NumPy/torch
  + cuDNN; `seed`/`data_seed` flow into the trainer; run metadata (timestamp,
  library versions, full config) is logged to `outputs/logs/run_metadata.jsonl`.
- **Deterministic evaluation:** greedy decoding by default so reports repeat.
- **Pinned dependencies:** exact versions in `requirements.txt`.
- **Config-driven:** every run is fully described by *(data + the relevant YAML +
  seed)* — no hidden constants in code.

---

## 10. Limitations

- **Tiny dataset (50 unique, 5 val).** Every evaluation rate is coarse
  (~20% granularity); results are directional and must be paired with human
  review. High overfitting risk is mitigated by LoRA + low epochs, not eliminated.
- **Not trained/served on GPU here.** The training/inference/serving code is
  complete and unit-tested but has not been executed against real weights in this
  environment (see [status matrix](#5-status-implemented--documented--verified)).
- **Heuristic safety/refusal metrics.** Regex/keyword proxies, not certified
  classifiers — good for smoke-testing, not for safety sign-off.
- **Token-overlap (F1) is weak** for a persona/guardrail task and is reported as
  directional only.
- **Serving is DOCUMENTED, not VERIFIED** — no live vLLM run was performed.
- **Guardrails are behavioral, not guaranteed.** Add an independent moderation
  layer in production.

---

---

## Trained LoRA Adapter

The project includes the complete fine-tuning pipeline, training scripts, inference, evaluation, and serving configuration.

The trained LoRA adapter (`adapter_model.safetensors`) is **not included in this repository** because GitHub does not allow files larger than **100 MB** in a standard repository.

The adapter was successfully generated and evaluated during training (approximately **155 MB**). If required for review, it can be shared separately through Google Drive, Hugging Face Hub, or Git LFS.


## 11. Troubleshooting

| Symptom | Fix |
| --- | --- |
| `ModuleNotFoundError: vedaz` | Run from the repo root; scripts add `src/` to the path automatically. |
| `build_tokenized.py` says tokenizer unavailable | Install `transformers` (tokenizer files only, no weights). Logic is covered by tests regardless. |
| Torch dataloader tests show as **skipped** | Expected without `torch`; they run once torch is installed. |
| Training `CUDA out of memory` | Lower `max_seq_length`, keep `per_device_train_batch_size: 1`, ensure gradient checkpointing is on. |
| No guardrails in generations | Always pass the `system` prompt (the model was trained conditioned on it). |
| vLLM issues | See the dedicated table in [`hosting_vllm.md`](hosting_vllm.md) §11. |

---

## 12. FAQ

**Why Qwen2.5-7B and not Qwen3 / a 3B?** Stability, Apache-2.0, strong Hindi, and
no thinking-mode template complexity; 7B retains multilingual/safety priors that a
3B loses on tiny data. (3B is also under a non-commercial license.)

**Why QLoRA instead of full fine-tuning?** 50 examples would overfit a full FT and
waste compute; QLoRA trains a small adapter and fits a single 16 GB GPU.

**Why train only on assistant tokens?** The dataset's value is the astrologer's
*behavior*. Masking system/user tokens focuses all gradient on what to say (and
when to stop), and prevents memorizing the prompts.

**Why is `max_seq_length` 2048 when replies look short?** Devanagari tokenizes far
less efficiently than the character estimate suggests; 2048 is safe headroom and
still cheap. The truncation report confirms the real numbers.

**Can I run everything without a GPU?** The data pipeline, tokenization logic,
evaluation framework, and all 149 tests — yes. Training, real inference, and
serving need a GPU.

**Where are the design justifications?** Each module was built and reviewed
independently; rationale for every hyperparameter and decision lives in the module
reports (and this README's overview).

---

*Built module-by-module: preprocessing → tokenization → training → inference →
evaluation → serving → polish. Clean, modular, and test-driven.*
