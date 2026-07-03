#!/usr/bin/env bash
# =============================================================================
# vLLM OpenAI-compatible server launcher for the fine-tuned Vedaz astrologer.
# Builds the api_server command from environment variables so the same script
# works in Docker, docker-compose, and on a bare host.
# =============================================================================
set -euo pipefail

# --- Configuration (override via env) ---------------------------------------
# Path to the MERGED fp16 model (from Module 3 `export_merged`), or a base model
# id when serving a LoRA adapter dynamically (see SERVE_MODE=lora below).
MODEL_PATH="${MODEL_PATH:-/models/merged-qwen2.5-7b-vedaz}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-vedaz-astrologer}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

# Serving mode: "merged" (default) or "lora" (base model + adapter).
SERVE_MODE="${SERVE_MODE:-merged}"
BASE_MODEL_ID="${BASE_MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}"
ADAPTER_PATH="${ADAPTER_PATH:-/models/qwen2.5-7b-vedaz-qlora}"

# Runtime knobs.
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
DTYPE="${DTYPE:-auto}"                 # auto -> bf16/fp16 per GPU
QUANTIZATION="${QUANTIZATION:-}"       # e.g. awq, gptq, fp8, bitsandbytes (empty = none)
API_KEY="${VLLM_API_KEY:-}"            # if set, clients must send this bearer token

# --- Assemble arguments -----------------------------------------------------
args=(
  --host "${HOST}"
  --port "${PORT}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --max-model-len "${MAX_MODEL_LEN}"
  --gpu-memory-utilization "${GPU_MEM_UTIL}"
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}"
  --dtype "${DTYPE}"
)

if [[ "${SERVE_MODE}" == "lora" ]]; then
  # Serve the base model and attach the LoRA adapter dynamically.
  args=(--model "${BASE_MODEL_ID}" "${args[@]}"
        --enable-lora
        --lora-modules "${SERVED_MODEL_NAME}=${ADAPTER_PATH}")
else
  # Serve the pre-merged standalone model (recommended for production).
  args=(--model "${MODEL_PATH}" "${args[@]}")
fi

[[ -n "${QUANTIZATION}" ]] && args+=(--quantization "${QUANTIZATION}")
[[ -n "${API_KEY}" ]] && args+=(--api-key "${API_KEY}")

echo "Launching vLLM: python -m vllm.entrypoints.openai.api_server ${args[*]}"
exec python3 -m vllm.entrypoints.openai.api_server "${args[@]}"
