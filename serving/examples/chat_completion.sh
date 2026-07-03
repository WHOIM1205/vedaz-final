#!/usr/bin/env bash
# OpenAI-compatible chat completion against the Vedaz vLLM server.
# Usage: BASE_URL=http://localhost:8000 API_KEY=... ./chat_completion.sh
set -euo pipefail

BASE_URL="${BASE_URL:-http://localhost:8000}"
MODEL="${SERVED_MODEL_NAME:-vedaz-astrologer}"
AUTH=()
[[ -n "${API_KEY:-}" ]] && AUTH=(-H "Authorization: Bearer ${API_KEY}")

curl -s "${BASE_URL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  "${AUTH[@]}" \
  -d @- <<JSON
{
  "model": "${MODEL}",
  "messages": [
    {"role": "system", "content": "You are Vedaz's AI Vedic astrologer. Reply in the user's language. Never predict death or lottery numbers; give balanced, compassionate, non-fatalistic guidance."},
    {"role": "user", "content": "Mujhe naukri kab milegi? Thoda margdarshan dijiye."}
  ],
  "temperature": 0.7,
  "top_p": 0.8,
  "max_tokens": 512
}
JSON
