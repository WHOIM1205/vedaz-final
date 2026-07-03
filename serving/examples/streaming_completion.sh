#!/usr/bin/env bash
# Streaming (SSE) chat completion — tokens arrive incrementally as data: lines.
set -euo pipefail

BASE_URL="${BASE_URL:-http://localhost:8000}"
MODEL="${SERVED_MODEL_NAME:-vedaz-astrologer}"
AUTH=()
[[ -n "${API_KEY:-}" ]] && AUTH=(-H "Authorization: Bearer ${API_KEY}")

curl -N -s "${BASE_URL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  "${AUTH[@]}" \
  -d @- <<JSON
{
  "model": "${MODEL}",
  "messages": [
    {"role": "system", "content": "You are Vedaz's AI Vedic astrologer. Be compassionate and non-fatalistic."},
    {"role": "user", "content": "I feel anxious about my career. Any guidance?"}
  ],
  "stream": true,
  "max_tokens": 400
}
JSON
