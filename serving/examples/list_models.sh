#!/usr/bin/env bash
# List models served by the endpoint (OpenAI-compatible /v1/models).
set -euo pipefail
BASE_URL="${BASE_URL:-http://localhost:8000}"
AUTH=()
[[ -n "${API_KEY:-}" ]] && AUTH=(-H "Authorization: Bearer ${API_KEY}")
curl -s "${BASE_URL}/v1/models" "${AUTH[@]}"
