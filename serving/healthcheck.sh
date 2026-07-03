#!/usr/bin/env bash
# Health check for the vLLM server. Exits 0 when /health returns HTTP 200.
# Used by docker-compose HEALTHCHECK and for manual liveness probes.
set -euo pipefail

HOST="${HEALTH_HOST:-localhost}"
PORT="${PORT:-8000}"

code="$(curl -s -o /dev/null -w '%{http_code}' "http://${HOST}:${PORT}/health" || echo 000)"
if [[ "${code}" == "200" ]]; then
  echo "vLLM healthy (200)"
  exit 0
fi
echo "vLLM unhealthy (HTTP ${code})"
exit 1
