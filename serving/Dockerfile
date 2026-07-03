# =============================================================================
# Serving image for the fine-tuned Vedaz astrologer (vLLM, OpenAI-compatible).
# -----------------------------------------------------------------------------
# Built on the official vLLM OpenAI image, which already bundles a CUDA runtime,
# PyTorch, and vLLM. We only add our launcher + healthcheck. The model itself is
# mounted at runtime (see docker-compose.yml) rather than baked in, so the image
# stays small and the same image serves any adapter/merged export.
#
# Pinned version keeps builds reproducible; bump deliberately and re-verify.
# =============================================================================
FROM vllm/vllm-openai:v0.6.3.post1

# curl is needed by the healthcheck (usually present, installed defensively).
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY launch_vllm.sh healthcheck.sh /app/
RUN chmod +x /app/launch_vllm.sh /app/healthcheck.sh

EXPOSE 8000

# The launcher reads MODEL_PATH / SERVE_MODE / API key etc. from the environment.
ENTRYPOINT ["/app/launch_vllm.sh"]
