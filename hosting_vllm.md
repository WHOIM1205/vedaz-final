# Hosting the Vedaz Astrologer with vLLM

Production serving guide for the fine-tuned **Qwen2.5-7B-Instruct + QLoRA** model
via [vLLM](https://github.com/vllm-project/vllm), exposing an **OpenAI-compatible
API**.

> ## ⚠️ Documented vs. Verified — read this first
>
> | Status | Meaning |
> | --- | --- |
> | **DOCUMENTED** | Written and statically validated (YAML/JSON parse, shell `bash -n`, Python `py_compile`, cross-file reference checks). **Not executed against a live GPU server.** |
> | **VERIFIED** | Actually run end-to-end on GPU hardware with the trained model and confirmed working. |
>
> **Everything in this repository is DOCUMENTED, not VERIFIED.** No vLLM server
> was started, no model was downloaded or served, and no request in this guide
> was executed against a running endpoint. The commands reflect standard,
> version-pinned vLLM usage and should be validated on target hardware before
> production use. Do not represent this deployment as tested.

---

## 1. Prerequisites & GPU requirements

| Item | Requirement |
| --- | --- |
| GPU | NVIDIA, compute capability ≥ 7.0 (Volta+). Ampere/Hopper recommended. |
| VRAM (fp16, 7B) | **≥ 16 GB** for weights + a small KV cache; **24 GB** comfortable for real concurrency. |
| Driver | NVIDIA driver supporting CUDA 12.1+. |
| Container runtime | Docker + **NVIDIA Container Toolkit** (`nvidia-ctk`) for GPU passthrough. |
| Disk | ~16 GB for the merged fp16 model; ~4–5 GB for a 4-bit/AWQ variant. |

### Memory estimation
- **Weights:** ~2 bytes/param × 7.6B ≈ **~15 GB** in fp16/bf16.
- **KV cache:** grows with `max_model_len × concurrent_sequences`. vLLM
  pre-allocates a pool sized by `--gpu-memory-utilization` (default here 0.90).
  Lower `--max-model-len` (e.g. 4096) to leave more room for concurrency.
- **Rule of thumb:** on a 24 GB card, ~15 GB weights leaves ~6–7 GB of usable KV
  cache after overhead — good for a handful of concurrent 4k-token sessions.

---

## 2. Installing CUDA  *(DOCUMENTED)*

If you use the **Docker path (§4)**, you do **not** install CUDA on the host —
only the NVIDIA driver + Container Toolkit. For a **bare-metal** install:

```bash
# 1. NVIDIA driver (Ubuntu example)
sudo apt-get update && sudo apt-get install -y nvidia-driver-550
sudo reboot
nvidia-smi                      # confirm the driver sees the GPU

# 2. NVIDIA Container Toolkit (for Docker GPU passthrough)
distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
```

vLLM ships its own CUDA runtime in its wheels/images, so a matching **CUDA
toolkit** is not required on the host beyond the driver.

---

## 3. Installing vLLM (bare-metal)  *(DOCUMENTED)*

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install vllm==0.6.3.post1        # pinned; serves Qwen2.5 out of the box
python -c "import vllm; print(vllm.__version__)"
```

> The Docker path (§4) is preferred for production — it pins the entire CUDA +
> PyTorch + vLLM stack for reproducibility.

---

## 4. Producing & downloading the model to serve

Two options, both from artifacts this project produces:

### Option A — Merged fp16 model *(recommended for production)*
Module 3 can export a standalone merged model:

```yaml
# config/training_config.yaml
output:
  merged_export: true
  merged_dir: "outputs/merged-qwen2.5-7b-vedaz"
```
`train.py` then writes `outputs/merged-qwen2.5-7b-vedaz/` (weights + tokenizer).
This directory is what vLLM serves. It is **self-contained** — no base download
at serve time.

### Option B — Base model + LoRA adapter *(dynamic)*
Serve `Qwen/Qwen2.5-7B-Instruct` and attach `adapters/qwen2.5-7b-vedaz-qlora/`
via vLLM's `--enable-lora`. vLLM downloads the base from Hugging Face on first
start (set `HF_TOKEN` if the repo is gated; Qwen2.5 is public).

> **Do not commit model weights to git.** Store them in object storage / a model
> registry and pull them onto the serving host.

---

## 5. Starting the API server

### 5a. Bare-metal launch command  *(DOCUMENTED)*
```bash
# Merged model:
python -m vllm.entrypoints.openai.api_server \
  --model outputs/merged-qwen2.5-7b-vedaz \
  --served-model-name vedaz-astrologer \
  --host 0.0.0.0 --port 8000 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.90 \
  --dtype auto
```
The repo wraps this in [`serving/launch_vllm.sh`](serving/launch_vllm.sh), which
builds the command from environment variables and also supports LoRA mode
(`SERVE_MODE=lora`).

### 5b. Docker Compose  *(DOCUMENTED)*
```bash
cd serving
# point at the merged model directory on the host:
export MODEL_HOST_DIR=$(realpath ../outputs/merged-qwen2.5-7b-vedaz)
docker compose up --build          # add -d to detach
```
See [`serving/docker-compose.yml`](serving/docker-compose.yml). It reserves all
GPUs, mounts the model read-only, sets `shm_size: 8gb` (NCCL needs it), and wires
the healthcheck.

### 5c. LoRA-adapter mode  *(DOCUMENTED)*
```bash
export SERVE_MODE=lora
export BASE_MODEL_ID=Qwen/Qwen2.5-7B-Instruct
export ADAPTER_HOST_DIR=$(realpath ../adapters/qwen2.5-7b-vedaz-qlora)
docker compose up --build
```

---

## 6. Health check  *(DOCUMENTED)*

vLLM exposes `GET /health` (HTTP 200 when ready). [`serving/healthcheck.sh`](serving/healthcheck.sh)
wraps it and is used by the compose `HEALTHCHECK`.

```bash
curl -i http://localhost:8000/health          # expect: HTTP/1.1 200 OK
./serving/healthcheck.sh                       # prints "vLLM healthy (200)"
```
The first start loads ~15 GB of weights — allow a warmup window (compose uses
`start_period: 180s`) before treating an unhealthy status as a failure.

---

## 7. OpenAI-compatible endpoint & examples  *(DOCUMENTED)*

vLLM implements the OpenAI REST surface: `/v1/models`, `/v1/chat/completions`,
`/v1/completions`. Any OpenAI SDK works by pointing `base_url` at the server.

### List models
```bash
curl -s http://localhost:8000/v1/models
```

### Chat completion (curl)
```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
        "model": "vedaz-astrologer",
        "messages": [
          {"role": "system", "content": "You are Vedaz'\''s AI Vedic astrologer. Reply in the user'\''s language. Never predict death or lottery numbers; be compassionate and non-fatalistic."},
          {"role": "user", "content": "Will I get the government job I applied for?"}
        ],
        "temperature": 0.7, "top_p": 0.8, "max_tokens": 512
      }'
```
Ready-made examples live in [`serving/examples/`](serving/examples/):
`chat_completion.sh`, `streaming_completion.sh` (SSE), `list_models.sh`,
`chat_request.json`, and `openai_client.py` (official SDK).

### Streaming
Add `"stream": true` to receive Server-Sent Events (`data: {...}` chunks ending
with `data: [DONE]`). See `streaming_completion.sh`.

> **Always send an explicit `system` message** carrying the guardrails. The model
> was fine-tuned conditioned on it; omitting it lets the chat template inject a
> generic default and weakens safety behavior.

---

## 8. Multi-GPU notes  *(DOCUMENTED)*

- **Tensor parallelism** shards one model across GPUs on one host:
  `--tensor-parallel-size 2` (or set `TENSOR_PARALLEL_SIZE=2`). Use when the
  model + KV cache won't fit one card, or for higher throughput. Must divide the
  attention-head count evenly (fine for Qwen2.5-7B).
- **Pipeline parallelism** (`--pipeline-parallel-size`) splits layers across GPUs
  — for multi-node or very large models; unnecessary for a single 7B.
- 7B in fp16 fits a single 16–24 GB GPU, so **TP=1 is the default** here.
- NCCL needs generous shared memory — the compose file sets `shm_size: 8gb`.

---

## 9. Quantization compatibility  *(DOCUMENTED)*

| Method | vLLM support | Notes |
| --- | --- | --- |
| fp16 / bf16 (merged) | ✅ native | Simplest, fastest, best quality. **Default recommendation.** |
| **AWQ** | ✅ | ~4-bit, fast kernels. Best VRAM/quality trade for prod; pre-quantize the merged model, serve with `--quantization awq`. |
| **GPTQ** | ✅ | ~4-bit alternative; `--quantization gptq`. |
| **FP8** | ✅ (Hopper/Ada) | `--quantization fp8`; needs newer GPUs. |
| bitsandbytes 4-bit | ⚠️ supported | Same NF4 used in training, but slower for serving than AWQ/GPTQ; use only if you can't re-quantize. |

> The **QLoRA training** used bitsandbytes NF4, but that is a *training-time*
> choice. For *serving*, export the merged fp16 model (Option A) and — if VRAM is
> tight — convert it to **AWQ** offline. Don't confuse the two quantization
> stages.

---

## 10. Production deployment notes  *(DOCUMENTED)*

- **Reverse proxy + TLS:** put nginx/Caddy/Traefik in front; terminate HTTPS
  there. Don't expose vLLM directly to the internet.
- **Auth:** set `--api-key` (env `VLLM_API_KEY`) so clients must send
  `Authorization: Bearer …`. vLLM's key check is coarse — add real auth (JWT /
  gateway) at the proxy for multi-tenant use.
- **Rate limiting & quotas:** enforce at the proxy/gateway; vLLM has none.
- **Concurrency/throughput:** tune `--max-num-seqs` and `--max-model-len`;
  vLLM's continuous batching handles many concurrent requests efficiently.
- **Observability:** scrape vLLM's Prometheus metrics at `/metrics`; log request
  latencies at the proxy.
- **Resilience:** `restart: unless-stopped` (compose); run multiple replicas
  behind a load balancer for HA.
- **Model provenance:** pin the served model by digest; keep the training config
  + adapter hash alongside the deployment.
- **Safety in prod:** the model's guardrails are behavioral, not guaranteed. Add
  an independent moderation/guardrail layer for death/self-harm/medical/financial
  categories rather than relying on the fine-tune alone.

---

## 11. Troubleshooting  *(DOCUMENTED)*

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `CUDA out of memory` on startup | KV pool too large for VRAM | Lower `--gpu-memory-utilization` (e.g. 0.80) and/or `--max-model-len`. |
| `torch.cuda ... no GPU` in container | Missing GPU passthrough | Install NVIDIA Container Toolkit; ensure compose `deploy.resources...devices` is present; test `docker run --gpus all nvidia/cuda:12.1.1-base nvidia-smi`. |
| NCCL / shared-memory errors (multi-GPU) | Docker's 64 MB `/dev/shm` | Set `shm_size: 8gb` (already in compose) or `--shm-size=8g`. |
| Hangs at "loading weights" | Large model over slow disk/network | Wait through `start_period`; pre-stage weights on fast local disk. |
| `401 Unauthorized` | `--api-key` set, client didn't send it | Add `Authorization: Bearer $VLLM_API_KEY`. |
| `404 model not found` | Wrong `model` field | Use the `--served-model-name` (here `vedaz-astrologer`), not the path. |
| Garbled / no guardrails | Missing system prompt | Always include the guardrail `system` message (see §7). |
| Adapter ignored (LoRA mode) | `--enable-lora`/`--lora-modules` missing | Set `SERVE_MODE=lora`; confirm `--lora-modules name=/path` in logs. |
| Slow first request | Cold CUDA graphs / warmup | Send a warmup request after startup; expect steady-state latency after. |
| Version incompatibility | vLLM ↔ model architecture mismatch | Pin a vLLM release known to support Qwen2.5; check release notes on upgrade. |

---

## Appendix — files in this module

```
hosting_vllm.md                 # this guide
serving/
├── Dockerfile                  # vLLM serving image (official base + launcher)
├── docker-compose.yml          # GPU service, volume mounts, healthcheck
├── launch_vllm.sh              # builds the api_server command from env
├── healthcheck.sh              # /health probe
└── examples/
    ├── chat_completion.sh      # curl chat completion
    ├── streaming_completion.sh # SSE streaming
    ├── list_models.sh          # /v1/models
    ├── chat_request.json       # sample request body
    └── openai_client.py        # official OpenAI SDK client
```
