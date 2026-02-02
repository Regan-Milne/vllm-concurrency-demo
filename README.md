# vLLM Concurrency Demo

Local LLM inference with [vLLM](https://github.com/vllm-project/vllm), with a concurrency load testing suite and real-time Prometheus/Grafana monitoring.

Tested on an **RTX 4090** with [microsoft/Phi-3-mini-4k-instruct](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct) (~3.8B params, ~7GB VRAM). Any vLLM-compatible model from Hugging Face will work — Phi-3-mini is recommended as a lightweight starting point.

> **Note:** vLLM only supports Linux/WSL/macOS. On Windows, use WSL (recommended) or Docker.

## Demo Details

The full single-GPU concurrency demo — architecture, Grafana metrics, observability screenshots, and result interpretation — lives here:

[`concurrency-demo/README.md`](concurrency-demo/README.md)

## Quick Start

This requires **3 terminals**.

### 1. Install vLLM

```bash
python -m venv ~/vllm-env
source ~/vllm-env/bin/activate
pip install vllm
```

### 2. Start the vLLM Server

```bash
source ~/vllm-env/bin/activate && \
  python3 -m vllm.entrypoints.openai.api_server \
  --model microsoft/Phi-3-mini-4k-instruct \
  --host 0.0.0.0 \
  --port 8000
```

Wait for `Uvicorn running on http://0.0.0.0:8000` before proceeding.

> **WSL Users:**
> - Add `VLLM_ATTENTION_BACKEND=TRITON_ATTN` before the `python3` command — the default FLASH_ATTN backend can hang on WSL due to flashinfer JIT compilation issues.
> - Use `--revision <hash>` to load from a locally cached model and skip re-downloading.

### 3. Start Monitoring (Grafana + Prometheus)

Requires Docker:
```bash
cd concurrency-demo/monitoring
docker compose up -d
```

- **Grafana**: http://localhost:3000 (login: `admin` / `vllm`)
- **Prometheus**: http://localhost:9090

### 4. Run the Load Generator

```bash
source ~/vllm-env/bin/activate && \
  cd concurrency-demo && \
  python load_generator.py --levels 1,2,4,8,16,32 --requests 20
```

Quick smoke test:
```bash
python load_generator.py --levels 1,2 --requests 3
```

### 5. Test the API

```bash
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "microsoft/Phi-3-mini-4k-instruct",
        "messages": [{"role": "user", "content": "Hello!"}],
        "max_tokens": 50
    }'
```

### Shutdown

1. `Ctrl+C` the vLLM server
2. `cd concurrency-demo/monitoring && docker compose down`
3. If GPU memory is stuck after a crash (WSL): run `wsl --shutdown` from PowerShell

---

## Alternative: Docker vLLM Server

```bash
docker run --gpus all \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -p 8000:8000 \
    --ipc=host \
    vllm/vllm-openai:latest \
    --model microsoft/Phi-3-mini-4k-instruct \
    --host 0.0.0.0 \
    --port 8000
```

Or use the included `docker-compose.yml`:
```bash
docker compose up
```

## Useful vLLM Options

| Flag | Description |
|------|-------------|
| `--gpu-memory-utilization 0.8` | Limit GPU memory usage (default 0.9) |
| `--max-model-len 2048` | Limit context length to save memory |
| `--dtype half` | Use FP16 (usually automatic) |
| `--quantization awq` | Use AWQ quantization if model supports it |

## Model Cache

vLLM downloads models from Hugging Face on first run. They're cached at:
```
~/.cache/huggingface/hub/
```
