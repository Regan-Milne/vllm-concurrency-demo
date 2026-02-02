# vLLM Project

Local vLLM setup for serving Hugging Face models.

> **Note:** vLLM only supports Linux/WSL/macOS. On Windows, use Docker (recommended) or WSL.

## Hugging Face Model Cache Location

Models are cached at:
```
~/.cache/huggingface/hub/
```

On Windows (full path):
```
C:\Users\USER\.cache\huggingface\hub\
```

## Available Local Models

| Model | Size | Type |
|-------|------|------|
| `microsoft/Phi-3-mini-4k-instruct` | 7.2 GB | Chat/Instruct (smallest) |
| `mistralai/Mistral-7B-Instruct-v0.2` | 14 GB | Chat/Instruct |
| `mistralai/Mistral-7B-v0.1` | ~14 GB | Base model |
| `Hcompany/Holo1-7B` | 16 GB | |
| `Qwen/Qwen1.5-14B` | Large | Base model |
| `Qwen/Qwen2.5-Coder-14B` | Large | Code model |
| `Qwen/QwQ-32B-Preview` | Very Large | Reasoning model |
| `Qwen/Qwen3-VL-4B-Instruct` | 8.3 GB | Vision-Language |
| `Intel/Qwen3-Next-80B-A3B-Instruct-int4-mixed-AutoRound` | Large | Quantized 80B |

### Embedding/Utility Models (not for vLLM text generation)
- `sentence-transformers/all-MiniLM-L6-v2` - Embedding model
- `intfloat/multilingual-e5-small` - Embedding model
- `openai/clip-vit-large-patch14` - Vision encoder
- `Systran/faster-whisper-base` - Speech-to-text

## Quick Start (WSL + Monitoring)

vLLM is installed in WSL Ubuntu at `~/vllm-env/`. This requires **3 terminals**.

### Terminal 1: Start the vLLM Server

Open Command Prompt, enter WSL, and run:
```bash
wsl
source ~/vllm-env/bin/activate && \
  VLLM_ATTENTION_BACKEND=TRITON_ATTN \
  python3 -m vllm.entrypoints.openai.api_server \
  --model microsoft/Phi-3-mini-4k-instruct \
  --revision 0a67737cc96d2554230f90338b163bc6380a2a85 \
  --host 0.0.0.0 \
  --port 8000
```

Wait for `Uvicorn running on http://0.0.0.0:8000` before proceeding.

> **WSL Notes:**
> - `VLLM_ATTENTION_BACKEND=TRITON_ATTN` is required — the default FLASH_ATTN backend hangs on WSL due to flashinfer JIT compilation issues.
> - `--revision` is required to use the locally cached model. Without it, vLLM tries to download the latest revision.
> - Do NOT use `--enforce-eager` unless needed — it disables optimizations.

### Terminal 2: Start Monitoring (Grafana + Prometheus)

Requires Docker Desktop running:
```bash
docker compose -f C:\ComputerStuff\vLLM\vllm-project\concurrency-demo\monitoring\docker-compose.yml up -d
```

- **Grafana**: http://localhost:3000 (login: `admin` / `vllm`)
- **Prometheus**: http://localhost:9090

### Terminal 3: Run the Load Generator

Open Command Prompt, enter WSL, and run:
```bash
wsl
source ~/vllm-env/bin/activate && \
  cd /mnt/c/ComputerStuff/vLLM/vllm-project/concurrency-demo && \
  python load_generator.py --levels 1,2,4,8,16,32 --requests 20
```

Quick smoke test (fewer requests):
```bash
python load_generator.py --levels 1,2 --requests 3
```

Analyze results after a run:
```bash
python analyze_results.py results/<run_file>.jsonl --charts
```

### Test the API

```bash
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "microsoft/Phi-3-mini-4k-instruct",
        "messages": [{"role": "user", "content": "Hello!"}],
        "max_tokens": 50
    }'
```

### WSL Model Cache

Models are stored in WSL native filesystem:
```
~/.cache/huggingface/hub/  (WSL)
```

### Shutdown

1. `Ctrl+C` the vLLM server in Terminal 1
2. Stop monitoring: `docker compose -f C:\ComputerStuff\vLLM\vllm-project\concurrency-demo\monitoring\docker-compose.yml down`
3. If GPU memory is stuck after a crash, run from Windows PowerShell: `wsl --shutdown`

---

## Alternative: Docker vLLM Server

### Docker Run

Run Phi-3-mini (smallest, 7.2GB):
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

### Docker Compose

Use the included `docker-compose.yml`:
```bash
docker compose up
```

Edit `docker-compose.yml` to change the model.

## Useful vLLM Options

- `--gpu-memory-utilization 0.8` - Limit GPU memory usage (default 0.9)
- `--max-model-len 2048` - Limit context length to save memory
- `--dtype half` - Use FP16 (usually automatic)
- `--quantization awq` - Use AWQ quantization if model supports it
- `--attention-config '{"backend": "TRITON_ATTN"}'` - Use Triton attention (required on WSL)

## Related Directories

- OpenWebUI config: `C:\ComputerStuff\OpenWebUI`
- This project: `C:\ComputerStuff\vLLM\vllm-project`
