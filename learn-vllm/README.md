# Learn vLLM

A hands-on guide to learning vLLM concepts, working through them one at a time.

## Your Setup

- **GPU:** RTX 4090 (24GB VRAM)
- **vLLM:** 0.14.1 in WSL Ubuntu (`~/vllm-env/`)
- **Models ready:** Phi-3-mini (7.2GB), Qwen3-VL-4B (8.3GB)
- **Frontend:** Msty connected to vLLM via OpenAI-compatible API

## Learning Path

### 1. The Basics - OpenAI-Compatible API
- vLLM serves models as a drop-in replacement for the OpenAI API
- Learn the key endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/models`
- Understand the difference between chat completions (messages) and raw completions (prompts)
- Practice: Write Python scripts using the `openai` SDK pointed at localhost
- **Exercise:** `01_basic_api.py`

### 2. Sampling Parameters
- `temperature` - controls randomness (0 = deterministic, higher = more creative)
- `top_p` - nucleus sampling (cumulative probability cutoff)
- `top_k` - limits token choices to top K candidates
- `max_tokens` - controls response length
- `stop` - custom stop sequences
- `frequency_penalty` / `presence_penalty` - reduce repetition
- Practice: Same prompt with different parameters, compare outputs
- **Exercise:** `02_sampling_params.py`

### 3. Streaming Responses
- Instead of waiting for the full response, get tokens as they're generated
- Set `"stream": true` in the API call
- Learn how Server-Sent Events (SSE) work
- Practice: Build a streaming CLI chat
- **Exercise:** `03_streaming.py`

### 4. Understanding vLLM Server Options
- `--max-model-len` - caps context length (saves VRAM for KV cache)
- `--gpu-memory-utilization` - how much VRAM vLLM claims (default 0.9)
- `--max-num-seqs` - max concurrent requests being processed
- `--enforce-eager` - disables CUDA graphs (needed on WSL)
- `--dtype` - model precision (auto, half, bfloat16, float32)
- `--quantization` - awq, gptq, etc. for running larger models in less VRAM
- Practice: Start the server with different flags, observe the effects
- **Notes:** `04_server_options.md`

### 5. Monitoring and Metrics
- Server logs show each request with timing and token counts
- `/metrics` endpoint exposes Prometheus-style metrics
- `/health` and `/load` for server status
- `/docs` for interactive Swagger API docs in browser
- Key metrics: tokens/sec, queue depth, KV cache usage, time-to-first-token
- Practice: Send requests while watching metrics
- **Exercise:** `05_metrics.py`

### 6. Vision / Multimodal Models
- Qwen3-VL-4B supports both text and image inputs
- Images sent as base64-encoded data URLs or remote URLs
- Uses OpenAI's multimodal message format (content array with text + image_url)
- Image tokens count toward context length
- Practice: Send images and ask questions about them
- **Exercise:** `06_vision.py`

### 7. Concurrent Requests and Batching
- vLLM's superpower: efficient batching of multiple requests
- PagedAttention allows sharing KV cache memory across requests
- Continuous batching means new requests don't wait for old ones to finish
- Practice: Fire multiple requests in parallel, measure throughput vs sequential
- **Exercise:** `07_batching.py`

### 8. Structured Output / JSON Mode
- Force the model to output valid JSON
- Use `"response_format": {"type": "json_object"}` in the API call
- Guided generation constrains token selection to produce valid structure
- Practice: Extract structured data from unstructured text
- **Exercise:** `08_structured_output.py`

### 9. Function Calling / Tool Use
- Models can decide to call functions you define
- Define tools with JSON schemas, model returns function calls
- You execute the function and feed results back
- Practice: Build a simple agent with tool use
- **Exercise:** `09_tool_use.py`

### 10. Model Management
- Switching models (stop server, start with different `--model`)
- Copying models to WSL native cache for fast loading
- Understanding HuggingFace model cache structure (blobs, snapshots, refs)
- Model revisions and pinning specific versions
- Quantized models: fitting bigger models in 24GB VRAM
- **Notes:** `10_model_management.md`

## How to Use This Guide

Work through the exercises in order. Each one builds on concepts from the previous.
Start the vLLM server first:

```bash
wsl -d Ubuntu -- bash -c "source ~/vllm-env/bin/activate && python3 -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3-VL-4B-Instruct --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 --host 0.0.0.0 --port 8000 --enforce-eager --max-model-len 8192"
```

Then run exercises from Windows:

```bash
cd C:\ComputerStuff\vLLM\vllm-project\learn-vllm
python 01_basic_api.py
```

## Key Concepts to Internalize

- **PagedAttention** - vLLM's core innovation. Manages KV cache like virtual memory pages, enabling efficient memory sharing across requests.
- **Continuous Batching** - unlike static batching, new requests join the batch as soon as there's room, no waiting for the whole batch to finish.
- **KV Cache** - stores computed attention keys/values so they don't need recalculation. This is what consumes most VRAM after model weights.
- **Prefill vs Decode** - prefill processes the entire prompt at once (compute-bound), decode generates one token at a time (memory-bound). vLLM optimizes both.
- **Chunked Prefill** - splits long prompts into chunks so decode requests aren't starved while a big prompt is being processed.
