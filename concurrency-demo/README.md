# vLLM Single-GPU Concurrency & Memory Behavior Demo

A practical exploration of how vLLM behaves under concurrent load on a single RTX 4090. Gradually ramps concurrent chat requests against a lightweight model and measures how throughput, latency, and memory utilization change as the GPU becomes constrained.

## Why This Project Exists

This repository demonstrates a production-oriented local inference setup using vLLM.

It is designed to:
- Serve modern Hugging Face LLMs locally with OpenAI-compatible APIs
- Run reliably on Windows via WSL or Docker
- Make GPU, memory, and model tradeoffs explicit and configurable

This setup is representative of how I deploy local or edge inference for clients who want:
- Cost control
- Data locality
- Reduced dependency on hosted APIs

## What This Demonstrates

- Local LLM serving with vLLM (OpenAI-compatible API)
- Windows + WSL + Docker deployment strategies
- GPU memory management and model sizing decisions
- Quantized vs full-precision model tradeoffs
- Practical debugging and testing via curl

## Example Client Use Cases

- Internal copilots without sending data to third-party APIs
- Local RAG systems for proprietary documents
- AI features embedded into desktop or on-prem software
- Prototyping before committing to cloud inference costs

## Architecture

```
                        +---------------------+
                        |   Grafana :3000      |
                        |   (dashboard)        |
                        +---------+-----------+
                                  |
                        +---------+-----------+
                        |  Prometheus :9090    |
                        |  (scrapes /metrics)  |
                        +---------+-----------+
                                  |  every 2s
                                  v
+------------------+    +---------------------+
|  Load Generator  |--->|  vLLM Server :8000   |
|  (Python/aiohttp)|    |  (WSL, Phi-3-mini)   |
+------------------+    +---------------------+
        |
        v
  results/*.jsonl ----> analyze_results.py
```

- **vLLM server** runs in WSL with Phi-3-mini-4k-instruct (~3.8B params, ~7GB VRAM)
- **Load generator** runs on Windows, sends streaming requests via aiohttp
- **Prometheus + Grafana** run in Docker, scraping vLLM's `/metrics` endpoint
- **Analysis script** reads JSONL output and produces summary tables and charts

## Observability Snapshot (Single-GPU Baseline Run)

*Baseline single-GPU concurrency run (RTX 4090, Phi-3-mini). Throughput saturates
predictably while p95/p99 latency grows due to batching and queueing; no KV cache
pressure or preemptions observed.*

![Grafana dashboard showing single-GPU vLLM concurrency metrics](images/observability-baseline.png)


## Prerequisites

- WSL (Ubuntu) with vLLM installed at `~/vllm-env/`
- Docker Desktop for Windows
- Python 3.12+ with `aiohttp` installed
- Phi-3-mini-4k-instruct model cached in HuggingFace hub

## Quick start

Three terminals are needed.

### Terminal 1: Start the vLLM server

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

Wait for `Uvicorn running on http://0.0.0.0:8000` to appear.

> **WSL Notes:**
> - `VLLM_ATTENTION_BACKEND=TRITON_ATTN` is required — the default FLASH_ATTN backend hangs on WSL due to flashinfer JIT compilation issues.
> - `--revision` is required to use the locally cached model. Without it, vLLM tries to download the latest revision.
> - vLLM pre-allocates ~90% of GPU memory at startup for the KV cache pool. This is normal. The `kv_cache_usage_perc` metric shows how much of that pool is actually in use.

### Terminal 2: Start the monitoring stack

```
cd C:\ComputerStuff\vLLM\vllm-project\concurrency-demo\monitoring
docker compose up -d
```

Verify:
- Prometheus: http://localhost:9090/targets (vLLM target should show "UP")
- Grafana: http://localhost:3000 (no login needed, find "vLLM Concurrency Demo" dashboard)

### Terminal 3: Run the load test

```
cd C:\ComputerStuff\vLLM\vllm-project\concurrency-demo
python load_generator.py --levels 1,2,4,8,16,32 --requests 20
```

Watch the Grafana dashboard in real-time while it runs.

### Analyze results

```
python analyze_results.py results\run_YYYYMMDD_HHMMSS.jsonl
```

Add `--charts` for matplotlib charts:

```
python analyze_results.py results\run_YYYYMMDD_HHMMSS.jsonl --charts
```

## Load generator options

```
python load_generator.py --help
```

| Flag | Default | Description |
|------|---------|-------------|
| `--server` | `http://localhost:8000` | vLLM server URL |
| `--levels` | `1,2,4,8,16,32` | Comma-separated concurrency levels |
| `--requests` | `20` | Requests per concurrency level |
| `--ramp-delay` | `2.0` | Seconds to pause between levels |
| `--timeout` | `120` | Per-request timeout in seconds |
| `--output` | `results/run_<timestamp>.jsonl` | Output file path |

Quick smoke test: `python load_generator.py --levels 1,2 --requests 3`

## Grafana dashboard panels

| Panel | Metric | What to watch for |
|-------|--------|-------------------|
| Requests Running/Waiting | `num_requests_running`, `num_requests_waiting` | Waiting count grows when concurrency exceeds GPU capacity |
| KV Cache Usage % | `kv_cache_usage_perc` | Rises with active sequences; threshold lines at 70% and 90% |
| Token Throughput | `prompt_tokens_total`, `generation_tokens_total` | Decode tok/s should rise then plateau with concurrency |
| Time to First Token | `time_to_first_token_seconds` p50/p95/p99 | TTFT degrades as prefill competes with decode |
| Inter-Token Latency | `inter_token_latency_seconds` p50/p95/p99 | Should stay relatively flat until memory pressure |
| E2E Request Latency | `e2e_request_latency_seconds` p50/p95/p99 | Grows with concurrency as requests share GPU time |
| Preemptions | `num_preemptions_total` | Spikes when KV cache is full and sequences get evicted |
| Queue Wait Time | `request_queue_time_seconds` p50/p95/p99 | Shows how long requests wait before processing starts |

## Interpreting results

**Healthy scaling** (low concurrency): throughput increases with concurrency while TTFT and ITL stay flat. Continuous batching is efficiently sharing GPU compute.

**Saturation** (medium concurrency): throughput plateaus, TTFT starts climbing, E2E latency grows. The GPU is fully utilized but not yet memory-constrained.

**Breakdown** (high concurrency): KV cache hits 90%+, preemptions appear, TTFT spikes dramatically, throughput may drop. The system is evicting active sequences to make room for new ones.

With Phi-3-mini on RTX 4090 (~14GB KV cache headroom, 4K context), the system handles concurrency 32 comfortably. To observe memory pressure, use longer sequences, higher concurrency, or a larger model.

## Shutting down

```
cd C:\ComputerStuff\vLLM\vllm-project\concurrency-demo\monitoring
docker compose down
```

Stop the vLLM server with Ctrl+C in Terminal 1.

## Troubleshooting

**Prometheus target shows DOWN**: vLLM must be running and accessible. Test with `curl http://localhost:8000/health` from a Windows terminal. If using WSL `networkingMode=mirrored`, `host.docker.internal` may not resolve correctly — find the WSL IP with `wsl hostname -I` and update `monitoring/prometheus.yml`.

**Grafana panels show "No data"**: Check that Prometheus is scraping successfully at http://localhost:9090/targets. The dashboard auto-refreshes every 5 seconds; data appears after vLLM processes at least one request.

**vLLM startup fails**: Ensure `VLLM_ATTENTION_BACKEND=TRITON_ATTN` is set (required on WSL — the default FLASH_ATTN backend hangs). Always use `--revision` to load from the local cache. If the model is not cached, the first startup will download it.

**Port 8000 conflict**: Do not run the root-level `docker-compose.yml` (which starts vLLM in Docker) at the same time as the WSL-based server. Both use port 8000.
