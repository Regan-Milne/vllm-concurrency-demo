# Claude Code Notes

## Shell Commands

- Always use backslash (`\`) line continuations when writing multi-line shell commands. Never rely on the user's terminal to wrap long commands correctly.

## vLLM Server Startup

1. User opens a WSL terminal manually (Command Prompt → `wsl`). Do NOT try to run the server as a background process from Claude Code — output buffering and process management breaks.
2. Activate the venv first: `source ~/vllm-env/bin/activate`
3. FLASH_ATTN backend hangs on WSL with flashinfer JIT compilation. Always use `VLLM_ATTENTION_BACKEND=TRITON_ATTN`.
4. Always specify `--revision` to use the locally cached model and avoid re-downloading. Without it, vLLM tries to fetch the latest revision at ~300kB/s.
5. Working startup command:
   ```bash
   source ~/vllm-env/bin/activate && \
     VLLM_ATTENTION_BACKEND=TRITON_ATTN \
     python3 -m vllm.entrypoints.openai.api_server \
     --model microsoft/Phi-3-mini-4k-instruct \
     --revision 0a67737cc96d2554230f90338b163bc6380a2a85 \
     --host 0.0.0.0 \
     --port 8000
   ```
6. Cached model revisions in WSL (`~/.cache/huggingface/hub/models--microsoft--Phi-3-mini-4k-instruct/snapshots/`):
   - `0a67737cc96d2554230f90338b163bc6380a2a85`
   - `f39ac1d28e925b323eae81227eaba4464caced4e`
7. If GPU memory is leaked from a killed process (`nvidia-smi` shows high usage but no processes), run `wsl --shutdown` from Windows PowerShell, then reopen WSL.

## Monitoring Stack (Grafana + Prometheus)

1. Requires Docker Desktop running on Windows.
2. Start after the vLLM server is already up:
   ```bash
   docker compose -f C:\ComputerStuff\vLLM\vllm-project\concurrency-demo\monitoring\docker-compose.yml up -d
   ```
3. URLs:
   - Grafana: http://localhost:3000 (login: admin / vllm, or anonymous view)
   - Prometheus: http://localhost:9090
   - vLLM raw metrics: http://localhost:8000/metrics
4. Prometheus scrapes vLLM metrics every 2 seconds via `host.docker.internal:8000`.

## Full Startup Sequence

1. Open Command Prompt, run `wsl` to enter WSL Ubuntu
2. Start vLLM server (see "vLLM Server Startup" above)
3. Wait for `Uvicorn running on http://0.0.0.0:8000` in the terminal
4. Open a second terminal, start monitoring stack (see "Monitoring Stack" above)
5. Open Grafana at http://localhost:3000
6. Test API: `curl http://localhost:8000/v1/models`

## Shutdown Sequence

1. `Ctrl+C` the vLLM server in the WSL terminal
2. `docker compose -f C:\ComputerStuff\vLLM\vllm-project\concurrency-demo\monitoring\docker-compose.yml down`
3. If GPU memory is stuck, run `wsl --shutdown` from Windows PowerShell
