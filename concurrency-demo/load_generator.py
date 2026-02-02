"""
vLLM Concurrency Load Generator

Sends concurrent streaming chat requests to a vLLM server and measures
per-request timing: TTFT, inter-token latency, total latency, and token counts.
Results are written as JSON Lines for post-hoc analysis.

Usage:
    python load_generator.py
    python load_generator.py --levels 1,2,4 --requests 5
    python load_generator.py --server http://localhost:8000 --output results/my_run.jsonl
"""

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import aiohttp

from prompts import get_prompt

# Default concurrency levels to ramp through
DEFAULT_LEVELS = [1, 2, 4, 8, 16, 32]


async def check_health(session: aiohttp.ClientSession, server_url: str) -> str:
    """Check vLLM server health and return the model name."""
    try:
        async with session.get(f"{server_url}/v1/models", timeout=aiohttp.ClientTimeout(total=10)) as resp:
            if resp.status != 200:
                print(f"Server returned status {resp.status} from /v1/models")
                sys.exit(1)
            data = await resp.json()
            models = data.get("data", [])
            if not models:
                print("Server returned no models.")
                sys.exit(1)
            model_id = models[0]["id"]
            print(f"Server healthy. Model: {model_id}")
            return model_id
    except aiohttp.ClientError as e:
        print(f"Cannot reach vLLM server at {server_url}: {e}")
        print("Start it with:")
        print('  wsl -d Ubuntu -- bash -c "source ~/vllm-env/bin/activate && '
              'python3 -m vllm.entrypoints.openai.api_server '
              '--model microsoft/Phi-3-mini-4k-instruct '
              '--host 0.0.0.0 --port 8000 --enforce-eager"')
        sys.exit(1)


async def send_warmup_requests(
    session: aiohttp.ClientSession, server_url: str, model: str, count: int = 3
):
    """Send a few warmup requests to avoid JIT/allocation skew on first real requests."""
    print(f"Sending {count} warmup requests...", end=" ", flush=True)
    for i in range(count):
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": f"Say hello {i}"}],
            "max_tokens": 10,
            "stream": False,
        }
        try:
            async with session.post(
                f"{server_url}/v1/chat/completions",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as resp:
                await resp.json()
        except Exception:
            pass
    print("done.")


async def send_one_request(
    session: aiohttp.ClientSession,
    server_url: str,
    model: str,
    prompt: dict,
    request_id: int,
    concurrency_level: int,
    request_timeout: float,
) -> dict:
    """
    Send a single streaming chat completion request and measure timing.

    Returns a dict with all per-request metrics.
    """
    messages = prompt["messages"]
    max_tokens = prompt["max_tokens"]
    category = prompt["category"]

    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    result = {
        "request_id": request_id,
        "concurrency_level": concurrency_level,
        "prompt_category": category,
        "prompt_tokens": None,
        "output_tokens": None,
        "ttft_seconds": None,
        "mean_itl_seconds": None,
        "p50_itl_seconds": None,
        "p99_itl_seconds": None,
        "total_latency_seconds": None,
        "success": False,
        "error": None,
        "timestamp_iso": datetime.now(timezone.utc).isoformat(),
    }

    t_start = time.perf_counter()
    t_first_token = None
    chunk_times = []  # timestamps of each content chunk
    content_chunks = []
    prompt_tokens = None
    completion_tokens = None

    try:
        timeout = aiohttp.ClientTimeout(total=request_timeout)
        async with session.post(
            f"{server_url}/v1/chat/completions",
            json=payload,
            timeout=timeout,
        ) as resp:
            if resp.status != 200:
                error_body = await resp.text()
                result["error"] = f"HTTP {resp.status}: {error_body[:200]}"
                result["total_latency_seconds"] = time.perf_counter() - t_start
                return result

            # Parse SSE stream
            buffer = b""
            async for raw_chunk in resp.content.iter_any():
                buffer += raw_chunk
                while b"\n" in buffer:
                    line_bytes, buffer = buffer.split(b"\n", 1)
                    line = line_bytes.decode("utf-8", errors="replace").strip()

                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        continue

                    try:
                        chunk_data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    # Check for usage info (sent in final chunk)
                    usage = chunk_data.get("usage")
                    if usage:
                        prompt_tokens = usage.get("prompt_tokens")
                        completion_tokens = usage.get("completion_tokens")

                    # Check for content delta
                    choices = chunk_data.get("choices", [])
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {})
                    content = delta.get("content")
                    if content:
                        now = time.perf_counter()
                        if t_first_token is None:
                            t_first_token = now
                        chunk_times.append(now)
                        content_chunks.append(content)

        t_end = time.perf_counter()

        # Compute metrics
        total_latency = t_end - t_start
        ttft = (t_first_token - t_start) if t_first_token else total_latency

        # Inter-token latencies
        itl_values = []
        for i in range(1, len(chunk_times)):
            itl_values.append(chunk_times[i] - chunk_times[i - 1])

        mean_itl = sum(itl_values) / len(itl_values) if itl_values else 0.0
        sorted_itl = sorted(itl_values)
        p50_itl = _percentile(sorted_itl, 50) if sorted_itl else 0.0
        p99_itl = _percentile(sorted_itl, 99) if sorted_itl else 0.0

        result.update({
            "prompt_tokens": prompt_tokens,
            "output_tokens": completion_tokens or len(content_chunks),
            "ttft_seconds": round(ttft, 6),
            "mean_itl_seconds": round(mean_itl, 6),
            "p50_itl_seconds": round(p50_itl, 6),
            "p99_itl_seconds": round(p99_itl, 6),
            "total_latency_seconds": round(total_latency, 6),
            "success": True,
        })

    except asyncio.TimeoutError:
        result["error"] = f"Timeout after {request_timeout}s"
        result["total_latency_seconds"] = round(time.perf_counter() - t_start, 6)
    except aiohttp.ClientError as e:
        result["error"] = str(e)
        result["total_latency_seconds"] = round(time.perf_counter() - t_start, 6)
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        result["total_latency_seconds"] = round(time.perf_counter() - t_start, 6)

    return result


def _percentile(sorted_values: list[float], p: float) -> float:
    """Compute p-th percentile (0-100) from a sorted list."""
    if not sorted_values:
        return 0.0
    k = (len(sorted_values) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_values) - 1)
    d = k - f
    return sorted_values[f] + d * (sorted_values[c] - sorted_values[f])


async def run_level(
    session: aiohttp.ClientSession,
    server_url: str,
    model: str,
    level: int,
    requests_per_level: int,
    request_timeout: float,
    output_file,
    start_request_id: int,
) -> list[dict]:
    """Run all requests at a given concurrency level."""
    semaphore = asyncio.Semaphore(level)

    async def bounded_request(req_id: int, prompt: dict) -> dict:
        async with semaphore:
            return await send_one_request(
                session, server_url, model, prompt,
                req_id, level, request_timeout,
            )

    tasks = []
    for i in range(requests_per_level):
        prompt = get_prompt(start_request_id + i)
        tasks.append(bounded_request(start_request_id + i, prompt))

    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Process results
    processed = []
    for r in results:
        if isinstance(r, Exception):
            r = {
                "request_id": -1,
                "concurrency_level": level,
                "success": False,
                "error": f"{type(r).__name__}: {r}",
            }
        output_file.write(json.dumps(r) + "\n")
        output_file.flush()
        processed.append(r)

    return processed


def print_level_summary(level: int, results: list[dict]):
    """Print a concise summary for one concurrency level."""
    successes = [r for r in results if r.get("success")]
    failures = len(results) - len(successes)

    if not successes:
        print(f"  Level {level:>2}: {len(results)} requests, ALL FAILED")
        return

    ttfts = sorted(r["ttft_seconds"] for r in successes)
    itls = sorted(r["mean_itl_seconds"] for r in successes)
    latencies = sorted(r["total_latency_seconds"] for r in successes)
    total_output_tokens = sum(r.get("output_tokens", 0) or 0 for r in successes)

    # Wall-clock throughput: total tokens / time span of this level
    # Approximate by using the max latency (all tasks started ~simultaneously)
    max_latency = max(latencies) if latencies else 1.0
    throughput = total_output_tokens / max_latency if max_latency > 0 else 0

    print(
        f"  Level {level:>2}: "
        f"{len(successes)}/{len(results)} OK | "
        f"TTFT p50={_percentile(ttfts, 50):.3f}s p99={_percentile(ttfts, 99):.3f}s | "
        f"ITL p50={_percentile(itls, 50):.4f}s | "
        f"E2E p50={_percentile(latencies, 50):.2f}s | "
        f"{throughput:.1f} tok/s"
    )
    if failures:
        print(f"           ({failures} failed)")


async def run(args):
    """Main async entry point."""
    levels = [int(x) for x in args.levels.split(",")]
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    connector = aiohttp.TCPConnector(limit=0)  # no connection limit
    async with aiohttp.ClientSession(connector=connector) as session:
        # Health check
        model = await check_health(session, args.server)

        # Warmup
        await send_warmup_requests(session, args.server, model)

        print(f"\nStarting load test")
        print(f"  Levels: {levels}")
        print(f"  Requests per level: {args.requests}")
        print(f"  Output: {output_path}")
        print()

        request_id = 0
        with open(output_path, "w") as f:
            for level in levels:
                print(f"--- Concurrency Level: {level} ---")
                results = await run_level(
                    session, args.server, model, level,
                    args.requests, args.timeout, f, request_id,
                )
                print_level_summary(level, results)
                request_id += args.requests

                # Pause between levels to let metrics settle
                if level != levels[-1]:
                    await asyncio.sleep(args.ramp_delay)

        print(f"\nLoad test complete. Results: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="vLLM Concurrency Load Generator")
    parser.add_argument(
        "--server", default="http://localhost:8000",
        help="vLLM server URL (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--levels", default=",".join(str(x) for x in DEFAULT_LEVELS),
        help="Comma-separated concurrency levels (default: 1,2,4,8,16,32)",
    )
    parser.add_argument(
        "--requests", type=int, default=20,
        help="Requests per concurrency level (default: 20)",
    )
    parser.add_argument(
        "--ramp-delay", type=float, default=2.0,
        help="Seconds to pause between concurrency levels (default: 2.0)",
    )
    parser.add_argument(
        "--timeout", type=float, default=120.0,
        help="Per-request timeout in seconds (default: 120)",
    )
    parser.add_argument(
        "--output", default=None,
        help="Output JSONL file path (default: results/run_<timestamp>.jsonl)",
    )
    args = parser.parse_args()

    if args.output is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = f"results/run_{ts}.jsonl"

    asyncio.run(run(args))


if __name__ == "__main__":
    main()
