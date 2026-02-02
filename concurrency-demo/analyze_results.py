"""
Analyze concurrency demo results.

Reads JSONL output from load_generator.py and produces a formatted
summary table with per-level statistics. Optionally generates charts.

Usage:
    python analyze_results.py results/run_20260130_153000.jsonl
    python analyze_results.py results/run_20260130_153000.jsonl --charts
"""

import argparse
import json
import sys
from pathlib import Path


def percentile(sorted_values: list[float], p: float) -> float:
    """Compute p-th percentile (0-100) from a sorted list using linear interpolation."""
    if not sorted_values:
        return 0.0
    k = (len(sorted_values) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_values) - 1)
    d = k - f
    return sorted_values[f] + d * (sorted_values[c] - sorted_values[f])


def load_results(path: str) -> list[dict]:
    """Load JSONL results file."""
    results = []
    with open(path) as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                results.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"Warning: skipping malformed line {line_num}: {e}")
    return results


def group_by_level(results: list[dict]) -> dict[int, list[dict]]:
    """Group results by concurrency level, preserving order."""
    levels = {}
    for r in results:
        level = r.get("concurrency_level", 0)
        if level not in levels:
            levels[level] = []
        levels[level].append(r)
    return levels


def compute_level_stats(results: list[dict]) -> dict:
    """Compute statistics for a single concurrency level."""
    successes = [r for r in results if r.get("success")]
    total = len(results)
    ok = len(successes)

    if not successes:
        return {
            "total": total, "ok": 0,
            "ttft_p50": 0, "ttft_p95": 0, "ttft_p99": 0,
            "itl_p50": 0, "itl_p95": 0, "itl_p99": 0,
            "e2e_p50": 0, "e2e_p95": 0, "e2e_p99": 0,
            "throughput": 0,
            "total_output_tokens": 0,
        }

    ttfts = sorted(r["ttft_seconds"] for r in successes if r.get("ttft_seconds") is not None)
    itls = sorted(r["mean_itl_seconds"] for r in successes if r.get("mean_itl_seconds") is not None)
    latencies = sorted(r["total_latency_seconds"] for r in successes if r.get("total_latency_seconds") is not None)

    total_output_tokens = sum(r.get("output_tokens", 0) or 0 for r in successes)
    max_latency = max(latencies) if latencies else 1.0
    throughput = total_output_tokens / max_latency if max_latency > 0 else 0

    return {
        "total": total,
        "ok": ok,
        "ttft_p50": percentile(ttfts, 50),
        "ttft_p95": percentile(ttfts, 95),
        "ttft_p99": percentile(ttfts, 99),
        "itl_p50": percentile(itls, 50),
        "itl_p95": percentile(itls, 95),
        "itl_p99": percentile(itls, 99),
        "e2e_p50": percentile(latencies, 50),
        "e2e_p95": percentile(latencies, 95),
        "e2e_p99": percentile(latencies, 99),
        "throughput": throughput,
        "total_output_tokens": total_output_tokens,
    }


def print_table(levels_stats: dict[int, dict]):
    """Print a formatted ASCII table of results."""
    header = (
        f"{'Level':>5} | {'OK/N':>6} | "
        f"{'TTFT p50':>9} {'TTFT p95':>9} {'TTFT p99':>9} | "
        f"{'ITL p50':>9} {'ITL p95':>9} | "
        f"{'E2E p50':>9} {'E2E p95':>9} | "
        f"{'Tok/s':>8}"
    )
    sep = "-" * len(header)

    print(sep)
    print(header)
    print(sep)

    for level in sorted(levels_stats.keys()):
        s = levels_stats[level]
        print(
            f"{level:>5} | "
            f"{s['ok']:>2}/{s['total']:<3} | "
            f"{s['ttft_p50']:>8.3f}s {s['ttft_p95']:>8.3f}s {s['ttft_p99']:>8.3f}s | "
            f"{s['itl_p50']:>8.4f}s {s['itl_p95']:>8.4f}s | "
            f"{s['e2e_p50']:>8.2f}s {s['e2e_p95']:>8.2f}s | "
            f"{s['throughput']:>8.1f}"
        )

    print(sep)


def print_summary(results: list[dict], levels_stats: dict[int, dict]):
    """Print overall summary information."""
    total_requests = len(results)
    total_ok = sum(1 for r in results if r.get("success"))
    total_tokens = sum(s["total_output_tokens"] for s in levels_stats.values())

    # Find peak throughput level
    peak_level = max(levels_stats, key=lambda l: levels_stats[l]["throughput"])
    peak_throughput = levels_stats[peak_level]["throughput"]

    print(f"\nSummary:")
    print(f"  Total requests:     {total_ok}/{total_requests} succeeded")
    print(f"  Total output tokens: {total_tokens}")
    print(f"  Peak throughput:     {peak_throughput:.1f} tok/s (at concurrency {peak_level})")

    # Find where TTFT starts degrading significantly (>2x baseline)
    sorted_levels = sorted(levels_stats.keys())
    if len(sorted_levels) >= 2:
        baseline_ttft = levels_stats[sorted_levels[0]]["ttft_p50"]
        if baseline_ttft > 0:
            for level in sorted_levels[1:]:
                if levels_stats[level]["ttft_p50"] > baseline_ttft * 2:
                    print(f"  TTFT degradation:    >2x baseline at concurrency {level} "
                          f"({levels_stats[level]['ttft_p50']:.3f}s vs {baseline_ttft:.3f}s baseline)")
                    break


def generate_charts(levels_stats: dict[int, dict], output_dir: Path):
    """Generate matplotlib charts. Fails gracefully if matplotlib is not installed."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed, skipping charts.")
        print("Install with: pip install matplotlib")
        return

    levels = sorted(levels_stats.keys())
    output_dir.mkdir(parents=True, exist_ok=True)

    # Chart 1: TTFT vs Concurrency
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(levels, [levels_stats[l]["ttft_p50"] for l in levels], "o-", label="p50")
    ax.plot(levels, [levels_stats[l]["ttft_p95"] for l in levels], "s--", label="p95")
    ax.plot(levels, [levels_stats[l]["ttft_p99"] for l in levels], "^:", label="p99")
    ax.set_xlabel("Concurrency Level")
    ax.set_ylabel("TTFT (seconds)")
    ax.set_title("Time to First Token vs Concurrency")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(levels)
    path = output_dir / "ttft_vs_concurrency.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")

    # Chart 2: ITL vs Concurrency
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(levels, [levels_stats[l]["itl_p50"] for l in levels], "o-", label="p50")
    ax.plot(levels, [levels_stats[l]["itl_p95"] for l in levels], "s--", label="p95")
    ax.set_xlabel("Concurrency Level")
    ax.set_ylabel("Mean Inter-Token Latency (seconds)")
    ax.set_title("Inter-Token Latency vs Concurrency")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(levels)
    path = output_dir / "itl_vs_concurrency.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")

    # Chart 3: Throughput vs Concurrency
    fig, ax = plt.subplots(figsize=(8, 5))
    throughputs = [levels_stats[l]["throughput"] for l in levels]
    ax.bar(range(len(levels)), throughputs, tick_label=[str(l) for l in levels], color="steelblue")
    ax.set_xlabel("Concurrency Level")
    ax.set_ylabel("Output Tokens/sec")
    ax.set_title("Aggregate Throughput vs Concurrency")
    ax.grid(True, alpha=0.3, axis="y")
    path = output_dir / "throughput_vs_concurrency.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")

    # Chart 4: E2E Latency vs Concurrency
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(levels, [levels_stats[l]["e2e_p50"] for l in levels], "o-", label="p50")
    ax.plot(levels, [levels_stats[l]["e2e_p95"] for l in levels], "s--", label="p95")
    ax.plot(levels, [levels_stats[l]["e2e_p99"] for l in levels], "^:", label="p99")
    ax.set_xlabel("Concurrency Level")
    ax.set_ylabel("E2E Latency (seconds)")
    ax.set_title("End-to-End Latency vs Concurrency")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(levels)
    path = output_dir / "e2e_vs_concurrency.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def main():
    parser = argparse.ArgumentParser(description="Analyze concurrency demo results")
    parser.add_argument("file", help="Path to JSONL results file")
    parser.add_argument("--charts", action="store_true", help="Generate matplotlib charts")
    args = parser.parse_args()

    if not Path(args.file).exists():
        print(f"File not found: {args.file}")
        sys.exit(1)

    results = load_results(args.file)
    if not results:
        print("No results found in file.")
        sys.exit(1)

    print(f"\nConcurrency Demo Results")
    print(f"Source: {args.file}")
    print(f"Total records: {len(results)}")

    levels = group_by_level(results)
    levels_stats = {level: compute_level_stats(recs) for level, recs in levels.items()}

    print()
    print_table(levels_stats)
    print_summary(results, levels_stats)

    if args.charts:
        print(f"\nGenerating charts...")
        chart_dir = Path(args.file).parent
        generate_charts(levels_stats, chart_dir)


if __name__ == "__main__":
    main()
