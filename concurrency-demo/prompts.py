"""
Prompt library for the vLLM concurrency demo.

Provides varied chat prompts in OpenAI messages format to exercise
different prompt lengths and generation patterns. Variety prevents
prefix caching from skewing results.
"""

import random

PROMPTS = [
    # --- SHORT prompts (~10-30 prompt tokens, expect ~50-100 output tokens) ---
    {
        "messages": [
            {"role": "user", "content": "What is the capital of France?"}
        ],
        "max_tokens": 80,
        "category": "short",
    },
    {
        "messages": [
            {"role": "user", "content": "Explain what a hash table is in one paragraph."}
        ],
        "max_tokens": 120,
        "category": "short",
    },
    {
        "messages": [
            {"role": "user", "content": "Write a haiku about programming."}
        ],
        "max_tokens": 60,
        "category": "short",
    },
    {
        "messages": [
            {"role": "user", "content": "What are the three laws of thermodynamics?"}
        ],
        "max_tokens": 150,
        "category": "short",
    },
    {
        "messages": [
            {"role": "user", "content": "List five common sorting algorithms."}
        ],
        "max_tokens": 100,
        "category": "short",
    },
    {
        "messages": [
            {"role": "user", "content": "What is the difference between TCP and UDP?"}
        ],
        "max_tokens": 120,
        "category": "short",
    },
    {
        "messages": [
            {"role": "user", "content": "Define recursion and give a simple example."}
        ],
        "max_tokens": 120,
        "category": "short",
    },
    {
        "messages": [
            {"role": "user", "content": "Why is the sky blue? Keep it brief."}
        ],
        "max_tokens": 100,
        "category": "short",
    },

    # --- MEDIUM prompts (~50-150 prompt tokens, expect ~150-300 output tokens) ---
    {
        "messages": [
            {"role": "user", "content": "Compare Python and Rust for systems programming. List 3 pros and 3 cons of each language."}
        ],
        "max_tokens": 300,
        "category": "medium",
    },
    {
        "messages": [
            {
                "role": "system",
                "content": "You are a science tutor who explains concepts clearly and concisely.",
            },
            {
                "role": "user",
                "content": "Explain how photosynthesis works step by step. Include the light-dependent and light-independent reactions.",
            },
        ],
        "max_tokens": 300,
        "category": "medium",
    },
    {
        "messages": [
            {"role": "user", "content": "Write a short Python function that finds the longest common subsequence of two strings. Include a brief explanation of the approach."}
        ],
        "max_tokens": 300,
        "category": "medium",
    },
    {
        "messages": [
            {
                "role": "system",
                "content": "You are a helpful coding assistant.",
            },
            {
                "role": "user",
                "content": "Explain the difference between concurrency and parallelism. Give a real-world analogy and a programming example for each.",
            },
        ],
        "max_tokens": 250,
        "category": "medium",
    },
    {
        "messages": [
            {"role": "user", "content": "Describe the CAP theorem in distributed systems. What tradeoffs does it force, and how do real databases like MongoDB and Cassandra handle them?"}
        ],
        "max_tokens": 300,
        "category": "medium",
    },
    {
        "messages": [
            {"role": "user", "content": "What is gradient descent? Explain the intuition, the math, and common variants like SGD, Adam, and RMSProp."}
        ],
        "max_tokens": 300,
        "category": "medium",
    },
    {
        "messages": [
            {
                "role": "system",
                "content": "You are a technical writer who explains things simply.",
            },
            {
                "role": "user",
                "content": "Write a beginner-friendly explanation of how DNS works, from typing a URL in a browser to getting the IP address.",
            },
        ],
        "max_tokens": 250,
        "category": "medium",
    },
    {
        "messages": [
            {"role": "user", "content": "What is the difference between a process and a thread? When would you use one over the other? Give examples in the context of a web server."}
        ],
        "max_tokens": 250,
        "category": "medium",
    },

    # --- LONG prompts (~200-500 prompt tokens, expect ~200-500 output tokens) ---
    {
        "messages": [
            {
                "role": "system",
                "content": "You are a senior software engineer conducting a code review.",
            },
            {
                "role": "user",
                "content": "I'm building a REST API with FastAPI. I have a route that accepts a JSON body, validates it with Pydantic, queries a PostgreSQL database using SQLAlchemy, and returns the results. The endpoint is slow under load. What are the most common performance bottlenecks in this stack, and what specific optimizations would you recommend? Consider connection pooling, async vs sync, query optimization, and caching strategies.",
            },
        ],
        "max_tokens": 450,
        "category": "long",
    },
    {
        "messages": [
            {
                "role": "user",
                "content": "I want to understand how transformers work from the ground up. Start with the self-attention mechanism, explain multi-head attention, then cover positional encoding, layer normalization, and the feed-forward layers. Finally, explain how the encoder and decoder differ and how modern decoder-only models like GPT work.",
            },
        ],
        "max_tokens": 500,
        "category": "long",
    },
    {
        "messages": [
            {
                "role": "system",
                "content": "You are a distributed systems architect.",
            },
            {
                "role": "user",
                "content": "Design a URL shortener service that can handle 100 million URLs and 10,000 requests per second. Cover the high-level architecture, database choice, the shortening algorithm, caching layer, and how you would handle redirection. Discuss tradeoffs between consistency and availability.",
            },
        ],
        "max_tokens": 500,
        "category": "long",
    },
    {
        "messages": [
            {
                "role": "user",
                "content": "Explain the memory hierarchy in modern computer systems. Start from CPU registers, go through L1/L2/L3 caches, main memory (DRAM), and storage (SSD/HDD). For each level, explain the approximate size, latency, and bandwidth. Then explain why this hierarchy exists and how programs can be written to take advantage of it through cache-friendly access patterns.",
            },
        ],
        "max_tokens": 450,
        "category": "long",
    },
    {
        "messages": [
            {
                "role": "system",
                "content": "You are a machine learning engineer explaining concepts to a colleague.",
            },
            {
                "role": "user",
                "content": "We need to serve a 7B parameter language model for real-time chat. Walk me through the inference optimization landscape: what is KV caching, how does paged attention work, what is continuous batching vs static batching, and what is speculative decoding? For each technique, explain the problem it solves and the tradeoff it introduces.",
            },
        ],
        "max_tokens": 500,
        "category": "long",
    },
    {
        "messages": [
            {
                "role": "user",
                "content": "Write a detailed comparison of microservices vs monolithic architecture. Cover: development speed, deployment complexity, debugging difficulty, team organization (Conway's Law), data management, network overhead, and operational costs. For each dimension, explain which architecture wins and under what circumstances. Conclude with practical guidance on when to choose each approach.",
            },
        ],
        "max_tokens": 450,
        "category": "long",
    },
    {
        "messages": [
            {
                "role": "system",
                "content": "You are a database expert.",
            },
            {
                "role": "user",
                "content": "Explain B-trees and LSM-trees. How does each structure organize data on disk? What are the read and write amplification characteristics of each? Why do traditional relational databases use B-trees while newer databases like RocksDB and Cassandra use LSM-trees? When would you choose one over the other?",
            },
        ],
        "max_tokens": 450,
        "category": "long",
    },
]


def get_prompt(index: int) -> dict:
    """Get a prompt by index, cycling through the library."""
    return PROMPTS[index % len(PROMPTS)]


def get_random_prompt() -> dict:
    """Get a random prompt from the library."""
    return random.choice(PROMPTS)


if __name__ == "__main__":
    print(f"Prompt library: {len(PROMPTS)} prompts")
    for cat in ("short", "medium", "long"):
        count = sum(1 for p in PROMPTS if p["category"] == cat)
        print(f"  {cat}: {count}")
    print(f"\nSample prompt (index 0):")
    p = get_prompt(0)
    print(f"  Category: {p['category']}")
    print(f"  Max tokens: {p['max_tokens']}")
    print(f"  Messages: {p['messages']}")
