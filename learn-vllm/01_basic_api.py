"""
Lesson 1: The Basics - OpenAI-Compatible API

vLLM serves an OpenAI-compatible API. This means any code or tool
that works with OpenAI's API works with vLLM - just change the base URL.

Prerequisites:
  pip install openai

Make sure vLLM is running on localhost:8000 before running this script.
"""

from openai import OpenAI

# Point the OpenAI client at your local vLLM server
# No real API key needed - vLLM doesn't check it
client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="none",
)

# --- List available models ---
print("=== Available Models ===")
models = client.models.list()
for model in models.data:
    print(f"  {model.id} (max_len: {model.max_model_len})")

# --- Chat Completions (conversational) ---
print("\n=== Chat Completion ===")
response = client.chat.completions.create(
    model="Qwen/Qwen3-VL-4B-Instruct",
    messages=[
        {"role": "system", "content": "You are a helpful assistant. Be concise."},
        {"role": "user", "content": "What is vLLM and why is it useful?"},
    ],
    max_tokens=200,
)
print(f"Response: {response.choices[0].message.content}")
print(f"Tokens used: {response.usage.prompt_tokens} prompt + {response.usage.completion_tokens} completion")

# --- Raw Completions (prompt-based, no chat format) ---
print("\n=== Raw Completion ===")
response = client.completions.create(
    model="Qwen/Qwen3-VL-4B-Instruct",
    prompt="The three most important things about vLLM are:",
    max_tokens=150,
)
print(f"Response: {response.choices[0].text}")

# --- Multi-turn conversation ---
print("\n=== Multi-turn Chat ===")
messages = [
    {"role": "system", "content": "You are a Python tutor. Be concise."},
    {"role": "user", "content": "What is a list comprehension?"},
]

response = client.chat.completions.create(
    model="Qwen/Qwen3-VL-4B-Instruct",
    messages=messages,
    max_tokens=150,
)
assistant_reply = response.choices[0].message.content
print(f"Assistant: {assistant_reply}")

# Add assistant's reply and ask a follow-up
messages.append({"role": "assistant", "content": assistant_reply})
messages.append({"role": "user", "content": "Show me a simple example."})

response = client.chat.completions.create(
    model="Qwen/Qwen3-VL-4B-Instruct",
    messages=messages,
    max_tokens=150,
)
print(f"Follow-up: {response.choices[0].message.content}")

print("\n=== Done ===")
print("Key takeaways:")
print("  - vLLM is a drop-in replacement for the OpenAI API")
print("  - Just change base_url to point at your local server")
print("  - Chat completions use messages[], raw completions use prompt")
print("  - The response format is identical to OpenAI's")
