"""LLM backends: Ollama (default, fully local) or any OpenAI-compatible API."""

from __future__ import annotations

import json
import os

import requests

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_MODEL = "llama3.2"


class LLMError(RuntimeError):
    """Raised when the LLM backend is unreachable or misconfigured."""


def _ollama_chat(messages: list[dict], model: str, stream: bool):
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={"model": model, "messages": messages, "stream": stream},
            stream=stream,
            timeout=300,
        )
        resp.raise_for_status()
    except requests.ConnectionError as e:
        raise LLMError(
            f"Cannot reach Ollama at {OLLAMA_URL}.\n"
            "  Install:  https://ollama.com/download\n"
            f"  Then run: ollama pull {model}\n"
            "  Or use an OpenAI-compatible API: site2bot <url> --backend openai"
        ) from e
    except requests.HTTPError as e:
        if resp.status_code == 404:
            raise LLMError(f"Model '{model}' not found in Ollama. Run: ollama pull {model}") from e
        raise LLMError(f"Ollama error: {e}") from e

    if not stream:
        yield resp.json()["message"]["content"]
        return
    for line in resp.iter_lines():
        if line:
            data = json.loads(line)
            if content := data.get("message", {}).get("content"):
                yield content


def _openai_chat(messages: list[dict], model: str, stream: bool):
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise LLMError("--backend openai requires the OPENAI_API_KEY environment variable.")

    resp = requests.post(
        f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": model, "messages": messages, "stream": stream},
        stream=stream,
        timeout=300,
    )
    if resp.status_code != 200:
        raise LLMError(f"API error {resp.status_code}: {resp.text[:300]}")

    if not stream:
        yield resp.json()["choices"][0]["message"]["content"]
        return
    for line in resp.iter_lines():
        if not line or not line.startswith(b"data: "):
            continue
        payload = line[len(b"data: "):]
        if payload == b"[DONE]":
            break
        delta = json.loads(payload)["choices"][0].get("delta", {})
        if content := delta.get("content"):
            yield content


def chat(messages: list[dict], model: str = DEFAULT_MODEL, backend: str = "ollama", stream: bool = True):
    """Yield response text pieces from the chosen backend."""
    if backend == "openai":
        yield from _openai_chat(messages, model, stream)
    else:
        yield from _ollama_chat(messages, model, stream)


def check_backend(model: str, backend: str) -> str | None:
    """Return an error string if the backend isn't usable, else None."""
    if backend == "openai":
        return None if os.environ.get("OPENAI_API_KEY") else "OPENAI_API_KEY is not set."
    try:
        resp = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        resp.raise_for_status()
    except requests.RequestException:
        return (
            f"Ollama is not running at {OLLAMA_URL}.\n"
            "Install it from https://ollama.com/download, then:\n"
            f"  ollama pull {model}"
        )
    names = [m["name"] for m in resp.json().get("models", [])]
    if not any(n == model or n.startswith(f"{model}:") for n in names):
        return f"Model '{model}' is not pulled yet. Run: ollama pull {model}"
    return None
