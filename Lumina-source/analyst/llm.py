"""Thin client for a local open-source model served by Ollama."""

from __future__ import annotations

import json
import os
import re

import requests

DEFAULT_HOST = "http://127.0.0.1:11434"
PREFERRED_MODELS = (
    "llama3.2", "llama3.1", "qwen2.5", "phi4", "phi3", "mistral", "gemma", "deepseek",
)


def _host() -> str:
    host = os.environ.get("OLLAMA_HOST", DEFAULT_HOST).strip().rstrip("/")
    if not host.startswith("http"):
        host = f"http://{host}"
    return host


def list_models(timeout: float = 2.5) -> list[str]:
    try:
        response = requests.get(f"{_host()}/api/tags", timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except Exception:
        return []
    return [model.get("name", "") for model in payload.get("models", []) if model.get("name")]


def pick_model(requested: str | None = None) -> str | None:
    models = list_models()
    if not models:
        return None
    if requested and requested in models:
        return requested
    forced = os.environ.get("LUMINA_MODEL")
    if forced and forced in models:
        return forced
    for preferred in PREFERRED_MODELS:
        for model in models:
            if model.split(":")[0] == preferred:
                return model
    return models[0]


def status() -> dict:
    models = list_models()
    return {
        "available": bool(models),
        "model": pick_model(),
        "models": models,
        "host": _host(),
        "engine": "ollama",
    }


def chat(
    messages: list[dict],
    model: str | None = None,
    json_mode: bool = False,
    temperature: float = 0.1,
    timeout: float = 180.0,
    max_tokens: int = 400,
) -> str | None:
    """Return the model's reply, or None if no local model is reachable."""
    chosen = model or pick_model()
    if not chosen:
        return None
    body = {
        "model": chosen,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature, "num_ctx": 8192, "num_predict": max_tokens},
    }
    if json_mode:
        body["format"] = "json"
    try:
        response = requests.post(f"{_host()}/api/chat", json=body, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except Exception:
        return None
    content = (payload.get("message") or {}).get("content") or ""
    return content.strip() or None


def extract_json(text: str | None) -> dict | None:
    """Best-effort parse of a JSON object out of a local model's reply."""
    if not text:
        return None
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?|```$", "", cleaned, flags=re.MULTILINE).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        return None
    candidate = cleaned[start:end + 1]
    for attempt in (candidate, re.sub(r",\s*([}\]])", r"\1", candidate)):
        try:
            parsed = json.loads(attempt)
        except Exception:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None
