"""Vendor-neutral provider interface plus two implementations.

- FakeProvider: deterministic, no network. Used by tests and benchmarks.
- OpenAICompatProvider: optional, talks to any OpenAI-compatible
  /chat/completions endpoint over httpx. Configured from env vars only;
  nothing in this repo needs it.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from .tokens import count_tokens


@dataclass
class Completion:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float


class ProviderError(Exception):
    """A provider call failed (5xx, 429, connection reset ...)."""


class ProviderTimeout(ProviderError):
    """A provider call took longer than the caller's timeout."""


@runtime_checkable
class LLMProvider(Protocol):
    name: str

    def complete(self, prompt: str, *, timeout_s: float | None = None) -> Completion: ...


class FakeProvider:
    """Deterministic provider: the answer is a hash of the prompt.

    Latency is reported, not slept, so tests stay fast.
    """

    def __init__(self, name: str = "fake", latency_s: float = 0.0):
        self.name = name
        self.latency_s = latency_s
        self.calls = 0

    def complete(self, prompt: str, *, timeout_s: float | None = None) -> Completion:
        self.calls += 1
        digest = hashlib.sha256(prompt.encode()).hexdigest()[:12]
        text = f"[{self.name}] answer-{digest}"
        return Completion(text, self.name, count_tokens(prompt), count_tokens(text), self.latency_s)


class OpenAICompatProvider:
    """Optional real provider. Reads SERVEPAT_BASE_URL, SERVEPAT_MODEL and
    SERVEPAT_API_KEY from the environment. Never used by tests or benchmarks."""

    def __init__(self, base_url: str | None = None, model: str | None = None, api_key: str | None = None):
        self.base_url = (base_url or os.environ.get("SERVEPAT_BASE_URL", "")).rstrip("/")
        self.model = model or os.environ.get("SERVEPAT_MODEL", "")
        self._api_key = api_key or os.environ.get("SERVEPAT_API_KEY", "")
        if not self.base_url or not self.model:
            raise ValueError("set SERVEPAT_BASE_URL and SERVEPAT_MODEL to use OpenAICompatProvider")
        self.name = self.model

    def complete(self, prompt: str, *, timeout_s: float | None = None) -> Completion:
        import time

        import httpx

        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}]}
        t0 = time.perf_counter()
        try:
            r = httpx.post(f"{self.base_url}/chat/completions", json=body, headers=headers, timeout=timeout_s or 30.0)
        except httpx.TimeoutException as e:
            raise ProviderTimeout(str(e)) from e
        except httpx.HTTPError as e:
            raise ProviderError(str(e)) from e
        if r.status_code >= 400:
            raise ProviderError(f"HTTP {r.status_code}")
        data = r.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return Completion(
            text,
            self.model,
            usage.get("prompt_tokens", count_tokens(prompt)),
            usage.get("completion_tokens", count_tokens(text)),
            time.perf_counter() - t0,
        )
