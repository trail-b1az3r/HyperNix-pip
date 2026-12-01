"""hypernix.benchie.models — the model under test.

* ``openai``: any OpenAI-compatible chat endpoint — T1 (``hnx-t1``), LM
  Studio, llama.cpp's server, ``hnx strife serve``, vLLM, Ollama's
  ``/v1``, or a hosted API. The key comes from ``--key`` or an environment
  variable, never from the command line by default.
* ``strife``: a GGUF file run in this process by Strife, HyperNix's own
  runtime. Nothing is downloaded.

Every model is asked with temperature 0 unless told otherwise, so a run can
be repeated.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..security import safeurl

__all__ = ["Model", "Reply", "OpenAIModel", "StrifeModel", "open_model"]


@dataclass
class Reply:
    text: str
    seconds: float
    tokens: int | None = None
    error: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


class Model(Protocol):
    name: str

    def ask(self, messages: list[dict[str, str]]) -> Reply: ...

    def describe(self) -> dict[str, Any]: ...


class OpenAIModel:
    def __init__(self, base_url: str, model: str, *, key: str | None = None,
                 temperature: float = 0.0, max_tokens: int = 512, timeout: float = 300.0,
                 retries: int = 2) -> None:
        base = base_url.rstrip("/")
        self.url = base if base.endswith("/chat/completions") else (
            base + ("/chat/completions" if base.endswith("/v1") else "/v1/chat/completions"))
        self.name = model
        self.key = key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retries = retries

    def describe(self) -> dict[str, Any]:
        return {"backend": "openai", "url": self.url, "model": self.name,
                "temperature": self.temperature, "max_tokens": self.max_tokens}

    def ask(self, messages: list[dict[str, str]]) -> Reply:
        body = json.dumps({"model": self.name, "messages": messages, "temperature": self.temperature,
                           "max_tokens": self.max_tokens, "stream": False}).encode()
        headers = {"Content-Type": "application/json", "User-Agent": "hypernix-benchie"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        last = ""
        started = time.perf_counter()
        for attempt in range(self.retries + 1):
            request = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
            try:
                with safeurl.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read().decode("utf-8"))
                choice = (data.get("choices") or [{}])[0]
                text = (choice.get("message") or {}).get("content") or choice.get("text") or ""
                usage = data.get("usage") or {}
                return Reply(text, time.perf_counter() - started, usage.get("completion_tokens"))
            except urllib.error.HTTPError as exc:
                last = f"HTTP {exc.code}: {exc.read()[:300].decode('utf-8', 'replace')}"
                if exc.code < 500 and exc.code != 429:
                    break
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                last = f"{type(exc).__name__}: {exc}"
            time.sleep(min(8.0, 0.5 * 2 ** attempt))
        return Reply("", time.perf_counter() - started, error=last)


class StrifeModel:
    def __init__(self, path: str, *, n_ctx: int = 4096, max_tokens: int = 512,
                 temperature: float = 0.0, gpu_layers: int = 0) -> None:
        from hypernix.strife.engine import Engine
        from hypernix.strife.sampler import SamplerConfig

        self.engine = Engine(path, n_ctx=n_ctx, gpu_layers=gpu_layers)
        self.name = os.path.basename(path)
        self.max_tokens = max_tokens
        self.sampling = SamplerConfig(temperature=temperature, top_k=1 if temperature == 0 else 40,
                                      repeat_penalty=1.0, seed=0)

    def describe(self) -> dict[str, Any]:
        return {"backend": "strife", "model": self.name, "max_tokens": self.max_tokens,
                "temperature": self.sampling.temperature}

    def ask(self, messages: list[dict[str, str]]) -> Reply:
        started = time.perf_counter()
        try:
            result = self.engine.generate(messages=messages, max_tokens=self.max_tokens,
                                          sampling=self.sampling)
        except Exception as exc:  # noqa: BLE001 - one failed item is a result
            return Reply("", time.perf_counter() - started, error=f"{type(exc).__name__}: {exc}")
        return Reply(result.text, time.perf_counter() - started, len(result.tokens))


def open_model(spec: dict[str, Any]) -> Model:
    """``{"backend": "openai", "url": ..., "model": ..., "key_env": ...}`` or
    ``{"backend": "strife", "path": ...}``, plus ``max_tokens``/``temperature``."""
    backend = spec.get("backend", "openai")
    common = {"max_tokens": int(spec.get("max_tokens", 512)),
              "temperature": float(spec.get("temperature", 0.0))}
    if backend == "openai":
        if not spec.get("url") or not spec.get("model"):
            raise ValueError("an openai model needs a url and a model name")
        key = spec.get("key") or os.environ.get(spec.get("key_env") or "BENCHIE_API_KEY")
        return OpenAIModel(spec["url"], spec["model"], key=key, **common)
    if backend == "strife":
        if not spec.get("path"):
            raise ValueError("a strife model needs the path of a .gguf file")
        return StrifeModel(spec["path"], n_ctx=int(spec.get("n_ctx", 4096)),
                           gpu_layers=int(spec.get("gpu_layers", 0)), **common)
    raise ValueError(f"backend is openai or strife, not {backend!r}")
