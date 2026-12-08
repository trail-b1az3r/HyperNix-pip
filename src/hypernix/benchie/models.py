"""hypernix.benchie.models — the model under test.

* ``openai``: any OpenAI-compatible chat endpoint — T1 (``hnx-t1``), LM
  Studio, llama.cpp's server, ``hnx strife serve``, vLLM, Ollama's
  ``/v1``, or a hosted API. The key comes from ``--key`` or an environment
  variable, never from the command line by default.
* ``strife``: a GGUF file run in this process by Strife, HyperNix's own
  runtime. Nothing is downloaded.
* ``hypernix``: one of HyperNix's own models (HyperNix0xV2, V3, V3-2,
  V3-3) by folder, brewed name or Hub repo, downloaded when needed
  (:mod:`hypernix.benchie.hnx`). ``runtime="torch"`` (the default) runs it
  in this process; ``runtime="server"`` has HyperLink's managed runner
  convert it to GGUF and serve it with the llama.cpp fork (or its PyTorch
  server when there is no fork build), and stops that server afterwards.
  No manual GGUF, no manual server either way.

Every model is asked with temperature 0 unless told otherwise, so a run can
be repeated.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..security import safeurl

__all__ = ["Model", "Reply", "OpenAIModel", "StrifeModel", "HyperNixModel", "open_model"]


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


class HyperNixModel:
    """A native HyperNix model, in this process or behind a server Benchie starts and stops."""

    def __init__(self, source: str, *, runtime: str = "torch", device: str | None = None,
                 dtype: str = "float32", loops: int | None = None, max_tokens: int = 512,
                 temperature: float = 0.0) -> None:
        from .hnx import HyperNixRunner, resolve

        if runtime not in ("torch", "server"):
            raise ValueError("a hypernix model's runtime is torch or server")
        self.runtime = runtime
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.runner: HyperNixRunner | None = None
        self.server: Any = None
        self.remote: OpenAIModel | None = None
        if runtime == "torch":
            self.runner = HyperNixRunner(source, device=device, dtype=dtype, loops=loops)
            self.name = self.runner.name
            return
        import socket

        from ..hyperlink.managed import ManagedRunner

        folder = resolve(source)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        self.server = ManagedRunner(port=port)
        try:
            label = str(json.loads((folder / "config.json").read_text(encoding="utf-8")).get("name") or "")
        except (OSError, ValueError):
            label = ""
        served = self.server.load(folder, model_id=(label or folder.name).lower(),
                                  backend={"cpu": "cpu", "cuda": "cuda"}.get(device or "", "auto"))
        self.name = served.model_id
        self.served = served
        # Say what is serving the run: with no llama.cpp fork build it is HyperLink's PyTorch
        # server, which is not the runtime that was asked for.
        reason = getattr(served.placement, "reason", "") or ""
        print(f"benchie: --runtime server: {reason or 'served by HyperLink'}", file=sys.stderr)
        self.remote = OpenAIModel(served.base_url, served.model_id, max_tokens=max_tokens, temperature=temperature)

    def describe(self) -> dict[str, Any]:
        if self.runner is not None:
            return {**self.runner.describe(), "runtime": "torch", "max_tokens": self.max_tokens,
                    "temperature": self.temperature}
        assert self.remote is not None
        return {**self.remote.describe(), "backend": "hypernix", "runtime": "server",
                "path": self.served.path, "placement": self.served.placement.to_dict()}

    def ask(self, messages: list[dict[str, str]]) -> Reply:
        if self.remote is not None:
            return self.remote.ask(messages)
        assert self.runner is not None
        started = time.perf_counter()
        try:
            text = self.runner.chat(messages, max_tokens=self.max_tokens, temperature=self.temperature)
        except Exception as exc:  # noqa: BLE001 - one failed item is a result
            return Reply("", time.perf_counter() - started, error=f"{type(exc).__name__}: {exc}")
        return Reply(text, time.perf_counter() - started, len(self.runner.encode(text)))

    def close(self) -> None:
        """Stop the server Benchie started, if it started one."""
        if self.server is not None:
            self.server.unload()
            self.server = None


def open_model(spec: dict[str, Any]) -> Model:
    """``{"backend": "openai", "url": ..., "model": ..., "key_env": ...}``,
    ``{"backend": "strife", "path": ...}`` or ``{"backend": "hypernix", "source": ...,
    "runtime": "torch"|"server", "device", "dtype", "loops"}``, plus ``max_tokens``/``temperature``."""
    backend = spec.get("backend", "openai")
    common: dict[str, Any] = {"max_tokens": int(spec.get("max_tokens", 512)),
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
    if backend == "hypernix":
        source = spec.get("source") or spec.get("path")
        if not source:
            raise ValueError("a hypernix model needs a source: a folder, a brewed model's name, or owner/name")
        loops = spec.get("loops")
        return HyperNixModel(str(source), runtime=str(spec.get("runtime") or "torch"),
                             device=spec.get("device") or None, dtype=str(spec.get("dtype") or "float32"),
                             loops=int(loops) if loops else None, **common)
    raise ValueError(f"backend is openai, strife or hypernix, not {backend!r}")
