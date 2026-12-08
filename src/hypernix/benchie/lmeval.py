"""hypernix.benchie.lmeval — EleutherAI's lm-evaluation-harness on HyperNix's own models.

``benchie lm-eval SOURCE --tasks hellaswag,arc_easy`` runs any lm-eval task
on a native HyperNix model (HyperNix0xV2, V3, V3-2, V3-3) in this process.
*SOURCE* is a folder, a brewed model's name or a Hub repo, downloaded when
needed (:func:`hypernix.benchie.hnx.resolve`): no GGUF, no llama.cpp
server. Each task's result is saved as a Benchie run (``lm-eval:<task>``),
so ``benchie runs`` and the local leaderboards show it beside Benchie's own.

The model is also registered with lm-eval as ``hypernix``, so once this
module is imported lm-eval's own entry points take it too::

    import hypernix.benchie.lmeval, lm_eval
    lm_eval.simple_evaluate(model="hypernix", model_args="pretrained=owner/name,loops=4",
                            tasks=["hellaswag"])

Requests are scored one at a time with the full sequence (V3 and V3-2 have
no KV cache; padded batches would pool padding into chunk summaries), so
``batch_size`` is accepted and ignored. Needs ``pip install hypernix[lmeval]``.
"""
from __future__ import annotations

import json
import math
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

__all__ = ["lm_class", "run", "primary_metric", "LMEvalMissing"]

INSTALL_HINT = "lm-eval is not installed: pip install 'hypernix[lmeval]' (or pip install lm-eval)"

#: Which of a task's metrics a run's "accuracy" is, in order of preference.
PREFERRED_METRICS = ("acc_norm", "acc", "exact_match", "f1", "mc2", "word_perplexity")


class LMEvalMissing(RuntimeError):
    pass


_LM_CLASS: Any = None


def lm_class() -> Any:
    """The ``lm_eval`` model class for HyperNix models (registered as ``hypernix``)."""
    global _LM_CLASS
    if _LM_CLASS is not None:
        return _LM_CLASS
    try:
        # lm-eval fills its registry with its own models only while the registry is
        # empty; registering first would hide "hf", "vllm" and the rest.
        import lm_eval.models  # noqa: F401
        from lm_eval.api.model import LM
        from lm_eval.api.registry import register_model
    except ImportError as exc:
        raise LMEvalMissing(INSTALL_HINT) from exc

    from .hnx import HyperNixRunner

    class HyperNixLM(LM):
        """lm-eval's view of a :class:`~hypernix.benchie.hnx.HyperNixRunner`."""

        def __init__(self, pretrained: str, device: str | None = None, dtype: str = "float32",
                     loops: int | str | None = None, max_length: int | str | None = None,
                     max_gen_toks: int | str = 256, progress: Callable[[str, int, int], None] | None = None,
                     **_ignored: Any) -> None:
            super().__init__()
            self.runner = HyperNixRunner(str(pretrained), device=device, dtype=dtype,
                                         loops=int(loops) if loops else None,
                                         max_length=int(max_length) if max_length else None)
            self.max_gen_toks = int(max_gen_toks)
            self.progress = progress

        @classmethod
        def create_from_arg_string(cls, arg_string: str, additional_config: dict | None = None) -> HyperNixLM:
            from lm_eval.utils import simple_parse_args_string

            args = simple_parse_args_string(arg_string)
            extra = {k: v for k, v in (additional_config or {}).items() if v is not None and k == "device"}
            return cls(**args, **extra)

        # lm-eval reads these for chat templates and caching.
        @property
        def tokenizer_name(self) -> str:
            return self.runner.name

        def apply_chat_template(self, chat_history: list[dict[str, str]], add_generation_prompt: bool = True) -> str:
            return self.runner.decode(self.runner.oven._format_chat(chat_history))

        def _tick(self, kind: str, done: int, total: int) -> None:
            if self.progress is not None:
                self.progress(kind, done, total)

        def _pair(self, context: str, continuation: str) -> tuple[list[int], list[int]]:
            # As HF's model does: trailing spaces belong to the continuation, and the
            # continuation is what encoding the whole adds after the context.
            spaces = len(context) - len(context.rstrip())
            if spaces:
                continuation, context = context[-spaces:] + continuation, context[:-spaces]
            if not context:
                return [self.runner.eot_id], self.runner.encode(continuation)
            whole = self.runner.encode(context + continuation)
            head = self.runner.encode(context)
            if whole[: len(head)] != head:  # a merge across the boundary: score the pieces apart
                return head, self.runner.encode(continuation)
            return head, whole[len(head):]

        def loglikelihood(self, requests: list[Any], disable_tqdm: bool = False) -> list[tuple[float, bool]]:
            out = []
            for i, request in enumerate(requests):
                context, continuation = request.args
                out.append(self.runner.loglikelihood(*self._pair(context, continuation)))
                self._tick("loglikelihood", i + 1, len(requests))
            return out

        def loglikelihood_rolling(self, requests: list[Any], disable_tqdm: bool = False) -> list[float]:
            out = []
            for i, request in enumerate(requests):
                out.append(self.runner.rolling_loglikelihood(self.runner.encode(request.args[0])))
                self._tick("loglikelihood_rolling", i + 1, len(requests))
            return out

        def generate_until(self, requests: list[Any], disable_tqdm: bool = False) -> list[str]:
            out = []
            for i, request in enumerate(requests):
                context, kwargs = request.args
                kwargs = dict(kwargs or {})
                until = kwargs.get("until") or []
                if isinstance(until, str):
                    until = [until]
                temperature = float(kwargs.get("temperature", 0.0)) if kwargs.get("do_sample") else 0.0
                out.append(self.runner.generate(self.runner.encode(context),
                                                max_tokens=int(kwargs.get("max_gen_toks", self.max_gen_toks)),
                                                stop=list(until), temperature=temperature))
                self._tick("generate_until", i + 1, len(requests))
            return out

    _LM_CLASS = register_model("hypernix")(HyperNixLM)
    return _LM_CLASS


def primary_metric(task_result: dict[str, Any]) -> tuple[str, float, float | None] | None:
    """``(metric, value, stderr)`` a task's run is ranked by."""
    numeric = {k: v for k, v in task_result.items()
               if "," in k and isinstance(v, (int, float)) and not k.split(",")[0].endswith("_stderr")}
    for name in PREFERRED_METRICS:
        for key, value in numeric.items():
            metric, _, flt = key.partition(",")
            if metric == name:
                stderr = task_result.get(f"{metric}_stderr,{flt}")
                return key, float(value), float(stderr) if isinstance(stderr, (int, float)) else None
    if numeric:
        key, value = next(iter(numeric.items()))
        return key, float(value), None
    return None


def _record(task: str, result: dict[str, Any], samples: int | None, model: dict[str, Any],
            settings: dict[str, Any], started: str) -> dict[str, Any]:
    pick = primary_metric(result)
    summary: dict[str, Any] = {"scored": samples, "metrics": {k: v for k, v in result.items() if "," in k}}
    if pick is not None:
        key, value, stderr = pick
        bounded = not key.startswith("word_perplexity")
        summary.update({"metric": key, "accuracy": round(value, 6) if bounded else None, "value": value})
        if stderr is not None and not math.isnan(stderr):
            summary["ci95"] = [round(max(0.0, value - 1.96 * stderr), 6), round(min(1.0, value + 1.96 * stderr), 6)]
    return {"id": f"{time.strftime('%Y%m%d-%H%M%S')}-lm-eval_{task}-{uuid.uuid4().hex[:6]}",
            "benchmark": {"id": f"lm-eval:{task}", "name": f"lm-eval {task}", "kind": "lm-eval"},
            "model": model, "settings": settings, "started": started,
            "ended": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "status": "done", "summary": summary}


def run(source: str, tasks: list[str], *, num_fewshot: int | None = None, limit: int | float | None = None,
        device: str | None = None, dtype: str = "float32", loops: int | None = None,
        max_length: int | None = None, max_gen_toks: int = 256, apply_chat_template: bool = False,
        log_samples: bool = False, root: Path | None = None,
        progress: Callable[[str, int, int], None] | None = None, engine: str = "native",
        batch_size: int | str = 1) -> list[dict[str, Any]]:
    """Run lm-eval *tasks* on a HyperNix model; save and return one Benchie run per task.

    *engine* ``"native"`` scores with HyperNix's own runner; ``"hf"`` runs
    lm-eval's Transformers model on :mod:`hypernix.wrap` (batched, *batch_size*).
    """
    if engine not in ("native", "hf"):
        raise ValueError("engine is 'native' or 'hf'")
    try:
        import lm_eval
    except ImportError as exc:
        raise LMEvalMissing(INSTALL_HINT) from exc
    from .runner import runs_dir

    if not tasks:
        raise ValueError("name at least one lm-eval task (lm-eval --tasks list shows them)")
    from .hnx import NotNative, resolve

    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    common = dict(tasks=list(tasks), num_fewshot=num_fewshot, limit=limit, log_samples=log_samples,
                  apply_chat_template=apply_chat_template)
    try:
        folder = resolve(source)
    except NotNative as other:
        # A transformers model in the collection (a Qwen2, say): lm-eval's own "hf" model runs it.
        args: dict[str, Any] = {"pretrained": other.repo, "dtype": dtype}
        if other.revision:
            args["revision"] = other.revision
        if device:
            args["device"] = device
        if max_length:
            args["max_length"] = max_length
        results = lm_eval.simple_evaluate(model="hf", model_args=args, **common)
        model = {"backend": "lm-eval hf", "model": other.repo, "kind": other.kind, "device": device}
    else:
        if engine == "hf":
            from ..wrap.lmeval import hf_lm

            extra: dict[str, Any] = {"max_gen_toks": max_gen_toks}
            if max_length:
                extra["max_length"] = max_length
            hf_model = hf_lm(str(folder), device=device, dtype=dtype, batch_size=batch_size, **extra)
            results = lm_eval.simple_evaluate(model=hf_model, **common)
            cfg = getattr(hf_model.model, "native_config", None)
            model = {"backend": "lm-eval hypernix-hf", "model": getattr(cfg, "name", None) or folder.name,
                     "arch": getattr(cfg, "arch", None), "source": str(folder),
                     "device": str(hf_model.model.device), "dtype": dtype}
        else:
            lm = lm_class()(pretrained=str(folder), device=device, dtype=dtype, loops=loops,
                            max_length=max_length, max_gen_toks=max_gen_toks, progress=progress)
            results = lm_eval.simple_evaluate(model=lm, **common)
            model = lm.runner.describe()
    if not results:
        return []
    settings = {"tasks": list(tasks), "num_fewshot": num_fewshot, "limit": limit,
                "apply_chat_template": apply_chat_template, "lm_eval": getattr(lm_eval, "__version__", "")}
    root = root or runs_dir()
    records = []
    for task, result in (results.get("results") or {}).items():
        n = ((results.get("n-samples") or {}).get(task) or {}).get("effective")
        record = _record(task, result, n, model, settings, started)
        folder = root / record["id"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "run.json").write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
        extra = {"results": result, "config": (results.get("configs") or {}).get(task),
                 "versions": (results.get("versions") or {}).get(task)}
        if log_samples:
            extra["samples"] = (results.get("samples") or {}).get(task)
        (folder / "lm_eval.json").write_text(json.dumps(extra, indent=2, default=str) + "\n", encoding="utf-8")
        records.append(record)
    return records


try:  # registered on import, so lm_eval.simple_evaluate(model="hypernix", ...) finds it
    lm_class()
except LMEvalMissing:
    pass
