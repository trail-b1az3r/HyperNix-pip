"""hypernix.wrap.lmeval — lm-eval's Transformers model (``hf``) on HyperNix models.

:mod:`hypernix.benchie.lmeval` scores requests with HyperNix's own runner.
This runs the same tasks through lm-eval's ``HFLM`` instead, on
:class:`hypernix.wrap.hf.HyperNixForCausalLM`: lm-eval's batching, its
truncation and its generation (Transformers' ``generate``). The two agree
request for request; this one is what to use for a result that is
comparable with lm-eval's ``hf`` numbers for other models.

Registered with lm-eval as ``hypernix-hf`` once imported::

    import hypernix.wrap.lmeval, lm_eval
    lm_eval.simple_evaluate(model="hypernix-hf", model_args="pretrained=ray0rf1re/hyperNix.4-nano",
                            tasks=["arc_easy"])
"""
from __future__ import annotations

from typing import Any

__all__ = ["hf_lm", "lm_class"]

_CLASS: Any = None


def lm_class() -> Any:
    """lm-eval's ``HFLM``, taking a HyperNix source as ``pretrained``; registered as ``hypernix-hf``."""
    global _CLASS
    if _CLASS is not None:
        return _CLASS
    try:
        import lm_eval.models  # noqa: F401  (fills lm-eval's registry before ours is added)
        from lm_eval.api.registry import register_model
        from lm_eval.models.huggingface import HFLM
    except ImportError as exc:
        from ..benchie.lmeval import INSTALL_HINT, LMEvalMissing

        raise LMEvalMissing(INSTALL_HINT) from exc

    class HyperNixHFLM(HFLM):
        """``HFLM`` on a HyperNix0xV3-family model wrapped for Transformers."""

        def __init__(self, pretrained: Any, dtype: str | None = "float32", device: str | None = None,
                     **kwargs: Any) -> None:
            from .hf import PreTrainedTokenizerFast, from_pretrained

            if isinstance(pretrained, str):
                model, tokenizer = from_pretrained(pretrained, device=device, dtype=dtype)
            else:  # already a HyperNixForCausalLM
                model, tokenizer = pretrained, kwargs.pop("tokenizer", None)
                if not isinstance(tokenizer, PreTrainedTokenizerFast):
                    raise ValueError("pass the tokenizer with a model object")
            kwargs.pop("tokenizer", None)
            kwargs.setdefault("max_length", tokenizer.model_max_length)
            self._stops: list[str] = []
            super().__init__(pretrained=model, tokenizer=tokenizer, backend="causal", **kwargs)

        # A stop can be a special token (<|im_end|>, gsm8k's). HFLM cuts its stops out of text
        # decoded without special tokens, so in a batch a row that said <|im_end|> ran on past
        # it. As Benchie's native runner does: end at the first stop in the text with special
        # tokens kept, then decode plainly.
        def _model_generate(self, context: Any, max_length: int, stop: list[str], **generation_kwargs: Any) -> Any:
            self._stops = [s for s in (stop or []) if s]
            return super()._model_generate(context, max_length, stop, **generation_kwargs)

        def tok_decode(self, tokens: Any, skip_special_tokens: bool = True) -> str:
            if skip_special_tokens and self._stops and isinstance(tokens, list):
                for n in range(1, len(tokens) + 1):
                    raw = super().tok_decode(tokens[:n], skip_special_tokens=False)
                    if any(stop in raw for stop in self._stops):
                        tokens = tokens[:n]
                        break
            return super().tok_decode(tokens, skip_special_tokens=skip_special_tokens)

    _CLASS = register_model("hypernix-hf")(HyperNixHFLM)
    return _CLASS


def hf_lm(source: Any, *, tokenizer: Any = None, device: str | None = None, dtype: str = "float32",
          batch_size: int | str = 1, **kwargs: Any) -> Any:
    """An lm-eval model for *source* (a folder, name, Hub repo or ``HyperNixForCausalLM``)."""
    if tokenizer is not None:
        kwargs["tokenizer"] = tokenizer
    return lm_class()(pretrained=source, device=device, dtype=dtype, batch_size=batch_size, **kwargs)


try:  # registered on import, so lm_eval.simple_evaluate(model="hypernix-hf", ...) finds it
    lm_class()
except Exception:  # lm-eval or transformers missing
    pass
