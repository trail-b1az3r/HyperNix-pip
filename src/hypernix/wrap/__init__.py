"""hypernix.wrap — HyperNix's own models inside other libraries' APIs.

HyperNix0xV3, V3-2 and V3-3 (``hnx brew new --arch v3``), and V4, V4.1 and V4.2 with
their MoE forms (``-E v4``, ``v4.1``, ``v4.2``), are not architectures that released
Transformers knows. This package puts them behind the interfaces
those libraries take, so the tools built on them work unchanged:

* **Transformers** (:mod:`hypernix.wrap.hf`): :class:`HyperNixForCausalLM`
  is a ``PreTrainedModel`` with ``generate()``, ``pipeline("text-generation")``,
  ``Trainer``, PEFT, ``save_pretrained`` / ``push_to_hub`` and
  ``AutoModelForCausalLM`` (registered as model type ``hypernix_native``).
  Its forward pass *is* the native model's, so its logits are HyperNix's.
* **lm-evaluation-harness** (:mod:`hypernix.wrap.lmeval`): lm-eval's own
  ``hf`` model run on the wrapper, registered as ``hypernix-hf``.

::

    from hypernix.wrap import from_pretrained

    model, tokenizer = from_pretrained("ray0rf1re/hyperNix.4-nano")   # a folder, name or Hub repo
    out = model.generate(**tokenizer("The tide pool", return_tensors="pt"), max_new_tokens=20)

``hnx-wrap`` is the command line: ``export`` writes a Transformers folder
(loadable with ``trust_remote_code=True`` wherever HyperNix is installed),
``generate`` runs one prompt, and ``lm-eval`` runs lm-eval tasks through
Transformers rather than :mod:`hypernix.benchie.lmeval`'s native runner.
"""
from __future__ import annotations

from typing import Any

__all__ = ["from_pretrained", "load_model", "load_tokenizer", "export", "HyperNixHFConfig",
           "HyperNixForCausalLM", "register", "hf_lm"]

_HF = {"from_pretrained", "load_model", "load_tokenizer", "export", "HyperNixHFConfig",
       "HyperNixForCausalLM", "register"}


def __getattr__(name: str) -> Any:
    # transformers and torch are imported on first use, not with hypernix.
    if name in _HF:
        from . import hf

        return getattr(hf, name)
    if name == "hf_lm":
        from .lmeval import hf_lm

        return hf_lm
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
