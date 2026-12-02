"""Attention backends for HyperNix models.

The native :class:`~hypernix.training.train.HyperNixModel` and
:class:`~hypernix.training.brewer.BrewerAttention` both speak the same
``(batch, heads, sequence, head_dim)`` layout.  This module is the one
place that decides how that layout reaches the GPU:

* ``"sdpa"`` -- PyTorch's fused scaled-dot-product attention.
* ``"eager"`` -- the explicit softmax path, for debugging and very old
  torch builds.
* ``"flash_attn_legacy"`` -- the optional ``flash-attention-legacy``
  package, which is the Pascal / Volta / Turing FlashAttention build.

The legacy package is *optional*.  Nothing here imports it at module
import time, and a request for it on a machine that does not have it
falls back to SDPA with one warning instead of failing a training run.
The same applies to a kernel that raises at run time: the first failure
is reported, the fallback is used, and the run continues.

The backend also understands packed variable-length batches through
``cu_seqlens``.  When the legacy package exposes
``flash_attn_varlen_func`` the packed batch goes straight to it; when it
does not, a block-diagonal SDPA mask keeps documents from attending to
one another.
"""
from __future__ import annotations

import importlib
import math
import warnings
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

__all__ = [
    "ATTENTION_IMPLEMENTATIONS",
    "LegacyOps",
    "attention_forward",
    "flash_available",
    "legacy_ops",
    "resolve_implementation",
    "set_attn_implementation",
    "uses_flash_attention",
]

#: The canonical names accepted by ``attn_implementation``.
ATTENTION_IMPLEMENTATIONS = ("sdpa", "eager", "flash_attn_legacy", "fused")

_ALIASES = {
    "sdpa": "sdpa",
    "math": "eager",
    "eager": "eager",
    "flash": "flash_attn_legacy",
    "flash_attn": "flash_attn_legacy",
    "flash_attention": "flash_attn_legacy",
    "flash_attn_legacy": "flash_attn_legacy",
    "flash_attention_legacy": "flash_attn_legacy",
    "flash-attn-legacy": "flash_attn_legacy",
    "flash_attention_2": "flash_attn_legacy",
    "flash-attention-2": "flash_attn_legacy",
    # SM 8.0+ Triton / Pascal SM 6.x native dispatcher.
    "fused": "fused",
    "fused_attention": "fused",
    "auto": "fused",
}

#: Modules that may contain the legacy kernels.  The first one with a
#: usable ``flash_attn_func`` / ``flash_attn_varlen_func`` wins.
_FLASH_MODULES = (
    "flash_attn_legacy",
    "flash_attn_legacy.flash_attn_interface",
    "flash_attn_legacy.ops",
    "flash_attn",
    "flash_attn.flash_attn_interface",
)

#: Functions the hybrid (Qwen3.5-class) adapter looks for.
_HYBRID_FUNCTIONS = (
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "chunk_gated_delta_rule",
    "fused_recurrent_gated_delta_rule",
    "fused_chunk_gated_delta_rule",
    "linear",
)

_PROBE: tuple[Any | None, str] | None = None
_WARNED: set[str] = set()


def _warn_once(key: str, message: str) -> None:
    if key in _WARNED:
        return
    _WARNED.add(key)
    warnings.warn(message, RuntimeWarning, stacklevel=3)


def _candidate(module: Any, name: str) -> Any:
    value = getattr(module, name, None)
    return value if callable(value) else None


def _probe_flash() -> tuple[Any | None, str]:
    """The first importable module that has a legacy FlashAttention callable."""
    global _PROBE
    if _PROBE is not None:
        return _PROBE
    tried: list[str] = []
    for name in _FLASH_MODULES:
        try:
            module = importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - any import failure means "absent"
            tried.append(f"{name}: {exc.__class__.__name__}")
            continue
        if _candidate(module, "flash_attn_func") or _candidate(module, "flash_attn_varlen_func"):
            _PROBE = (module, f"loaded {name}")
            return _PROBE
        tried.append(f"{name}: no flash_attn_func")
    _PROBE = (None, "not installed (" + "; ".join(tried) + ")")
    return _PROBE


@dataclass(frozen=True)
class LegacyOps:
    """What the installed legacy package actually exposes.

    A field is ``None`` when the package is absent or does not provide
    that entry point.  Callers should check before using one; the hybrid
    adapter and the varlen path both do.
    """

    module: Any | None
    reason: str
    flash_attn_func: Any | None = None
    flash_attn_varlen_func: Any | None = None
    causal_conv1d_fn: Any | None = None
    causal_conv1d_update: Any | None = None
    chunk_gated_delta_rule: Any | None = None
    fused_recurrent_gated_delta_rule: Any | None = None
    fused_chunk_gated_delta_rule: Any | None = None
    linear: Any | None = None

    @property
    def available(self) -> bool:
        return self.flash_attn_func is not None or self.flash_attn_varlen_func is not None

    @property
    def supports_varlen(self) -> bool:
        return self.flash_attn_varlen_func is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "reason": self.reason,
            "flash_attn_func": self.flash_attn_func is not None,
            "flash_attn_varlen_func": self.flash_attn_varlen_func is not None,
            "causal_conv1d_fn": self.causal_conv1d_fn is not None,
            "chunk_gated_delta_rule": self.chunk_gated_delta_rule is not None,
            "fused_recurrent_gated_delta_rule": self.fused_recurrent_gated_delta_rule is not None,
            "linear": self.linear is not None,
        }


def legacy_ops() -> LegacyOps:
    """Probe and describe the optional ``flash-attention-legacy`` package.

    The result is cached.  Importing this module never imports the
    package; calling this function does, and only once.
    """
    module, reason = _probe_flash()
    if module is None:
        return LegacyOps(module=None, reason=reason)
    found = {name: _candidate(module, name) for name in _HYBRID_FUNCTIONS}
    # Some builds keep the fused ops in a sibling module.
    for sibling in ("ops", "flash_attn_interface"):
        try:
            child = importlib.import_module(f"{module.__name__}.{sibling}")
        except Exception:  # noqa: BLE001 - optional layout
            continue
        for name in _HYBRID_FUNCTIONS:
            found.setdefault(name, None)
            if found[name] is None:
                found[name] = _candidate(child, name)
    return LegacyOps(
        module=module,
        reason=reason,
        flash_attn_func=_candidate(module, "flash_attn_func"),
        flash_attn_varlen_func=_candidate(module, "flash_attn_varlen_func"),
        **{name: found[name] for name in _HYBRID_FUNCTIONS},
    )


def flash_available() -> bool:
    """True when a legacy FlashAttention callable can be imported."""
    return legacy_ops().available


def resolve_implementation(requested: str | None, *, strict: bool = False) -> str:
    """Canonicalise *requested* and degrade cleanly when it is unavailable.

    ``strict=True`` raises instead of falling back.  That is for tests and
    for callers that would rather refuse a run than silently train on a
    different kernel.
    """
    name = (requested or "sdpa").strip().lower()
    canonical = _ALIASES.get(name)
    if canonical is None:
        raise ValueError(
            f"attn_implementation must be one of {', '.join(ATTENTION_IMPLEMENTATIONS)}, "
            f"not {requested!r}"
        )
    if canonical != "flash_attn_legacy":
        return canonical
    ops = legacy_ops()
    if ops.available:
        return canonical
    message = (
        "attn_implementation='flash_attn_legacy' was requested but the "
        f"flash-attention-legacy package is unavailable ({ops.reason}); "
        "falling back to PyTorch SDPA. Install the legacy package to use it."
    )
    if strict:
        raise RuntimeError(message)
    _warn_once("flash-unavailable", message)
    return "sdpa"


def uses_flash_attention(implementation: str | None) -> bool:
    """True when *implementation* should receive unexpanded GQA/MQA K/V.

    Both the legacy FlashAttention kernels and the fused Triton/native
    dispatcher understand a K/V head count smaller than Q's.
    """
    return resolve_implementation(implementation) in {"flash_attn_legacy", "fused"}


def _is_dense_4d(t: torch.Tensor) -> bool:
    return t.dim() == 4


def _to_bthd(t: torch.Tensor) -> torch.Tensor:
    """``(B, H, T, D)`` -> ``(B, T, H, D)``; other layouts pass through."""
    if t.dim() == 4:
        return t.transpose(1, 2)
    return t


def _to_bhtd(t: torch.Tensor) -> torch.Tensor:
    """``(B, T, H, D)`` -> ``(B, H, T, D)``; other layouts pass through."""
    if t.dim() == 4:
        return t.transpose(1, 2)
    return t


def _to_thd(t: torch.Tensor) -> torch.Tensor:
    """Flatten a packed batch to ``(total, H, D)``."""
    if t.dim() == 4:
        if t.shape[0] != 1:
            raise ValueError("packed attention expects a batch of one packed sequence")
        _, heads, total, head_dim = t.shape
        return t.transpose(1, 2).reshape(total, heads, head_dim)
    return t


def _from_thd(t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    if like.dim() == 4:
        _, heads, total, head_dim = like.shape
        return t.reshape(1, total, heads, head_dim).transpose(1, 2)
    return t


def _sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool,
    dropout_p: float,
    scale: float | None,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    kwargs: dict[str, Any] = {
        "attn_mask": attn_mask,
        "dropout_p": dropout_p if dropout_p > 0 else 0.0,
        "is_causal": causal if attn_mask is None else False,
    }
    if scale is not None:
        kwargs["scale"] = scale
    try:
        return F.scaled_dot_product_attention(q, k, v, **kwargs)
    except TypeError:
        # torch < 2.1 has no ``scale`` argument.  Fold it into q instead.
        if scale is not None:
            q = q * (scale * math.sqrt(q.shape[-1]))
            kwargs.pop("scale", None)
        return F.scaled_dot_product_attention(q, k, v, **kwargs)


def _varlen_mask(
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    total_q: int,
    total_k: int,
    *,
    causal: bool,
    device: torch.device,
) -> torch.Tensor:
    """A boolean ``(1, 1, total_q, total_k)`` document + causal mask."""
    cu_q = cu_seqlens_q.to(device=device, dtype=torch.long)
    cu_k = cu_seqlens_k.to(device=device, dtype=torch.long)
    q_lens = cu_q[1:] - cu_q[:-1]
    k_lens = cu_k[1:] - cu_k[:-1]
    if int(q_lens.sum()) != total_q or int(k_lens.sum()) != total_k:
        raise ValueError("cu_seqlens does not sum to the packed sequence length")
    q_ids = torch.repeat_interleave(torch.arange(q_lens.numel(), device=device), q_lens)
    k_ids = torch.repeat_interleave(torch.arange(k_lens.numel(), device=device), k_lens)
    q_pos = torch.arange(total_q, device=device) - torch.repeat_interleave(cu_q[:-1], q_lens)
    k_pos = torch.arange(total_k, device=device) - torch.repeat_interleave(cu_k[:-1], k_lens)
    allow = q_ids[:, None] == k_ids[None, :]
    if causal:
        allow = allow & (q_pos[:, None] >= k_pos[None, :])
    return allow.unsqueeze(0).unsqueeze(0)


def _sdpa_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    causal: bool,
    dropout_p: float,
    scale: float | None,
) -> torch.Tensor:
    q_thd, k_thd, v_thd = _to_thd(q), _to_thd(k), _to_thd(v)
    mask = _varlen_mask(
        cu_seqlens_q, cu_seqlens_k, q_thd.shape[0], k_thd.shape[0],
        causal=causal, device=q_thd.device,
    )
    out = _sdpa(
        q_thd.transpose(0, 1).unsqueeze(0),
        k_thd.transpose(0, 1).unsqueeze(0),
        v_thd.transpose(0, 1).unsqueeze(0),
        causal=False,
        dropout_p=dropout_p,
        scale=scale,
        attn_mask=mask,
    )
    return _from_thd(out.squeeze(0).transpose(0, 1), q)


def _flash_call(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool,
    dropout_p: float,
    scale: float | None,
    window_size: tuple[int, int],
    deterministic: bool,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    max_seqlen_q: int | None,
    max_seqlen_k: int | None,
) -> torch.Tensor:
    ops = legacy_ops()
    if cu_seqlens_q is not None:
        if ops.flash_attn_varlen_func is None:
            raise RuntimeError("the legacy package has no flash_attn_varlen_func")
        q_thd, k_thd, v_thd = _to_thd(q), _to_thd(k), _to_thd(v)
        out = ops.flash_attn_varlen_func(
            q_thd, k_thd, v_thd,
            cu_seqlens_q.to(device=q.device, dtype=torch.int32),
            (
                cu_seqlens_k if cu_seqlens_k is not None else cu_seqlens_q
            ).to(device=q.device, dtype=torch.int32),
            max_seqlen_q or q_thd.shape[0],
            max_seqlen_k or k_thd.shape[0],
            dropout_p=dropout_p,
            softmax_scale=scale,
            causal=causal,
            window_size=window_size,
            deterministic=deterministic,
        )
        return _from_thd(out, q)
    if ops.flash_attn_func is None:
        raise RuntimeError("the legacy package has no flash_attn_func")
    out = ops.flash_attn_func(
        _to_bthd(q), _to_bthd(k), _to_bthd(v),
        dropout_p=dropout_p,
        softmax_scale=scale,
        causal=causal,
        window_size=window_size,
        deterministic=deterministic,
    )
    return _to_bhtd(out)


def attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = True,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    implementation: str | None = "sdpa",
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    window_size: tuple[int, int] = (-1, -1),
    deterministic: bool = False,
) -> torch.Tensor:
    """Run attention in the layout the model uses: ``(B, H, T, D)``.

    For a packed batch pass ``cu_seqlens_q`` / ``cu_seqlens_k`` and a
    batch of one.  The return layout matches *q*.
    """
    resolved = resolve_implementation(implementation)
    if resolved == "fused":
        from hypernix.runtime.fused_attention import fused_attention

        return fused_attention(
            q, k, v,
            causal=causal,
            scale=softmax_scale,
            implementation="auto",
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
        )
    if resolved == "flash_attn_legacy":
        try:
            return _flash_call(
                q, k, v, causal=causal, dropout_p=dropout_p, scale=softmax_scale,
                window_size=window_size, deterministic=deterministic,
                cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k,
            )
        except Exception as exc:  # noqa: BLE001 - a kernel failure must not kill the run
            _warn_once(
                f"flash-runtime-{type(exc).__name__}",
                f"flash_attn_legacy raised ({exc!r}); falling back to PyTorch SDPA "
                "for the rest of this process.",
            )
            # Remember the decision so later calls do not retry the broken kernel.
            global _PROBE
            _PROBE = (None, f"disabled after runtime failure: {exc!r}")
    if cu_seqlens_q is not None:
        return _sdpa_varlen(
            q, k, v, cu_seqlens_q,
            cu_seqlens_k if cu_seqlens_k is not None else cu_seqlens_q,
            causal=causal, dropout_p=dropout_p, scale=softmax_scale,
        )
    return _sdpa(
        q, k, v, causal=causal, dropout_p=dropout_p, scale=softmax_scale,
    )


def set_attn_implementation(
    model: Any, implementation: str, *, strict: bool = False
) -> str:
    """Point *model* at *implementation*, returning the resolved name.

    Native HyperNix blocks carry an ``attn_implementation`` attribute and
    are updated directly.  Hugging Face models keep their own
    ``_attn_implementation``; a legacy name is recorded separately so the
    hybrid adapter can use it without handing Transformers a value its
    dispatcher does not know.
    """
    resolved = resolve_implementation(implementation, strict=strict)
    config = getattr(model, "config", None)
    if config is not None:
        try:
            setattr(config, "attn_implementation", resolved)
        except Exception:  # noqa: BLE001 - frozen configs exist
            pass
        if resolved == "flash_attn_legacy":
            try:
                setattr(config, "_hypernix_attn_implementation", resolved)
            except Exception:  # noqa: BLE001
                pass
    for module in getattr(model, "modules", lambda: ())():
        if hasattr(module, "attn_implementation"):
            module.attn_implementation = resolved
    return resolved
