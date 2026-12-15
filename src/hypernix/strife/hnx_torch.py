"""strife.hnx_torch — the HyperNix models Strife runs through PyTorch.

``hnx0xv3`` (V3), ``hnx0xv3-2`` (V3-2), ``hnx0xv3-3`` (V3-3) and
``hnx0xv4-1`` (V4.1 and V4.1-MoE) mix Tidepool attention, Keel memory slots,
looped blocks and (V3-3, V4.1) the TurboQuant KV cache. Rather than a second
numpy copy of all that, Strife rebuilds the model from the config the GGUF
carries (``hypernix.brewer.config``), loads the file's tensors into it, and
decodes through the model's own cache: one forward pass per prompt, then one
per token, the same arithmetic ``hnx brew`` uses.

V3 and V3-2 run through V3-3's cache with ``kv_bits`` 0, which is exact (the
cached decode matches a full pass). V3-3 and V4.1 keep the quantized cache
their config asks for. PyTorch must be installed; ``hnx0xv4`` (V4) keeps the
numpy path.

A sequence's state is the model's cache. It cannot be cut back token by
token, so (like Strife's recurrent layers) it is snapshotted after each
prompt and a rewind goes to the nearest snapshot at or before the position.
"""
from __future__ import annotations

import copy
import json
from typing import Any

import numpy as np

from .errors import StrifeError

__all__ = ["TORCH_ARCHS", "TorchModel", "TorchState", "load_torch_model"]

TORCH_ARCHS = ("hnx0xv3", "hnx0xv3-2", "hnx0xv3-3", "hnx0xv4-1")

#: Snapshots kept per sequence (each is a copy of the whole cache).
_MAX_CHECKPOINTS = 2


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise StrifeError("strife.runtime.needs_torch",
                          "this HyperNix model runs through PyTorch, which is not installed",
                          remedy="pip install torch") from exc
    return torch


def config_of(metadata: dict[str, Any]) -> dict[str, Any]:
    raw = metadata.get("hypernix.brewer.config")
    if not isinstance(raw, str):
        raise StrifeError("strife.model.no_config",
                          "the GGUF has no hypernix.brewer.config, which this architecture needs",
                          remedy="Export it again with a current hnx brew export --format gguf.")
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise StrifeError("strife.model.no_config", f"hypernix.brewer.config is not JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise StrifeError("strife.model.no_config", "hypernix.brewer.config is not a JSON object")
    return data


class _V3Plain:
    """Plain V3 (no loops) decoding a block at a time through V3-3's caches."""

    def __init__(self, model: Any) -> None:
        from ..models.hnx0xv3_3 import CompactTidepool

        self.model = model
        cfg = model.cfg
        cfg.kv_recent = 0                       # what CompactTidepool reads; no quantizer, so unused
        for block in model.blocks:
            block.tidepool.__class__ = CompactTidepool
            block.tidepool.fake_quant = False
            block.tidepool._quantizers = (None, None)

    def new_cache(self) -> Any:
        return {"seen": 0, "layers": {}}

    def __call__(self, ids: Any, cache: dict[str, Any]) -> Any:
        from ..models.hnx0xv3_3 import KeelCache, TidepoolCache, _block_step, _LayerCache

        torch = _torch()
        m = self.model
        start, T = cache["seen"], ids.shape[1]
        positions = torch.arange(start, start + T)
        x = m.embed(ids)
        for i, block in enumerate(m.blocks):
            lc = cache["layers"].setdefault(i, _LayerCache(TidepoolCache(None, None), KeelCache()))
            x = _block_step(block, x, positions, lc)
        cache["seen"] = start + T
        return m.lm_head(m.norm_out(x))


class TorchModel:
    """A HyperNix model in PyTorch, with :class:`~hypernix.strife.model.Transformer`'s interface."""

    def __init__(self, weights: Any, report: Any = None) -> None:
        from .archs import build_plan
        from .inspect import shapes_of

        torch = _torch()
        torch.manual_seed(0)                    # the weights are overwritten; this keeps start-up repeatable
        self.w = weights
        md = weights.gguf.metadata
        self.plan = build_plan(md, shapes_of(weights.gguf))
        arch = self.plan.arch
        data = config_of(md)
        self.arch = arch
        if arch == "hnx0xv4-1":
            from ..models.hnx0xv4_1 import HyperNix0xV41Config, HyperNix0xV41Model
            from ..models.hnx0xv4_1_gguf import torch_key

            cfg = HyperNix0xV41Config.from_dict(data)
            model = HyperNix0xV41Model(cfg)
            if int(md.get("hnx0xv4-1.format") or 1) >= 2:
                # The llama.cpp-shaped layout (hnx0xv4_1_gguf, format 2):
                # stacked and transformed tensors, read back to PyTorch keys.
                from ..models.hnx0xv4_1_gguf import torch_arrays

                shapes = {k: tuple(v.shape) for k, v in model.state_dict().items() if v.is_floating_point()}
                arrays = torch_arrays(self._read, shapes, cfg)
                names = {}
            else:
                arrays = None
                names = {torch_key(t.name): t.name for t in weights.gguf.tensors}
        else:
            from ..models.hnx0xv3_gguf import tensor_names

            if arch == "hnx0xv3":
                from ..models.hnx0xv3 import HyperNix0xV3Config, HyperNix0xV3Model

                cfg = HyperNix0xV3Config.from_dict(data)
                model = HyperNix0xV3Model(cfg)
            else:
                from ..models.hnx0xv3_3 import HyperNix0xV33Config, HyperNix0xV33Model

                data = {**data, "arch": "hypernix0x-v3-3"}
                if arch == "hnx0xv3-2":
                    data["kv_bits"] = 0             # V3-2 has no quantized cache: decode exactly
                cfg = HyperNix0xV33Config.from_dict(data)
                model = HyperNix0xV33Model(cfg)
            present = {t.name for t in weights.gguf.tensors}
            names = {k: v for k, v in tensor_names(cfg).items() if v in present}
        self.cfg = cfg
        if arch != "hnx0xv4-1":
            arrays = None
        self._load(model, names, json.loads(str(md.get("hypernix.brewer.buffers") or "{}")), arrays)
        model.eval()
        self.model = model
        self._run = _V3Plain(model) if arch == "hnx0xv3" else None

    def _read(self, tname: str) -> np.ndarray:
        """A GGUF tensor's values, flat, as float32."""
        try:
            t = self.w.tensor(tname)
        except Exception as exc:  # noqa: BLE001 - said as a missing tensor
            raise StrifeError("strife.model.missing_tensor", f"the GGUF has no tensor {tname!r}") from exc
        rows, cols = self.w.shape2d(t)
        return np.asarray(self.w._decode(self.w.raw(t), t.ggml_type, rows * cols), dtype=np.float32)

    def _load(self, model: Any, names: dict[str, str], buffers: dict[str, list[int]],
              arrays: dict[str, Any] | None = None) -> None:
        torch = _torch()
        own = model.state_dict()
        loaded: set[str] = set()
        with torch.no_grad():
            for key, array in (arrays or {}).items():
                if key in own:
                    own[key].copy_(torch.from_numpy(np.ascontiguousarray(array)).reshape(own[key].shape)
                                   .to(own[key].dtype))
                    loaded.add(key)
            for key, tname in names.items():
                if key not in own:
                    continue
                t = self.w.tensor(tname)
                rows, cols = self.w.shape2d(t)
                array = np.asarray(self.w._decode(self.w.raw(t), t.ggml_type, rows * cols), dtype=np.float32)
                target = own[key]
                if array.size != target.numel():
                    raise StrifeError("strife.model.bad_shape",
                                      f"tensor {tname!r} has {array.size} values; {key} needs {target.numel()}")
                target.copy_(torch.from_numpy(array.copy()).reshape(target.shape).to(target.dtype))
                loaded.add(key)
            for key, values in buffers.items():
                if key in own:
                    own[key].copy_(torch.tensor(values, dtype=own[key].dtype).reshape(own[key].shape))
                    loaded.add(key)
        if getattr(model.cfg, "tie_embeddings", False) and hasattr(model, "tie_weights"):
            model.tie_weights()
            loaded.add("lm_head.weight")
        missing = [k for k in own if k not in loaded and own[k].is_floating_point()]
        if missing:
            raise StrifeError("strife.model.missing_tensor",
                              f"the GGUF has no tensor for {', '.join(missing[:4])}"
                              + (f" (and {len(missing) - 4} more)" if len(missing) > 4 else ""),
                              details={"missing": missing})

    # -- the Transformer interface -------------------------------------------

    @property
    def hp(self) -> Any:
        return self.plan

    def new_state(self, n_ctx: int) -> TorchState:
        return TorchState(self, n_ctx)

    def fresh_cache(self) -> Any:
        return self._run.new_cache() if self._run is not None else self.model.new_cache()

    def forward(self, tokens: list[int], cache: TorchState, *, all_logits: bool = False,
                cancelled: Any = None) -> np.ndarray:
        torch = _torch()
        T, start = len(tokens), cache.n
        if T == 0:
            raise StrifeError("strife.runtime.empty", "nothing to run")
        if start + T > cache.n_ctx:
            raise StrifeError("strife.runtime.context_full",
                              f"{start + T} tokens do not fit a context of {cache.n_ctx}",
                              remedy="Raise --ctx, or start a new session.",
                              details={"needed": start + T, "n_ctx": cache.n_ctx})
        ids = np.asarray(tokens, dtype=np.int64)
        if ids.min() < 0 or ids.max() >= self.plan.n_vocab:
            raise StrifeError("strife.runtime.bad_token", "a token id is outside the vocabulary")
        if cancelled is not None and cancelled():
            raise StrifeError("strife.runtime.cancelled", "cancelled")
        x = torch.from_numpy(ids)[None, :]
        with torch.no_grad():
            if self._run is not None:
                logits = self._run(x, cache.cache)
            else:
                logits = self.model(x, cache=cache.cache)
        cache.tokens.extend(int(t) for t in tokens)
        out = logits[0].float().numpy()
        return out if all_logits else out[-1]


class TorchState:
    """One sequence: the model's cache, the tokens it has read, and snapshots."""

    def __init__(self, model: TorchModel, n_ctx: int) -> None:
        if n_ctx <= 0:
            raise StrifeError("strife.config.bad_context", "the context must be at least 1 token")
        self.model = model
        self.plan = model.plan
        self.n_ctx = n_ctx
        self.tokens: list[int] = []
        self.cache = model.fresh_cache()
        self._checkpoints: dict[int, Any] = {}

    @property
    def n(self) -> int:
        return len(self.tokens)

    @property
    def recurrent(self) -> bool:
        return True

    @property
    def nbytes(self) -> int:
        def size(c: Any) -> int:
            if hasattr(c, "nbytes") and callable(c.nbytes):
                return int(c.nbytes())
            if isinstance(c, dict):
                return sum(lc.tide.nbytes() + lc.keel.nbytes() for lc in c.get("layers", {}).values())
            return 0
        return size(self.cache) + sum(size(c) for c in self._checkpoints.values())

    def checkpoint(self) -> None:
        self._checkpoints[self.n] = copy.deepcopy(self.cache)
        while len(self._checkpoints) > _MAX_CHECKPOINTS:
            del self._checkpoints[min(self._checkpoints)]

    def rewind(self, n: int, *, force: bool = False) -> int:
        n = max(0, min(n, self.n))
        if n == self.n and not force:
            return n
        usable = [p for p in self._checkpoints if p <= n]
        if not usable:
            self.cache = self.model.fresh_cache()
            self.tokens.clear()
            self._checkpoints.clear()
            return 0
        at = max(usable)
        self.cache = copy.deepcopy(self._checkpoints[at])
        del self.tokens[at:]
        for p in [p for p in self._checkpoints if p > at]:
            del self._checkpoints[p]
        return at

    def truncate(self, n: int) -> None:
        wanted = min(n, self.n)
        if self.rewind(n) != wanted:
            raise StrifeError("strife.runtime.no_rewind",
                              f"this model's state cannot go back to position {n}")


def load_torch_model(weights: Any, report: Any = None) -> TorchModel:
    return TorchModel(weights, report)
