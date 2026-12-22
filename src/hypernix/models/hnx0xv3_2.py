"""hypernix.models.hnx0xv3_2 — HyperNix0xV3-2 (0.73.1; stable since 0.73.3.dev4).

V3's layers (Tidepool attention, Keel state, SwiGLU or MoE; see
:mod:`hypernix.models.hnx0xv3`) arranged differently, with three additions.
``hnx brew new --preset small --arch v3-2`` builds one.

Looped blocks
-------------
::

    tokens → embed → prelude (P blocks) ──e──┐
                                             ▼
                 ┌─→ h ← h + α ⊙ RMSNorm(e) + loop_embed[i]
                 │   core (K blocks, the same weights every time round)
                 └── i < loops?
                                             ▼
                   coda (Q blocks) → tool layer → RMSNorm → LM head

The core's ``K`` blocks are run ``loops`` times with **shared weights**, so a
model has ``P + K·loops + Q`` layers of depth for the parameters of
``P + K + Q``. Each pass re-injects the prelude's output ``e`` (scaled by a
learned per-channel ``α``, starting small), so later passes cannot drift away
from the input, and adds a learned embedding for the pass number, so a shared
block can still tell the first pass from the third. ``loops`` is a training
choice and an inference dial: ``forward(..., loops=n)`` runs more passes for a
harder input or fewer for speed, without changing a weight.

Layer skipping
--------------
Three ways to spend less than the full depth, learned in training and used at
inference:

* **Depth dropout** (training): each core and coda block's update is dropped
  for a whole sequence with probability rising linearly with depth to
  ``layer_drop``, so the layers after it learn to work without it, which is
  what makes skipping it later cheap in quality (LayerSkip's recipe).
* **Early exit between passes**: every pass but the last is also trained to
  predict the next token through the shared head (weight
  ``early_exit_weight``), so the hidden state after any pass is already a
  usable answer; at inference, with ``loop_exit_threshold`` set, a token
  stops looping once a pass changes its hidden state by less than that
  fraction (per token, so no answer depends on later tokens), and the loop
  ends when every token has stopped.
* **Skip gates**: every block has a learned gate per token,
  ``g_t = σ(w · mean_{s≤t}(x_s) + b)`` (a running mean, so causal), that
  scales its update (``x ← x + g·(block(x) − x)``), started at ``b = 3``
  (on). A small ``skip_cost`` on ``g`` makes the model pay for depth it does
  not need; at inference a gate below ``skip_threshold`` is 0, and a block
  whose gates are all 0 is not run.

The tool layer
--------------
One extra block, after the coda, for tool calling only. A per-token gate
``t = σ(w_t · h_t)`` decides how much of it each token uses
(``h ← h + t·(block(h) − h)``). With ``tool_token_ids = (start, end)`` (the
ids of e.g. ``<tool_call>`` and ``</tool_call>``) the gate is taught where
tool calls are: 1 from a start token up to and including its end token, 0
elsewhere. Without them it is left to learn, with a small cost on its mean.
At inference a gate below ``tool_threshold`` is 0, and the layer is skipped
when every gate is, so ordinary text does not pay for it; and because it is
one layer, it can be tuned on tool-call data alone
(:meth:`HyperNix0xV32Model.freeze_all_but_tool_layer`).

Nothing here claims V3-2 beats V3 or V2: it is an architecture to train and
measure. The ``gtx1080`` preset is sized for an 8 GB Pascal card in fp32
(Pascal's fp16 is 1/64 rate and it has no bf16).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hnx0xv3 import PRESETS as V3_PRESETS
from .hnx0xv3 import HyperNix0xV3Block, HyperNix0xV3Config, RMSNorm, _MoE

__all__ = ["ARCH", "ARCH_V33", "HyperNix0xV32Config", "HyperNix0xV32Model", "PRESETS",
           "preset", "is_v32_config", "is_v33_config", "is_v3_family", "config_from_dict", "model_for",
           "tool_mask", "V3_FAMILY", "NATIVE_FAMILY", "is_native_family"]

ARCH = "hypernix0x-v3-2"
ARCH_V33 = "hypernix0x-v3-3"


@dataclass
class HyperNix0xV32Config(HyperNix0xV3Config):
    # Looped blocks
    n_prelude: int = 2
    n_core: int = 2
    n_loops: int = 3
    n_coda: int = 2
    max_loops: int = 0               # 0: 2 · n_loops (loop embeddings kept)
    loop_exit_threshold: float = 0.0  # 0: always run every pass
    # Layer skipping
    layer_drop: float = 0.1
    early_exit_weight: float = 0.1
    skip_cost: float = 1e-3
    skip_threshold: float = 0.0       # 0: never skip a block at inference
    # The tool layer
    tool_layer: bool = True
    tool_token_ids: list[int] | None = None   # [start, end]
    tool_threshold: float = 0.5
    tool_gate_weight: float = 0.1
    name: str = "hypernix0x-v3-2-custom"
    arch: str = field(default=ARCH)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.arch = ARCH
        if min(self.n_prelude, self.n_coda) < 0 or self.n_core < 1 or self.n_loops < 1:
            raise ValueError("n_core and n_loops must be at least 1; n_prelude and n_coda at least 0")
        if self.max_loops == 0:
            self.max_loops = 2 * self.n_loops
        if self.max_loops < self.n_loops:
            raise ValueError("max_loops must be at least n_loops")
        if not 0 <= self.layer_drop < 1:
            raise ValueError("layer_drop is a probability below 1")
        if self.tool_token_ids is not None:
            ids = list(self.tool_token_ids)
            if len(ids) != 2:
                raise ValueError("tool_token_ids is [start, end]")
            self.tool_token_ids = [int(i) for i in ids]
        # V3's sizing reads n_layers as depth: the depth actually computed.
        self.n_layers = self.effective_depth()

    @property
    def unique_blocks(self) -> int:
        return self.n_prelude + self.n_core + self.n_coda + (1 if self.tool_layer else 0)

    def effective_depth(self, loops: int | None = None) -> int:
        return (self.n_prelude + self.n_core * (loops or self.n_loops) + self.n_coda
                + (1 if self.tool_layer else 0))

    def approx_params(self) -> int:
        with torch.device("meta"):
            model = HyperNix0xV32Model(self)
        return model.num_params()

    def active_params(self) -> int:
        if not self.n_experts:
            return self.approx_params()
        per_expert = 3 * self.d_model * self.d_ff
        return self.approx_params() - (self.n_experts - self.experts_active) * per_expert * self.unique_blocks

    def estimates(self) -> dict[str, Any]:
        out = super().estimates()
        out["unique_blocks"] = self.unique_blocks
        out["effective_depth"] = self.effective_depth()
        return out

def is_v32_config(data: dict[str, Any]) -> bool:
    return str(data.get("arch") or "").lower() == ARCH


#: Every ``arch`` tag of the V3 family (V3-3 is V3-2's weights with a compact cache).
V3_FAMILY = ("hypernix0x-v3", ARCH, "hypernix0x-v3-3")


#: Every architecture built from config.json + model.safetensors (``hnx brew new --arch`` / ``-E``):
#: the V3 family, V4 / V4-MoE (hypernix.models.hnx0xv4) and V4.1 / V4.1-MoE
#: (hypernix.models.hnx0xv4_1).
V4_FAMILY = ("hypernix0x-v4", "hypernix0x-v4-moe")
V41_FAMILY = ("hypernix0x-v4.1", "hypernix0x-v4.1-moe")
#: V4.2 / V4.2-MoE (hypernix.models.hnx0xv4_2), new in 0.73.4.dev1.
V42_FAMILY = ("hypernix0x-v4.2", "hypernix0x-v4.2-moe")
#: V4.2.5 / V4.2.5-MoE (hypernix.models.hnx0xv4_2_5), new in 0.73.4.dev1.
V425_FAMILY = ("hypernix0x-v4.2.5", "hypernix0x-v4.2.5-moe")
#: V5 (hypernix.models.hnx0xv5): V4.2.5 with Retcon layers, new in 0.73.4.dev1.
V5_FAMILY = ("hypernix0x-v5",)
NATIVE_FAMILY = (*V3_FAMILY, *V4_FAMILY, *V41_FAMILY, *V42_FAMILY, *V425_FAMILY, *V5_FAMILY)


def is_native_family(data_or_config: Any) -> bool:
    """V3, V3-2, V3-3, V4, V4-MoE, V4.1, V4.1-MoE, V4.2 or V4.2-MoE: a config object or a ``config.json`` dict."""
    arch = data_or_config.get("arch") if isinstance(data_or_config, dict) else getattr(
        data_or_config, "arch", "")
    return str(arch or "").lower() in NATIVE_FAMILY


def is_v33_config(data: dict[str, Any]) -> bool:
    return str(data.get("arch") or "").lower() == ARCH_V33


def is_v3_family(data_or_config: Any) -> bool:
    """V3, V3-2 or V3-3: a config object or a ``config.json`` dict."""
    arch = data_or_config.get("arch") if isinstance(data_or_config, dict) else getattr(
        data_or_config, "arch", "")
    return str(arch or "").lower() in V3_FAMILY


def config_from_dict(data: dict[str, Any]) -> HyperNix0xV3Config:
    """The V3, V3-2, V3-3 (or V4 / V4.1 / V4.2 / V4.2.5, and their MoE) config a ``config.json`` describes."""
    if str(data.get("arch") or "").lower() in V5_FAMILY:
        from .hnx0xv5 import config_from_dict as v5_config

        return v5_config(data)  # type: ignore[return-value]
    if str(data.get("arch") or "").lower() in V425_FAMILY:
        from .hnx0xv4_2_5 import config_from_dict as v425_config

        return v425_config(data)  # type: ignore[return-value]
    if str(data.get("arch") or "").lower() in V42_FAMILY:
        from .hnx0xv4_2 import config_from_dict as v42_config

        return v42_config(data)  # type: ignore[return-value]
    if str(data.get("arch") or "").lower() in V41_FAMILY:
        from .hnx0xv4_1 import config_from_dict as v41_config

        return v41_config(data)  # type: ignore[return-value]
    if str(data.get("arch") or "").lower() in V4_FAMILY:
        from .hnx0xv4 import config_from_dict as v4_config

        return v4_config(data)  # type: ignore[return-value]
    if is_v33_config(data):
        from .hnx0xv3_3 import HyperNix0xV33Config

        return HyperNix0xV33Config.from_dict(data)
    return HyperNix0xV32Config.from_dict(data) if is_v32_config(data) else HyperNix0xV3Config.from_dict(data)


def model_for(config: HyperNix0xV3Config) -> nn.Module:
    if str(getattr(config, "arch", "")) in V5_FAMILY:
        from .hnx0xv5 import HyperNix0xV5Model

        return HyperNix0xV5Model(config)  # type: ignore[arg-type]
    if str(getattr(config, "arch", "")) in V425_FAMILY:
        from .hnx0xv4_2_5 import HyperNix0xV425Model

        return HyperNix0xV425Model(config)  # type: ignore[arg-type]
    if str(getattr(config, "arch", "")) in V42_FAMILY:
        from .hnx0xv4_2 import HyperNix0xV42Model

        return HyperNix0xV42Model(config)  # type: ignore[arg-type]
    if str(getattr(config, "arch", "")) in V41_FAMILY:
        from .hnx0xv4_1 import HyperNix0xV41Model

        return HyperNix0xV41Model(config)  # type: ignore[arg-type]
    if str(getattr(config, "arch", "")) in V4_FAMILY:
        from .hnx0xv4 import HyperNix0xV4Model

        return HyperNix0xV4Model(config)  # type: ignore[arg-type]
    if getattr(config, "arch", "") == ARCH_V33:
        from .hnx0xv3_3 import HyperNix0xV33Model

        return HyperNix0xV33Model(config)  # type: ignore[arg-type]
    if isinstance(config, HyperNix0xV32Config) or getattr(config, "arch", "") == ARCH:
        return HyperNix0xV32Model(config)  # type: ignore[arg-type]
    from .hnx0xv3 import HyperNix0xV3Model

    return HyperNix0xV3Model(config)


def tool_mask(input_ids: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """1.0 from each *start* token through its *end* token, 0.0 elsewhere."""
    is_start = (input_ids == start).long()
    is_end = (input_ids == end).long()
    # Depth after this token: starts so far minus ends before this token.
    opened = is_start.cumsum(-1) - (is_end.cumsum(-1) - is_end)
    return (opened > 0).float()


class _Gated(nn.Module):
    """A V3 block whose update a learned, per-sequence gate scales."""

    def __init__(self, cfg: HyperNix0xV3Config) -> None:
        super().__init__()
        self.block = HyperNix0xV3Block(cfg)
        self.skip = nn.Linear(cfg.d_model, 1)

    def gate(self, x: torch.Tensor) -> torch.Tensor:
        """Per token, from the running mean of the tokens so far: causal."""
        count = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype)[None, :, None]
        return torch.sigmoid(self.skip(x.cumsum(1) / count))                # (B, T, 1)


class HyperNix0xV32Model(nn.Module):
    """``forward(input_ids)`` returns logits ``(B, T, V)``, like V3 and V2."""

    def __init__(self, cfg: HyperNix0xV32Config) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.embed = nn.Embedding(cfg.vocab_size, d)
        self.prelude = nn.ModuleList(_Gated(cfg) for _ in range(cfg.n_prelude))
        self.core = nn.ModuleList(_Gated(cfg) for _ in range(cfg.n_core))
        self.coda = nn.ModuleList(_Gated(cfg) for _ in range(cfg.n_coda))
        self.inject_norm = RMSNorm(d, cfg.norm_eps)
        self.inject_scale = nn.Parameter(torch.full((d,), 0.1))
        self.loop_embed = nn.Embedding(cfg.max_loops, d)
        self.tool: HyperNix0xV3Block | None = HyperNix0xV3Block(cfg) if cfg.tool_layer else None
        self.tool_gate = nn.Linear(d, 1) if cfg.tool_layer else None
        self.norm_out = RMSNorm(d, cfg.norm_eps)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        self._trace: dict[str, Any] = {}
        self.last_run: dict[str, Any] = {}
        self._init_weights()

    # -- initialisation ------------------------------------------------------------------

    def _blocks(self) -> list[HyperNix0xV3Block]:
        out: list[Any] = [g.block for g in (*self.prelude, *self.core, *self.coda)]
        if self.tool is not None:
            out.append(self.tool)
        return out

    def _init_weights(self) -> None:
        std = 0.02
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0.0, std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, 0.0, std)
        nn.init.zeros_(self.loop_embed.weight)
        scale = (2 * self.cfg.effective_depth()) ** -0.5
        for block in self._blocks():
            b: Any = block
            nn.init.normal_(b.tidepool.o_proj.weight, 0.0, std * scale)
            nn.init.normal_(b.keel.read_o.weight, 0.0, std * scale)
            nn.init.constant_(b.keel.gate.bias, 2.0)
            ffns: list[Any] = list(b.ffn.experts) if isinstance(b.ffn, _MoE) else [b.ffn]
            for ffn in ffns:
                nn.init.normal_(ffn.down_proj.weight, 0.0, std * scale)
        for gated in (*self.prelude, *self.core, *self.coda):
            g: Any = gated
            nn.init.zeros_(g.skip.weight)
            nn.init.constant_(g.skip.bias, 3.0)
        if self.tool_gate is not None:
            nn.init.zeros_(self.tool_gate.weight)
            nn.init.constant_(self.tool_gate.bias, -2.0)       # off until taught

    def tie_weights(self) -> None:
        if self.cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight

    # -- forward -------------------------------------------------------------------------

    def _run_block(self, gated: Any, x: torch.Tensor, positions: torch.Tensor,
               drop_p: float) -> torch.Tensor:
        g = gated.gate(x)
        if self.training:
            self._trace["gates"].append(g)
            if drop_p > 0:
                keep = (torch.rand(x.shape[0], 1, 1, device=x.device) >= drop_p).to(x.dtype)
                g = g * keep / (1 - drop_p)
        elif self.cfg.skip_threshold > 0:
            g = g * (g >= self.cfg.skip_threshold).to(g.dtype)
            if not bool(g.any()):
                self.last_run["skipped_blocks"] += 1
                return x
        y, _ = gated.block(x, positions)
        return x + g * (y - x)

    def forward(self, input_ids: torch.Tensor, attn_mask: torch.Tensor | None = None,
                loops: int | None = None) -> torch.Tensor:
        cfg = self.cfg
        if input_ids.shape[1] > cfg.max_seq_len:
            input_ids = input_ids[:, -cfg.max_seq_len:]
        loops = loops or cfg.n_loops
        if not 1 <= loops <= cfg.max_loops:
            raise ValueError(f"loops must be between 1 and {cfg.max_loops}")
        self._trace = {"gates": [], "exits": [], "input_ids": input_ids}
        self.last_run = {"loops": 0, "skipped_blocks": 0, "tool_layer": False}
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        depth = cfg.effective_depth(loops)
        layer = 0

        def drop_for(i: int) -> float:
            return cfg.layer_drop * i / max(1, depth - 1) if self.training else 0.0

        x = self.embed(input_ids)
        for gated in self.prelude:
            x = self._run_block(gated, x, positions, 0.0)     # the prelude is never dropped
            layer += 1
        e = self.inject_norm(x) * self.inject_scale
        h = x
        exiting = not self.training and cfg.loop_exit_threshold > 0
        running: torch.Tensor | None = None          # (B, T, 1): tokens still looping
        for i in range(loops):
            start = h
            hp = h + e + self.loop_embed.weight[i]
            before = hp
            for gated in self.core:
                hp = self._run_block(gated, hp, positions, drop_for(layer))
                layer += 1
            h = hp if running is None else start + running * (hp - start)
            self.last_run["loops"] = i + 1
            if self.training and i < loops - 1 and cfg.early_exit_weight > 0:
                self._trace["exits"].append(h)
            if exiting and i < loops - 1:
                # Per token, so a token's answer never depends on later ones.
                change = (hp - before).norm(dim=-1, keepdim=True) / hp.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                go = (change >= cfg.loop_exit_threshold).to(h.dtype)
                running = go if running is None else running * go
                if not bool(running.any()):
                    break
        for gated in self.coda:
            h = self._run_block(gated, h, positions, drop_for(layer))
            layer += 1
        if self.tool is not None and self.tool_gate is not None:
            t = torch.sigmoid(self.tool_gate(h))                          # (B, T, 1)
            self.last_run["tool_probability"] = float(t[:, -1].max().detach())
            if self.training:
                self._trace["tool_gate"] = t
            else:
                t = t * (t >= cfg.tool_threshold).to(t.dtype)
            if self.training or bool(t.any()):
                y, _ = self.tool(h, positions)
                h = h + t * (y - h)
                self.last_run["tool_layer"] = True
        return self.lm_head(self.norm_out(h))

    # -- training losses -----------------------------------------------------------------

    def auxiliary_loss(self, targets: torch.Tensor) -> torch.Tensor:
        """The losses forward() set up in training: early exits, gates, the tool gate.

        Added to the next-token loss by brewer (and by any loop that looks
        for this method); call it after ``forward`` with the same batch's
        targets ``(B, T)``.
        """
        cfg = self.cfg
        trace = self._trace
        total = self.embed.weight.new_zeros(())
        exits = trace.get("exits") or []
        if exits and cfg.early_exit_weight > 0:
            ce = [F.cross_entropy(self.lm_head(self.norm_out(h)).flatten(0, 1).float(),
                                  targets.reshape(-1)) for h in exits]
            total = total + cfg.early_exit_weight * torch.stack(ce).mean()
        gates = trace.get("gates") or []
        if gates and cfg.skip_cost > 0:
            total = total + cfg.skip_cost * torch.cat([g.flatten() for g in gates]).mean()
        t = trace.get("tool_gate")
        if t is not None and cfg.tool_gate_weight > 0:
            if cfg.tool_token_ids:
                mask = tool_mask(trace["input_ids"], *cfg.tool_token_ids)
                total = total + cfg.tool_gate_weight * F.binary_cross_entropy(
                    t.squeeze(-1).float().clamp(1e-6, 1 - 1e-6), mask)
            else:
                total = total + cfg.tool_gate_weight * 0.01 * t.mean()
        moe = self.aux_loss
        if moe.requires_grad:
            total = total + 0.01 * moe
        return total

    @property
    def aux_loss(self) -> torch.Tensor:
        losses = [b.ffn.aux_loss for b in self._blocks() if isinstance(b.ffn, _MoE)]
        return torch.stack(losses).mean() if losses else torch.tensor(0.0)

    # -- the tool layer on its own -------------------------------------------------------

    def tool_parameters(self) -> list[nn.Parameter]:
        if self.tool is None or self.tool_gate is None:
            return []
        return [*self.tool.parameters(), *self.tool_gate.parameters()]

    def freeze_all_but_tool_layer(self) -> int:
        """Train only the tool layer and its gate; returns their parameter count."""
        keep = {id(p) for p in self.tool_parameters()}
        if not keep:
            raise ValueError("this model has no tool layer (tool_layer=False)")
        for p in self.parameters():
            p.requires_grad_(id(p) in keep)
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # -- the rest, as V3 -----------------------------------------------------------------

    def num_params(self, trainable_only: bool = False) -> int:
        params = (p for p in self.parameters() if p.requires_grad) if trainable_only else self.parameters()
        seen, total = set(), 0
        for p in params:
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        return total

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 64,
                 temperature: float = 0.0, loops: int | None = None) -> torch.Tensor:
        ids = input_ids
        for _ in range(max_new_tokens):
            logits = self(ids[:, -self.cfg.max_seq_len:], loops=loops)[:, -1]
            if temperature <= 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                nxt = torch.multinomial(torch.softmax(logits / temperature, -1), 1)
            ids = torch.cat([ids, nxt], dim=1)
        return ids


def _from_v3(name: str, loops: int = 2) -> dict[str, Any]:
    """V3's preset of the same name, its blocks split into prelude, core and coda."""
    base = dict(V3_PRESETS[name])
    blocks = int(base.pop("n_layers"))
    prelude = max(1, blocks // 4)
    coda = max(1, blocks // 4)
    core = max(1, blocks - prelude - coda)
    return dict(base, n_prelude=prelude, n_core=core, n_coda=coda, n_loops=loops)


PRESETS: dict[str, dict[str, Any]] = {name: _from_v3(name) for name in V3_PRESETS if name != "micro"}
PRESETS["micro"] = PRESETS["33m"]
#: For an 8 GB GTX 1080 (Pascal): fp32, a 4k context, 8 unique blocks at
#: depth 16. Train with --vram-limit / --gpu-use (hypernix.training.simmer)
#: to share the card.
PRESETS["gtx1080"] = dict(vocab_size=32_000, d_model=768, n_heads=12, n_kv_heads=4,
                          max_seq_len=4096, window=256, chunk=64, n_slots=16, slot_dim=256,
                          rope_theta=100_000.0, n_prelude=1, n_core=4, n_loops=3, n_coda=2,
                          precision="fp32")


def preset(name: str) -> HyperNix0xV32Config:
    key = name.lower().removeprefix("hypernix0x-v3-2-")
    if key not in PRESETS:
        raise ValueError(f"Unknown V3-2 preset {name!r}. Choose: {', '.join(PRESETS)}")
    return HyperNix0xV32Config(name=f"hypernix0x-v3-2-{key}", **PRESETS[key])


def __getattr__(name: str) -> Any:
    # V3-3's config lives with its model (it builds the cache quantizers);
    # it is importable from here too, without an import cycle.
    if name == "HyperNix0xV33Config":
        from .hnx0xv3_3 import HyperNix0xV33Config

        return HyperNix0xV33Config
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
