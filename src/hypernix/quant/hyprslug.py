"""hypernix.quant.hyprslug — quantise a GGUF without llama.cpp.

Also answers to **doomslug**, **doomslugthedestroyer** and **dstd**.

Everything that quantised in this package used to shell out to
``llama-quantize``. That has two problems. The small one is that a
machine which has not built llama.cpp cannot quantise at all. The large
one is that the sub-bit tiers — ``IQ0.9_L``, ``IQ0.75_M``,
``IQ0.5_XXXL`` — are HyperNix types that ``llama-quantize`` has never
heard of, so for those it was never going to be the answer, and what
:mod:`hypernix.quant.steamroller` actually did was copy the staging file
and write a sidecar claiming a tier it had not applied.

hyprslug is the quantiser those tiers needed. It reads a GGUF with
:mod:`hypernix.quant.gguf`, packs each eligible tensor with
:mod:`hypernix.quant.subbit`, and writes a real GGUF whose tensors are
genuinely at the advertised bitrate. No binary, no build, no llama.cpp
on the machine at any point.

What it will and will not touch
-------------------------------
Not every tensor should be crushed. Normalisation weights, biases and
anything one-dimensional are a rounding error of the file size and a
large fraction of the damage, so they are copied at source precision —
the same call every serious quantiser makes, for the same reason.
Token embeddings and the output head are configurable because the right
answer depends on the model: on a small model they dominate the file, on
a large one they do not.

Honesty
-------
A tensor whose element count does not divide into 256 cannot be packed
and is copied instead, and the result says how many were copied. A run
that quietly left half a model at F16 while reporting "IQ0.5" would be
the same failure this module exists to fix.
"""
from __future__ import annotations

import logging
import math
import struct
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import llamaquants
from .gguf import GGMLType, GGUFError, GGUFFile, GGUFTensor, GGUFValueType, GGUFWriter
from .imatrix import expand_for_tensor
from .lowbit import CODECS, LowBitError
from .lowbit import quantize_array as lowbit_quantize
from .subbit import BLOCK_SIZE, PACKINGS, SubBitError, quantize_tensor

logger = logging.getLogger(__name__)

#: ``general.file_type`` and ``general.quantization_version`` are u32 in
#: every file llama.cpp writes. Inferring the type from a small Python
#: int gives i32, which a reader calling ``gguf_get_val_u32`` refuses --
#: so the key would be present, correct, and unreadable.
_UINT32 = (int(GGUFValueType.UINT32), None)

__all__ = [
    "HyprslugError",
    "TIER_TYPES",
    "WIDTHS",
    "RECIPES",
    "Recipe",
    "QuantizeReport",
    "quantize_gguf",
    "resolve_recipe",
    "is_brewer_source",
    "IQ1_XS",
    "resolve_target",
    "resolve_width",
    "all_targets",
    "tier_for_packing",
    "ALIASES",
    "RECIPE_ALIASES",
]

#: The names this tool answers to. doomslug is the original; the longer
#: forms are kept because people type them.
ALIASES = ("hyprslug", "doomslug", "doomslugthedestroyer", "dstd")


class HyprslugError(Exception):
    """Quantisation could not proceed."""


#: Steamroller tier -> (GGML type id, subbit packing name).
TIER_TYPES: dict[str, tuple[int, str]] = {
    # Sign-and-scale, from hypernix.quant.subbit. Ordered widest first.
    "INT1": (int(GGMLType.HNX_INT1), "int1_binary"),
    "IQ0.9_L": (int(GGMLType.HNX_IQ0_9), "sign_scale_l"),
    "IQ0.75_M": (int(GGMLType.HNX_IQ0_75), "pair_code_m"),
    "IQ0.5_XXXL": (int(GGMLType.HNX_IQ0_5), "quad_code_xxxl"),
    "IQ0.25_UXL": (int(GGMLType.HNX_IQ0_25), "quarter_code_uxl"),
    # Every sign kept plus per-sub-block magnitude. The only tier here
    # above INT1, and the only one whose rate buys structure rather than
    # more signs -- there are no more signs to buy once all 256 are
    # stored.
    "HNX_1375BIT": (int(GGMLType.HNX_1375), "hnx_1375bit"),
    # 0.72.8: the same structure with finer magnitudes (1.5 bpw), and
    # IQ1_S's rate with a magnitude per 8 weights (1.5625 bpw).
    "HNX_15125BIT": (int(GGMLType.HNX_15125), "hnx_15125bit"),
    "HNX_IQ1S": (int(GGMLType.HNX_IQ1S), "hnx_iq1s"),
    # Fixed codebook, from hypernix.quant.lowbit. The packing name is the
    # codec name; :func:`_encoder_for` tells the two families apart by
    # looking the name up rather than by parsing it.
    "INT8": (int(GGMLType.HNX_INT8), "INT8"),
    "INT4": (int(GGMLType.HNX_INT4), "INT4"),
    "INT2": (int(GGMLType.HNX_INT2), "INT2"),
    "FP2": (int(GGMLType.HNX_FP2), "FP2"),
    # 0.72.6.post3: the 3-bit integer between INT2 and INT4, and E4M3
    # floats stored as E4M3 bytes. See hypernix.quant.lowbit.
    "INT3": (int(GGMLType.HNX_INT3), "INT3"),
    "FP8": (int(GGMLType.HNX_FP8), "FP8"),
}


#: Element widths, not quantisations: ``name -> (GGML type, bytes each)``.
#:
#: These are the third thing :func:`quantize_gguf` can be asked for, and
#: they are a different kind of thing from the other two. A recipe and a
#: tier both pick a *block* format — a shared scale over 256 weights and a
#: code per weight. FP32, FP16 and BF16 have no block and no scale: every
#: weight keeps its own exponent, and the operation is a width conversion.
#:
#: They belong in the same command anyway, because of what people
#: actually do with them. "Upcast this Q8_0 to F16 so I can quantise it
#: properly" and "downcast this F32 to BF16 before I ship it" are the two
#: most common things anyone does to a GGUF that is not quantising it,
#: and having to reach for a different tool for the step either side of
#: the quantisation is how people end up converting through safetensors
#: and back.
#:
#: BF16 rather than F16 is the default for a downcast for the usual
#: reason: it has F32's exponent range, so a weight that overflows F16
#: (and becomes an inf, and poisons every dot product it touches) merely
#: loses mantissa bits here.
WIDTHS: dict[str, tuple[int, int]] = {
    "FP32": (int(GGMLType.F32), 4),
    "FP16": (int(GGMLType.F16), 2),
    "BF16": (int(GGMLType.BF16), 2),
}


#: Tensors that are *never* packed, whatever the target says, and why.
#:
#: Matched as substrings against the lower-cased tensor name, first match
#: wins; the reason travels into :attr:`QuantizeReport.skipped` so a run
#: can be asked what it left alone.
#:
#: Two different arguments live in this table and it is worth keeping
#: them apart.
#:
#: **Not worth the bits.** Norms and biases are one number per channel.
#: They are a rounding error of the file size and a large fraction of the
#: damage, so every serious quantiser copies them. This was the whole of
#: the list, and it is the smaller half of it.
#:
#: **Not a weight in the sense a quantiser assumes.** The rest of these
#: are small 2-D tensors whose values are not summed over a long
#: reduction, so the averaging that makes a 4-bit dot product survivable
#: never happens. A mixture-of-experts router is the clearest case and
#: the one that sent this list looking: ``ffn_gate_inp`` is
#: ``[n_embd, n_expert]`` -- a few hundred kilobytes in a model of tens
#: of gigabytes -- and its output is an argmax. Quantising it moved the
#: router's logits by a few percent, which is nothing until two experts
#: are within a few percent of each other, and then it is a different
#: expert. The model does not degrade gracefully when that happens; it
#: routes tokens to experts that were never trained for them and the
#: output stops being language. That is what "falling apart" was: not
#: the attention weights, which were fine, but eight numbers per token
#: deciding the wrong thing.
#:
#: The same reasoning covers Mamba's convolution, RWKV's time-mixing
#: constants and the positional and token-type tables: all small, all
#: read directly rather than accumulated, all catastrophic when moved.
#: llama.cpp refuses to quantise exactly these, for exactly this reason,
#: and a quantiser that skipped the list produces files it will load and
#: nobody can use.
_NEVER_QUANTIZE: tuple[tuple[str, str], ...] = (
    # Not worth the bits.
    ("_norm", "a norm: all of the damage, none of the size"),
    ("norm.", "a norm: all of the damage, none of the size"),
    (".bias", "a bias: all of the damage, none of the size"),
    # A routing decision, not a weight.
    ("ffn_gate_inp", "a mixture-of-experts router: its output is an argmax, "
                     "and a quantised argmax picks a different expert"),
    ("ffn_exp_probs_b", "an expert-selection bias: read directly by the router"),
    # Looked up, not accumulated.
    ("position_embd", "a positional embedding table: looked up, never summed"),
    ("pos_embd", "a positional embedding table: looked up, never summed"),
    ("token_types", "a token-type embedding table: looked up, never summed"),
    # Mamba and the short-convolution hybrids: small 2-D state weights.
    ("ssm_conv1d", "a state-space convolution: small, and the state it "
                   "produces is carried across every later token"),
    ("shortconv.conv", "a short convolution: small, and carried forward"),
    # RWKV time-mixing constants. Named one at a time on purpose:
    # `time_mix_key` and `time_mix_value` are full-sized projections and
    # quantise like any other, so a bare `time_mix` prefix would leave
    # most of an RWKV model unquantised and call it a tier.
    ("time_mix_first", "an RWKV time-mixing constant: small and read directly"),
    ("time_mix_w0", "an RWKV time-mixing constant: small and read directly"),
    ("time_mix_w1", "an RWKV time-mixing constant: small and read directly"),
    ("time_mix_w2", "an RWKV time-mixing constant: small and read directly"),
    ("time_mix_a0", "an RWKV time-mixing constant: small and read directly"),
    ("time_mix_a1", "an RWKV time-mixing constant: small and read directly"),
    ("time_mix_a2", "an RWKV time-mixing constant: small and read directly"),
    ("time_mix_v0", "an RWKV time-mixing constant: small and read directly"),
    ("time_mix_v1", "an RWKV time-mixing constant: small and read directly"),
    ("time_mix_v2", "an RWKV time-mixing constant: small and read directly"),
    ("time_mix_g1", "an RWKV time-mixing constant: small and read directly"),
    ("time_mix_g2", "an RWKV time-mixing constant: small and read directly"),
    ("time_mix_decay_w1", "an RWKV decay constant: small and read directly"),
    ("time_mix_decay_w2", "an RWKV decay constant: small and read directly"),
    ("time_mix_lerp", "an RWKV interpolation constant: small and read directly"),
    # HyperNix0xV3 / V3-2 / V3-3 (native/ggml-hnx/arch/hnx0xv3.cpp): the Keel
    # slots are the graph's initial state and are fed to a mul_mat as the
    # activation (src1, which ggml needs to be F32 or the weight's own
    # vec-dot type, so a Q5_0 copy aborts the scheduler); the others are read
    # element-wise. The exporter writes all of them F32.
    ("keel_slots", "a HyperNix0xV3 state: the graph's activation, not a weight"),
    ("tp_salience", "a HyperNix0xV3 salience score: read element-wise"),
    ("keel_persist", "a HyperNix0xV3 gate: read element-wise"),
    ("skip_gate", "a HyperNix0xV3-2 gate: read element-wise"),
    ("tool_gate", "a HyperNix0xV3-2 gate: read element-wise"),
    ("loop_embd", "a HyperNix0xV3-2 loop embedding: added, not multiplied"),
)


def never_quantize_reason(tensor_name: str) -> str:
    """Why *tensor_name* must be copied at source precision, or ``""``.

    Public because the planners in :mod:`hypernix.quant.steamroller` and
    :mod:`hypernix.quant.multiquant` need the same answer, and a second
    copy of this list is a second copy that goes stale.
    """
    lowered = tensor_name.lower()
    for fragment, reason in _NEVER_QUANTIZE:
        if fragment in lowered:
            return reason
    return ""


#: ``general.file_type`` values, as llama.cpp defines them.
#:
#: The output file used to inherit this key from the source, so a
#: Q4_K_M produced from an F16 announced itself as F16 to every tool
#: that asked -- llama.cpp's own load banner, the hub listing, and
#: `hypernix-t1 index`. The tensor table was right and the label was
#: wrong, which is the more expensive way round: nobody re-reads the
#: tensor table to check a field that is right there.
_FILE_TYPES: dict[str, int] = {
    "FP32": 0, "FP16": 1, "BF16": 32,
    "Q4_0": 2, "Q4_1": 3, "Q8_0": 7, "Q5_0": 8, "Q5_1": 9,
    "Q2_K": 10, "Q2_K_S": 10,
    "Q3_K_S": 11, "Q3_K": 12, "Q3_K_M": 12, "Q3_K_L": 13,
    "Q4_K_S": 14, "Q4_K": 15, "Q4_K_M": 15,
    "Q5_K_S": 16, "Q5_K": 17, "Q5_K_M": 17,
    "Q6_K": 18,
}

#: Where HyperNix's own file types start.
#:
#: The sub-bit tiers have no upstream number and cannot borrow one: a
#: half-bit file labelled ``Q2_K`` claims four times the precision it
#: has. These are offset from the GGML type ids in :data:`TIER_TYPES`,
#: well clear of anything upstream uses, so a reader that knows them
#: gets the truth and a reader that does not gets an unrecognised number
#: -- which is the correct thing to say about a file stock llama.cpp
#: cannot load anyway, and is strictly better than the source's.
HNX_FILE_TYPE_BASE = 1200


def file_type_for(spec: TargetSpec) -> int:
    """The ``general.file_type`` this target should write."""
    if spec.kind == "width":
        return _FILE_TYPES[spec.width]
    if spec.kind == "tier":
        return HNX_FILE_TYPE_BASE + (spec.ggml_type - 200)
    if spec.recipe is None:
        raise AssertionError('spec.recipe is not None')
    if spec.recipe.file_type:
        return spec.recipe.file_type
    return _FILE_TYPES.get(spec.recipe.name, _FILE_TYPES.get(spec.recipe.base, 1))


@dataclass(frozen=True)
class Recipe:
    """Which block format each tensor gets, for one named quantisation.

    llama.cpp's "Q4_K_M" is not a block format — Q4_K is. The suffix
    names a *mix*: most tensors at Q4_K, the ones the model leans on
    hardest a step wider. Keeping the two apart is why this is a table
    of policies over :mod:`hypernix.quant.llamaquants` rather than ten
    more encoders.

    ``overrides`` is checked in order, first match wins, against the
    lower-cased tensor name.
    """

    name: str
    base: str
    summary: str
    overrides: tuple[tuple[str, str], ...] = ()
    output: str = ""
    embeddings: str = ""
    #: A per-tensor rule that also sees the layer: ``(lowered name,
    #: layer index or -1, layer count) -> format``. Used by the hybrids,
    #: which spend bits by depth as well as by role. Returning ``""``
    #: falls through to the fields above.
    rule: Callable[[str, int, int], str] | None = None
    #: The average rate, when it is not the base format's.
    estimate: float = 0.0
    #: ``general.file_type`` when upstream has no number for this mix.
    file_type: int = 0

    def format_for(self, tensor_name: str, layer: int = -1, n_layers: int = 0) -> str:
        """The block format (or HyperNix tier) *tensor_name* should get."""
        lowered = tensor_name.lower()
        if self.rule is not None:
            chosen = self.rule(lowered, layer, n_layers)
            if chosen:
                return chosen
        if self.output and (lowered.startswith("output.") or lowered == "output.weight"):
            return self.output
        if self.embeddings and ("token_embd" in lowered or "tok_embeddings" in lowered):
            return self.embeddings
        for fragment, fmt in self.overrides:
            if fragment in lowered:
                return fmt
        return self.base

    @property
    def bits_per_weight(self) -> float:
        if self.estimate:
            return self.estimate
        return llamaquants.FORMATS[self.base].bits_per_weight

    @property
    def ingredients(self) -> tuple[str, ...]:
        """Every format this recipe can write, base first."""
        seen = [self.base]
        for fmt in (self.output, self.embeddings, *(f for _, f in self.overrides),
                    *_HYBRID_INGREDIENTS.get(self.name, ())):
            if fmt and fmt not in seen:
                seen.append(fmt)
        return tuple(seen)

    @property
    def needs_patched_llamacpp(self) -> bool:
        """True when stock llama.cpp cannot run what this writes.

        Q8_K has no weight kernel upstream, and the HyperNix tiers have
        no type id there at all; ggml-hnx's patch adds both.
        """
        return any(
            _ingredient(fmt) in TIER_TYPES or fmt == "Q8_K" for fmt in self.ingredients
        )


# The tensors llama.cpp widens in a "_M" mix. attn_v and ffn_down are
# the two the perplexity numbers move most on, which is why upstream
# spends the extra bits there and nowhere else.
_M_WIDENS = ("attn_v", "ffn_down")
_L_WIDENS = ("attn_v", "ffn_down", "attn_k")


def _mix(name: str, base: str, wider: str, widens: tuple[str, ...], summary: str) -> Recipe:
    return Recipe(
        name=name,
        base=base,
        summary=summary,
        overrides=tuple((fragment, wider) for fragment in widens),
        output="Q6_K",
    )


#: Every quantisation hyprslug can write, by name.
#:
#: The plain names are single block formats. The ``_S``/``_M``/``_L``
#: names are mixes, and they are *our* reading of what upstream does
#: rather than a byte-for-byte reproduction of its table: llama.cpp
#: picks per layer index as well as per tensor role, and a file that
#: claimed to match it exactly would be claiming something nobody has
#: checked. What is exact is the block encoding of every tensor.
RECIPES: dict[str, Recipe] = {}


def _register(recipe: Recipe) -> None:
    RECIPES[recipe.name] = recipe


for _plain_name in ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0",
                    "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_K"):
    _register(Recipe(
        _plain_name, _plain_name,
        f"{llamaquants.FORMATS[_plain_name].bits_per_weight:.2f} bits per weight, "
        f"every eligible tensor.",
    ))

_register(_mix("Q2_K_S", "Q2_K", "Q3_K", _M_WIDENS,
               "2-bit k-quant, small. The narrowest upstream type worth running."))
_register(_mix("Q3_K_S", "Q3_K", "Q3_K", (),
               "3-bit k-quant, small. Uniform Q3_K with a Q6_K head."))
_register(_mix("Q3_K_M", "Q3_K", "Q4_K", _M_WIDENS,
               "3-bit k-quant, medium."))
_register(_mix("Q3_K_L", "Q3_K", "Q5_K", _L_WIDENS,
               "3-bit k-quant, large. The staging tier every descent passes through."))
_register(_mix("Q4_K_S", "Q4_K", "Q4_K", (),
               "4-bit k-quant, small. Uniform Q4_K with a Q6_K head."))
_register(_mix("Q4_K_M", "Q4_K", "Q6_K", _M_WIDENS,
               "4-bit k-quant, medium. The usual default."))
_register(_mix("Q5_K_S", "Q5_K", "Q5_K", (),
               "5-bit k-quant, small."))
_register(_mix("Q5_K_M", "Q5_K", "Q6_K", _M_WIDENS,
               "5-bit k-quant, medium."))

#: ``general.file_type`` for what upstream has no number for. Past the
#: tier range (1200 + type id - 200), for the same reason those are:
#: a reader that knows them gets the truth, and one that does not gets
#: an unknown number rather than a false "Q6_K".
HNX_RECIPE_FILE_TYPE_BASE = 1300
RECIPES["Q8_K"] = Recipe(
    "Q8_K", "Q8_K",
    "9.125 bits per weight: llama.cpp's activation format used as a "
    "weight, an FP32 scale per 256. Token embeddings at Q8_0.",
    # llama.cpp's CPU get_rows has no Q8_K case and aborts on it, so the
    # one tensor read that way gets the nearest type it can read.
    embeddings="Q8_0",
    file_type=HNX_RECIPE_FILE_TYPE_BASE,
)


# --- The hybrids ------------------------------------------------------------
#
# "Auto" in the sense that nobody picks a format per tensor: the rule
# does, from the tensor's role and its depth. Two things decide it,
# and both are what llama.cpp's own mixes lean on:
#
# * Role. attn_v and ffn_down move perplexity most per bit, the output
#   head is read for every token, and ffn_gate/ffn_up are the bulk of
#   the parameters and take the cut best.
# * Depth. The first and last eighth of the layers carry more than the
#   middle -- the same `use_more_bits` pattern upstream uses -- so the
#   aggressive formats only ever land in the middle.
#
# The token embedding stays a stock K-quant in every hybrid. It is read
# with get_rows, and llama.cpp's CPU get_rows has no case for a HyperNix
# type or for Q8_K: it aborts. A file that loads and then dies on the
# first token is worse than one a step bigger.

def _layer_of(lowered: str) -> int:
    if lowered.startswith("blk."):
        head, _, _rest = lowered[4:].partition(".")
        if head.isdigit():
            return int(head)
    return -1


def _depth(layer: int, n_layers: int) -> str:
    """``edge`` (first/last eighth), ``core`` (middle half) or ``shoulder``."""
    if layer < 0 or n_layers <= 0:
        return "shoulder"
    eighth = max(1, n_layers // 8)
    if layer < eighth or layer >= n_layers - eighth:
        return "edge"
    if n_layers // 4 <= layer < n_layers - n_layers // 4:
        return "core"
    return "shoulder"


def _more_bits(layer: int, n_layers: int) -> bool:
    """llama.cpp's ``use_more_bits``: the edges, and every third layer."""
    if layer < 0 or n_layers <= 0:
        return True
    eighth = n_layers // 8
    return layer < eighth or layer >= 7 * n_layers // 8 or (layer - eighth) % 3 == 2


def _role(lowered: str) -> str:
    if _is_output_head(lowered):
        return "output"
    if _is_embedding(lowered):
        return "embed"
    for role in ("attn_v.", "attn_k.", "attn_q.", "attn_qkv", "attn_output",
                 "ffn_down", "ffn_gate", "ffn_up"):
        if role in lowered:
            return role.rstrip(".")
    return "other"


def _q6h_k(lowered: str, layer: int, n_layers: int) -> str:
    """hnx_Q6_H_k: Q8_K where it counts, Q6_K around it, Q3_K_M's cut
    (Q3_K) on the feed-forward bulk of the middle layers."""
    role = _role(lowered)
    if role == "output":
        return "Q8_K"
    if role == "embed":
        return "Q6_K"
    if role in ("attn_v", "ffn_down"):
        return "Q8_K" if _more_bits(layer, n_layers) else "Q6_K"
    if role in ("ffn_gate", "ffn_up"):
        return "Q6_K" if _depth(layer, n_layers) == "edge" else "Q3_K"
    return "Q6_K"


def _q6h_4(lowered: str, layer: int, n_layers: int) -> str:
    """hnx_Q6_H_4: Q6_K where it counts, Q5_K and Q4_K_S's Q4_K through
    the rest, and INT3 and Q2_K on the middle layers' feed-forward."""
    role = _role(lowered)
    depth = _depth(layer, n_layers)
    if role == "output" or role == "attn_v":
        return "Q6_K"
    if role == "embed":
        return "Q4_K"
    if role == "ffn_down":
        return "Q6_K" if _more_bits(layer, n_layers) else "Q5_K"
    if role in ("attn_q", "attn_k"):
        return "Q4_K"
    if role in ("attn_output", "attn_qkv"):
        return "Q5_K"
    if role in ("ffn_gate", "ffn_up"):
        if depth == "edge":
            return "Q5_K"
        if depth == "shoulder":
            return "Q4_K"
        return "Q2_K" if role == "ffn_gate" else "INT3"
    return "Q6_K"


def _q6h_2(lowered: str, layer: int, n_layers: int) -> str:
    """hnx_Q6_H_2: hnx_Q6_H_4 with IQ1_XS for Q2_K, Q3_K_L for Q4_K_S,
    and no INT3 (its slot takes Q3_K_L's Q3_K)."""
    role = _role(lowered)
    depth = _depth(layer, n_layers)
    if role == "output" or role == "attn_v":
        return "Q6_K"
    if role == "embed":
        return "Q3_K"
    if role == "ffn_down":
        return "Q6_K" if _more_bits(layer, n_layers) else "Q5_K"
    if role == "attn_q":
        return "Q3_K"
    if role in ("attn_k", "attn_output", "attn_qkv"):
        # Q3_K_L widens attn_k to Q5_K; attn_output was Q5_K already.
        return "Q5_K"
    if role in ("ffn_gate", "ffn_up"):
        if depth == "edge":
            return "Q5_K"
        if depth == "shoulder":
            return "Q3_K"
        return "IQ1_XS" if role == "ffn_gate" else "Q3_K"
    return "Q6_K"


#: The ``estimate`` on each is the average over a 7B llama's tensors
#: (32 layers, 4096 wide, 11008 feed-forward, 32000 vocabulary); a
#: GQA model with a large vocabulary lands 0.1-0.2 lower.
#: What each hybrid can write, for :attr:`Recipe.ingredients`.
_HYBRID_INGREDIENTS: dict[str, tuple[str, ...]] = {
    "hnx_Q6_H_k": ("Q8_K", "Q6_K", "Q3_K"),
    "hnx_Q6_H_4": ("Q6_K", "Q5_K", "Q4_K", "INT3", "Q2_K"),
    "hnx_Q6_H_2": ("Q6_K", "Q5_K", "Q3_K", "IQ1_XS"),
    "hnx_Q6_H_1": ("Q6_K", "Q4_K", "Q3_K", "INT2", "IQ1_XS", "IQ1_S"),
    "hnx_Q6_H_1m": ("Q5_K", "Q3_K", "Q2_K", "INT2", "HNX_15125BIT", "IQ1_S"),
}

#: IQ1_XS is not a llama.cpp type: upstream's one-bit types are IQ1_S
#: (1.5625 bpw) and IQ1_M (1.75), both built on a 2048-entry grid and
#: unusable without an imatrix. The HyperNix type below IQ1_S is
#: HNX_1375BIT -- every sign plus a magnitude per 16 weights, 1.375 bpw
#: -- so that is what the name means here.
IQ1_XS = "HNX_1375BIT"

#: IQ1_S in a hybrid means its rate, 1.5625 bpw, packed HyperNix's way
#: (HNX_IQ1S: every sign and a 4-bit magnitude per 8 weights). Upstream's
#: IQ1_S grid is not shipped here, and a file labelled IQ1_S that was
#: not would be read as noise by every llama.cpp.
IQ1_S = "HNX_IQ1S"

_register(Recipe(
    "hnx_Q6_H_k", "Q6_K",
    "HyperNix hybrid: Q8_K on the head and on attn_v/ffn_down in the "
    "layers that matter, Q6_K around it, Q3_K on the middle layers' "
    "ffn_gate/ffn_up.",
    rule=_q6h_k, estimate=5.9, file_type=HNX_RECIPE_FILE_TYPE_BASE + 1,
))
_register(Recipe(
    "hnx_Q6_H_4", "Q6_K",
    "HyperNix hybrid: Q6_K head and attn_v, Q5_K/Q4_K through the rest, "
    "INT3 and Q2_K on the middle layers' ffn_up/ffn_gate.",
    rule=_q6h_4, estimate=4.8, file_type=HNX_RECIPE_FILE_TYPE_BASE + 2,
))
_register(Recipe(
    "hnx_Q6_H_2", "Q6_K",
    "HyperNix hybrid: hnx_Q6_H_4 with IQ1_XS (HNX_1375BIT) for Q2_K, "
    "Q3_K_L's formats for Q4_K_S, and no INT3.",
    rule=_q6h_2, estimate=4.5, file_type=HNX_RECIPE_FILE_TYPE_BASE + 3,
))


def _q6h_1(lowered: str, layer: int, n_layers: int) -> str:
    """hnx_Q6_H_1 (0.72.8): INT2, Q6_K, HNX_1375BIT, IQ1_S and Q3_K_M.

    Q6_K on the head; Q3_K_M (Q3_K, widened to Q4_K, and Q6_K on attn_v
    where it counts) through attention and ffn_down; and the feed-forward
    bulk cut hardest where it matters least: INT2 on the shoulders,
    HNX_1375BIT (gate) and IQ1_S (up) in the core.
    """
    role = _role(lowered)
    depth = _depth(layer, n_layers)
    more = _more_bits(layer, n_layers)
    if role == "output":
        return "Q6_K"
    if role == "embed":
        return "Q3_K"
    if role == "attn_v":
        return "Q6_K" if more else "Q4_K"
    if role == "ffn_down":
        return "Q4_K" if more else "Q3_K"
    if role in ("attn_q", "attn_k", "attn_output", "attn_qkv"):
        return "Q3_K"
    if role in ("ffn_gate", "ffn_up"):
        if depth == "edge":
            return "Q3_K"
        if depth == "shoulder":
            return "INT2"
        return "IQ1_XS" if role == "ffn_gate" else "IQ1_S"
    return "Q3_K"


def _q6h_1m(lowered: str, layer: int, n_layers: int) -> str:
    """hnx_Q6_H_1m (0.72.8): INT2, Q5_K, HNX_15125BIT, IQ1_S and Q2_K_M.

    Q5_K on the head and, where it counts, on attn_v and ffn_down;
    Q2_K_M (Q2_K widened to Q3_K) elsewhere in attention; and the
    feed-forward bulk at HNX_15125BIT in the core, IQ1_S (gate) and INT2
    (up) on the shoulders.
    """
    role = _role(lowered)
    depth = _depth(layer, n_layers)
    more = _more_bits(layer, n_layers)
    if role == "output":
        return "Q5_K"
    if role == "embed":
        return "Q3_K"
    if role in ("attn_v", "ffn_down"):
        return "Q5_K" if more else "Q3_K"
    if role in ("attn_q", "attn_k"):
        return "Q2_K"
    if role in ("attn_output", "attn_qkv"):
        return "Q3_K"
    if role in ("ffn_gate", "ffn_up"):
        if depth == "edge":
            return "Q3_K"
        if depth == "shoulder":
            return "IQ1_S" if role == "ffn_gate" else "INT2"
        return "HNX_15125BIT"
    return "Q3_K"


_register(Recipe(
    "hnx_Q6_H_1", "Q6_K",
    "HyperNix hybrid: Q6_K head, Q3_K_M through attention and ffn_down, "
    "INT2 on the shoulder layers' ffn_gate/ffn_up and HNX_1375BIT/IQ1_S "
    "(HNX_IQ1S) on the middle layers'.",
    rule=_q6h_1, estimate=3.2, file_type=HNX_RECIPE_FILE_TYPE_BASE + 4,
))
_register(Recipe(
    "hnx_Q6_H_1m", "Q5_K",
    "HyperNix hybrid: Q5_K head and key layers, Q2_K_M through the rest of "
    "attention, HNX_15125BIT on the middle layers' ffn_gate/ffn_up and "
    "IQ1_S (HNX_IQ1S)/INT2 on the shoulders'.",
    rule=_q6h_1m, estimate=3.1, file_type=HNX_RECIPE_FILE_TYPE_BASE + 5,
))


def _ingredient(fmt: str) -> str:
    """A recipe's format name as the encoder knows it."""
    return {"IQ1_XS": IQ1_XS, "IQ1_S": IQ1_S}.get(fmt, fmt)


#: Source types this can read element-wise without help.
#:
#: A quantised source is read through :mod:`hypernix.quant.llamaquants`
#: instead, which is what makes requantisation possible at all: a
#: Q8_0 GGUF is the only copy of the model most people have, and
#: "quantise from the unquantised weights" is advice they cannot take.
_UNQUANTIZED = {
    int(GGMLType.F32): ("<f", 4),
    int(GGMLType.F16): ("<e", 2),
    int(GGMLType.BF16): (None, 2),
}


#: HyperNix extension GGML type -> the codec that decodes it. Built from
#: :data:`TIER_TYPES` so a tier added there is readable here without a
#: second table to keep in step.
def _extension_packing(ggml_type: int) -> str:
    return next(
        (packing for _tier, (kind, packing) in TIER_TYPES.items()
         if kind == int(ggml_type)),
        "",
    )


def _readable(ggml_type: int) -> bool:
    """Whether hyprslug can turn this type back into floats.

    The HyperNix extension types belong here as much as the upstream
    ones. Leaving them out meant a sub-bit GGUF was not a valid *source*:
    :func:`_should_quantize` declined every tensor with "source type 200
    is one hyprslug cannot read" and the run copied them verbatim --
    reporting success while producing a file that still carried type 200.
    Every caller trying to convert a sub-bit model to something stock
    llama.cpp reads got back a file that stock llama.cpp still refuses.
    """
    kind = int(ggml_type)
    return (
        kind in _UNQUANTIZED
        or llamaquants.is_supported(kind)
        or bool(_extension_packing(kind))
    )


def _bits_per_weight(packing: str) -> float:
    """The rate a packing writes, whichever family it belongs to.

    :data:`WIDTHS` is the third family and its rate is exact rather than
    amortised: there is no block scale to spread over 256 weights, so an
    F16 weight costs 16 bits and not 16-and-a-bit.
    """
    if packing in PACKINGS:
        return PACKINGS[packing].bits_per_weight
    if packing in CODECS:
        return CODECS[packing].bits_per_weight
    if packing in WIDTHS:
        return float(WIDTHS[packing][1] * 8)
    raise HyprslugError(f"No packing named {packing!r}")


def tier_for_packing(packing: str) -> str:
    """The tier name a packing belongs to."""
    for tier, (_, name) in TIER_TYPES.items():
        if name == packing:
            return tier
    raise HyprslugError(f"No tier uses packing {packing!r}")


#: Spellings that name a recipe without resembling it.
#:
#: ``Q4M`` is the one people actually type, and squashing separators does
#: not get there from ``Q4_K_M`` -- the ``K`` is missing, not the
#: underscore. Left unmapped it falls through to "unknown target", which
#: is a confusing way to reject the most common request there is.
RECIPE_ALIASES: dict[str, str] = {
    "Q4M": "Q4_K_M",
    "Q3M": "Q3_K_M",
    "Q5M": "Q5_K_M",
    "Q4S": "Q4_K_S",
    "Q3S": "Q3_K_S",
    "Q5S": "Q5_K_S",
    "Q2S": "Q2_K_S",
    "Q3L": "Q3_K_L",
    # "q8" is what everybody calls Q8_0, and it is unambiguous: there is
    # no other Q8 here. Same for "q6"/"q4"/"q5", which name the K-quant
    # of that width because that is the one anyone means.
    "Q8": "Q8_0",
    "Q6": "Q6_K",
    "Q5": "Q5_K_M",
    "Q4": "Q4_K_M",
    "Q3": "Q3_K_M",
    "Q2": "Q2_K_S",
    # The hybrids, by the short names people type.
    "Q6H": "hnx_Q6_H_k",
    "Q6HK": "hnx_Q6_H_k",
    "HNXQ6H": "hnx_Q6_H_k",
    "Q6H4": "hnx_Q6_H_4",
    "HNXQ6H4": "hnx_Q6_H_4",
    "Q6H2": "hnx_Q6_H_2",
    "HNXQ6H2": "hnx_Q6_H_2",
    "Q6H1": "hnx_Q6_H_1",
    "HNXQ6H1": "hnx_Q6_H_1",
    "Q6H1M": "hnx_Q6_H_1m",
    "HNXQ6H1M": "hnx_Q6_H_1m",
    "Q8K": "Q8_K",
}


#: Extension tiers and widths, under the spellings people type.
#:
#: Separate from :data:`RECIPE_ALIASES` because the targets they resolve
#: to are not recipes. Everything here is matched after separators are
#: stripped, so ``IQ0.5``, ``iq0_5`` and ``iq05`` are one request.
TARGET_ALIASES: dict[str, str] = {
    "IQ05": "IQ0.5_XXXL",
    "IQ0.5": "IQ0.5_XXXL",
    "IQ025": "IQ0.25_UXL",
    "IQ0.25": "IQ0.25_UXL",
    "IQ075": "IQ0.75_M",
    "IQ0.75": "IQ0.75_M",
    "IQ09": "IQ0.9_L",
    "IQ0.9": "IQ0.9_L",
    "HNX1375": "HNX_1375BIT",
    "1375": "HNX_1375BIT",
    "I8": "INT8",
    "I4": "INT4",
    "I2": "INT2",
    "I3": "INT3",
    "I1": "INT1",
    "IQ1XS": "HNX_1375BIT",
    "HNX15125": "HNX_15125BIT",
    "15125": "HNX_15125BIT",
    "1.5125": "HNX_15125BIT",
    "HNXIQ1S": "HNX_IQ1S",
    "FP8E4M3": "FP8",
    "E4M3": "FP8",
    "F8": "FP8",
    "F32": "FP32",
    "FLOAT32": "FP32",
    "F16": "FP16",
    "FLOAT16": "FP16",
    "HALF": "FP16",
    "BFLOAT16": "BF16",
    "BF16": "BF16",
}


def resolve_width(target: str) -> str | None:
    """The :data:`WIDTHS` key *target* names, or ``None``."""
    key = (target or "").strip().upper().replace("-", "_")
    if key in WIDTHS:
        return key
    squashed = key.replace("_", "").replace(".", "")
    aliased = TARGET_ALIASES.get(squashed) or TARGET_ALIASES.get(key)
    return aliased if aliased in WIDTHS else None


def resolve_tier(target: str) -> str | None:
    """The :data:`TIER_TYPES` key *target* names, or ``None``.

    The sub-bit tiers are the ones with punctuation in their names, so
    this is where the separator-insensitivity earns its keep: ``IQ0.5``
    is what the documentation calls it, ``iq0_5`` is what fits in a
    filename, and ``IQ0.5_XXXL`` is the actual key. All three arrive.
    """
    key = (target or "").strip().upper().replace("-", "_")
    if key in TIER_TYPES:
        return key
    squashed = key.replace("_", "").replace(".", "")
    for name in TIER_TYPES:
        if name.upper().replace("_", "").replace(".", "") == squashed:
            return name
    aliased = TARGET_ALIASES.get(squashed) or TARGET_ALIASES.get(key)
    return aliased if aliased in TIER_TYPES else None


def resolve_recipe(tier: str) -> Recipe | None:
    """The :class:`Recipe` for *tier*, or ``None`` if it is a sub-bit tier.

    Case- and separator-insensitive, because ``q4_k_m``, ``Q4_K_M`` and
    ``q4km`` are all the same request and refusing two of them helps
    nobody. :data:`RECIPE_ALIASES` covers the spellings that drop a
    letter rather than a separator.
    """
    key = (tier or "").strip().upper().replace("-", "_")
    if key in RECIPES:
        return RECIPES[key]
    squashed = key.replace("_", "")
    for name, recipe in RECIPES.items():
        # Upper-cased because the hybrids keep the lower-case prefix
        # they were named with: hnx_Q6_H_k.
        if name.upper().replace("_", "") == squashed:
            return recipe
    aliased = RECIPE_ALIASES.get(squashed)
    return RECIPES[aliased] if aliased else None


def resolve_target(target: str) -> tuple[str, str]:
    """``(kind, canonical name)`` for anything :func:`quantize_gguf` takes.

    *kind* is ``"recipe"``, ``"tier"`` or ``"width"``. Raises
    :class:`HyprslugError` naming what is available when *target* is
    none of them — one place that decides what a target string means,
    so the CLI, the bundler and the draft builders cannot disagree about
    whether ``iq0_5`` is a thing.
    """
    recipe = resolve_recipe(target)
    if recipe is not None:
        return "recipe", recipe.name
    tier = resolve_tier(target)
    if tier is not None:
        return "tier", tier
    width = resolve_width(target)
    if width is not None:
        return "width", width
    raise HyprslugError(
        f"Unknown target {target!r}. hyprslug writes: {', '.join(all_targets())}"
    )


def all_targets() -> list[str]:
    """Every name :func:`quantize_gguf` accepts, widest first."""
    return (
        list(WIDTHS)
        + sorted(RECIPES, key=lambda n: -RECIPES[n].bits_per_weight)
        + list(TIER_TYPES)
    )


def _decode_floats(data: bytes, ggml_type: int) -> list[float]:
    """Tensor bytes to a list of floats, quantised source or not."""
    spec = _UNQUANTIZED.get(int(ggml_type))
    if spec is None:
        if llamaquants.is_supported(int(ggml_type)):
            # Requantising loses whatever the first pass lost -- that is
            # unavoidable and it is not silent: the report says the source
            # was already quantised.
            return [float(v) for v in llamaquants.dequantize_array(data, int(ggml_type))]
        packing = _extension_packing(ggml_type)
        if packing:
            # A HyperNix extension source. Going *up* from one of these
            # recovers nothing the packing threw away -- a 0.9-bit tensor
            # re-encoded as Q4_K_M is a Q4_K_M copy of a 0.9-bit model,
            # not a recovered one -- but it is what makes the file
            # readable by a stock loader at all, and the report's
            # requantized_from field says where it came from.
            if packing in CODECS:
                from .lowbit import dequantize_array as _low_dequantize

                return [float(v) for v in _low_dequantize(data, packing)]
            from .subbit import dequantize_array as _sub_dequantize

            return [float(v) for v in _sub_dequantize(data, packing)]
        raise HyprslugError(
            f"hyprslug reads F32, F16, BF16, the llama.cpp block types and the "
            f"HyperNix extension types; this tensor is type {ggml_type}, which "
            f"is none of them."
        )
    fmt, width = spec
    count = len(data) // width
    if fmt is None:
        # BF16 is the top 16 bits of an F32, so widening is a shift, not
        # a conversion — and unlike F16 it cannot overflow doing it.
        return [
            struct.unpack("<f", b"\x00\x00" + data[i * 2:i * 2 + 2])[0]
            for i in range(count)
        ]
    return list(struct.unpack(f"<{count}{fmt[1]}", data[: count * width]))


def _encode_width(values: list[float], width: str) -> bytes:
    """Floats to *width*'s element encoding, no blocks and no scale.

    F16 is the one that can lose a weight rather than merely round it:
    its exponent tops out around 65504, and a value past that becomes an
    inf which then poisons every dot product the tensor takes part in.
    Saturating to the largest finite F16 is wrong too — but it is wrong
    by the size of one weight rather than by the size of the model, and
    it is what every other converter does. The count is reported so the
    choice is visible rather than silent.
    """
    if width == "FP32":
        return struct.pack(f"<{len(values)}f", *values)
    if width == "BF16":
        # The top 16 bits of the F32, round-to-nearest-even on the
        # discarded half. Truncating instead is a half-ULP bias that
        # compounds over a whole model, and it costs one add to avoid.
        out = bytearray(len(values) * 2)
        for index, value in enumerate(values):
            bits = struct.unpack("<I", struct.pack("<f", value))[0]
            if (bits & 0x7F800000) != 0x7F800000:  # not inf/NaN
                bits += 0x7FFF + ((bits >> 16) & 1)
            out[index * 2:index * 2 + 2] = struct.pack("<H", (bits >> 16) & 0xFFFF)
        return bytes(out)
    if width == "FP16":
        # Only *finite* overflows saturate. An infinity in the source was
        # broken before this ran, and turning it into 65504 would hide
        # that: the file would stop looking wrong while still being
        # wrong, and the next person to look would find a suspiciously
        # round number rather than the inf that tells them where to go.
        saturated = [
            (65504.0 if value > 0 else -65504.0)
            if math.isfinite(value) and abs(value) > 65504.0
            else value
            for value in values
        ]
        return struct.pack(f"<{len(saturated)}e", *saturated)
    raise HyprslugError(f"No element width named {width!r}")


def _f16_would_overflow(values: list[float]) -> int:
    """How many finite weights F16 cannot hold. Reported, not hidden.

    Finite only: a weight that is *already* an infinity was broken before
    this ran, and counting it here would blame the conversion for
    something it found rather than caused.
    """
    return sum(1 for value in values if math.isfinite(value) and abs(value) > 65504.0)


def _is_embedding(name: str) -> bool:
    return "token_embd" in name or "tok_embeddings" in name


def _is_output_head(name: str) -> bool:
    return name.startswith("output.") or name == "output.weight"


def _should_quantize(
    tensor: GGUFTensor,
    *,
    block: int,
    quantize_embeddings: bool,
    quantize_output: bool,
) -> tuple[bool, str]:
    """Whether to pack *tensor*, and why not when not."""
    name = tensor.name.lower()
    if len(tensor.shape) < 2:
        return False, "1-D (norm or bias): all of the damage, none of the size"
    forbidden = never_quantize_reason(name)
    if forbidden:
        return False, forbidden
    if not _readable(int(tensor.ggml_type)):
        return False, f"source type {tensor.ggml_type} is one hyprslug cannot read"
    # The *row* length, not the element count. GGML quantises row by
    # row, so the constraint is on ne[0] -- and shape[0] is ne[0],
    # read straight from the file in GGUF's own order.
    #
    # Checking the total instead let a real model through and produced a
    # file llama.cpp refuses to load:
    #
    #     gguf_init_from_reader: tensor 'blk.0.ssm_conv1d.weight' of
    #     type 202 (IQ0.5_XXXL) has 4 elements per row, not a multiple
    #     of block size (256)
    #
    # An SSM convolution weight is [4, N]: four elements per row, and a
    # total of 4N that divides into 256 whenever N does. The total-count
    # check passed, the tensor was packed, and the model would not load.
    #
    # The row check subsumes the total: if ne[0] divides into the block
    # size then so does the product. It also happens to be why packing
    # the flattened array is safe -- with ne[0] a multiple of the block,
    # no block ever straddles two rows.
    row = int(tensor.shape[0])
    if row % block:
        return False, (
            f"{row} elements per row do not divide into {block}-element blocks"
        )
    if not quantize_embeddings and _is_embedding(name):
        return False, "token embeddings (pass quantize_embeddings=True to include)"
    if not quantize_output and _is_output_head(name):
        return False, "output head (pass quantize_output=True to include)"
    return True, ""


@dataclass
class QuantizeReport:
    """What a run actually did — including what it declined to do."""

    tier: str = ""
    packing: str = ""
    formats: dict[str, int] = field(default_factory=dict)
    requantized_from: dict[str, int] = field(default_factory=dict)
    source_bytes: int = 0
    output_bytes: int = 0
    tensors_total: int = 0
    tensors_quantized: int = 0
    tensors_copied: int = 0
    elements_quantized: int = 0
    elements_copied: int = 0
    skipped: list[tuple[str, str]] = field(default_factory=list)
    seconds: float = 0.0
    #: ``tensor -> weights saturated`` when converting to FP16. Empty for
    #: every other target, and empty for FP16 too unless a weight
    #: actually exceeded 65504 — which is rare, and the reason the count
    #: is here rather than left to be discovered from an eval.
    f16_overflows: dict[str, int] = field(default_factory=dict)
    #: What the source was before hyprslug made a GGUF of it, when it was
    #: not one: ``"hyperNix0x-v2"`` for a Brewer folder or checkpoint.
    converted_from: str = ""

    @property
    def weights_saturated(self) -> int:
        return sum(self.f16_overflows.values())

    @property
    def compression(self) -> float:
        return (self.source_bytes / self.output_bytes) if self.output_bytes else 0.0

    @property
    def quantized_fraction(self) -> float:
        total = self.elements_quantized + self.elements_copied
        return (self.elements_quantized / total) if total else 0.0

    @property
    def elements_total(self) -> int:
        return self.elements_quantized + self.elements_copied

    @property
    def effective_bits_per_weight(self) -> float:
        """What the *file* costs per weight, not what the tier packs at.

        The number the tier is named for describes the tensors it packs.
        It says nothing about the ones left alone -- and on a model with
        a large vocabulary those are most of the file. A Qwen3-class 2B
        has a 151,936-token vocabulary, so `token_embd` and `output` are
        622M of its 2.03B parameters; left at BF16 they are 1.24 GB
        before a single packed tensor is written, and `IQ0.5_XXXL`
        produces a 1.4 GB file at 5.3 bits per weight. Picking a
        different tier barely moves it.

        Reporting only the tier's rate is how somebody spends an hour
        quantising and gets a file ten times the size they asked for,
        with nothing anywhere saying why.
        """
        return (self.output_bytes * 8 / self.elements_total) if self.elements_total else 0.0

    @property
    def tier_bits_per_weight(self) -> float:
        """The rate the packing writes, for the tensors it touched."""
        return _bits_per_weight(self.packing) if self.packing else 0.0

    @property
    def name_is_misleading(self) -> bool:
        """True when the file costs far more per weight than its tier.

        1.5x is deliberately generous: norms and biases are always
        copied and always small, so a little overshoot is the design
        working. Ten times over is the embedding table, and worth
        shouting about.
        """
        tier = self.tier_bits_per_weight
        return bool(tier) and self.effective_bits_per_weight > tier * 1.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "packing": self.packing,
            "source_bytes": self.source_bytes,
            "output_bytes": self.output_bytes,
            "compression": round(self.compression, 3),
            "tensors_total": self.tensors_total,
            "tensors_quantized": self.tensors_quantized,
            "tensors_copied": self.tensors_copied,
            "formats": dict(sorted(self.formats.items())),
            "requantized_from": dict(sorted(self.requantized_from.items())),
            "quantized_fraction": round(self.quantized_fraction, 4),
            "effective_bits_per_weight": round(self.effective_bits_per_weight, 3),
            "tier_bits_per_weight": round(self.tier_bits_per_weight, 3),
            "name_is_misleading": self.name_is_misleading,
            "skipped": [{"tensor": n, "reason": r} for n, r in self.skipped],
            "f16_overflows": dict(sorted(self.f16_overflows.items())),
            "weights_saturated": self.weights_saturated,
            "seconds": round(self.seconds, 2),
            "converted_from": self.converted_from,
        }

    def describe(self) -> str:
        # A recipe has no single packing -- its tensors are in several
        # formats, listed under "mix" -- so the per-packing rate would
        # print as 0.000 and the header as "()".
        rate = (
            f" ({self.tier_bits_per_weight:.3f} where it packed)" if self.packing else ""
        )
        lines = [
            f"{self.tier}  ({self.packing})" if self.packing else self.tier,
            f"  {self.source_bytes / 1e6:.1f} MB -> {self.output_bytes / 1e6:.1f} MB "
            f"({self.compression:.1f}x)",
            f"  {self.tensors_quantized}/{self.tensors_total} tensors packed, "
            f"{self.quantized_fraction * 100:.1f}% of weights",
            f"  {self.effective_bits_per_weight:.2f} bits/weight over the whole file{rate}",
        ]
        if self.name_is_misleading:
            over = self.effective_bits_per_weight / self.tier_bits_per_weight
            lines.append("")
            lines.append(
                f"  ! This file costs {over:.0f}x what the tier name suggests."
            )
            lines.append(
                "    The tensors left at source precision are most of it -- on a"
            )
            lines.append(
                "    large vocabulary, token_embd and output alone can be a third"
            )
            lines.append(
                "    of the parameters and nearly all of the bytes."
            )
            lines.append("    To get the size the tier is named for:")
            lines.append("      --quantize-embeddings --quantize-output")
            lines.append("")
        if self.converted_from:
            lines.append(f"  from a {self.converted_from} model, via an F16 GGUF")
        if len(self.formats) > 1:
            mix = ", ".join(f"{fmt} x{count}" for fmt, count in sorted(self.formats.items()))
            lines.append(f"  mix: {mix}")
        if self.f16_overflows:
            lines.append(
                f"  ! {self.weights_saturated} weight(s) in "
                f"{len(self.f16_overflows)} tensor(s) exceeded F16's range and "
                f"were saturated to +/-65504."
            )
            lines.append(
                "    BF16 holds them: it has F32's exponent and fewer mantissa"
            )
            lines.append(
                "    bits, so the same weights round instead of clipping."
            )
        if self.requantized_from:
            # Requantising compounds the first pass's error. Whether that
            # matters is the operator's call; whether they get to make it
            # is not.
            was = ", ".join(
                f"{fmt} x{count}" for fmt, count in sorted(self.requantized_from.items())
            )
            lines.append(f"  ! requantised from an already-quantised source: {was}")
        if self.tensors_copied:
            lines.append(f"  {self.tensors_copied} copied at source precision:")
            for name, reason in self.skipped[:5]:
                lines.append(f"    {name}: {reason}")
            if len(self.skipped) > 5:
                lines.append(f"    ... and {len(self.skipped) - 5} more")
        return "\n".join(lines)


@dataclass(frozen=True)
class TensorPlan:
    """One tensor's fate under one target: what type, and how encoded.

    Split out of :func:`quantize_gguf` so that
    :mod:`hypernix.quant.multiquant` can ask "what would this target do
    to this model?" without writing a file to find out — a bundle has to
    declare every tensor of every variant before it can write the first
    byte of any of them, and re-deriving the answer there would be a
    second copy of the selection rules to keep in step with these.
    """

    #: The tensor in the source file.
    source: GGUFTensor
    #: The GGML type it will be written as.
    ggml_type: int
    #: ``""`` for a verbatim copy; a llama.cpp block format name
    #: (``"Q4_K"``); ``"sub-bit"``; or ``"width"``.
    encoding: str
    #: Why it is being copied, when it is. Empty otherwise.
    reason: str = ""

    @property
    def name(self) -> str:
        return self.source.name

    @property
    def copied(self) -> bool:
        return not self.encoding


@dataclass(frozen=True)
class TargetSpec:
    """A resolved target: which of the three families, and its parameters."""

    kind: str                 # "recipe" | "tier" | "width"
    name: str                 # canonical name
    recipe: Recipe | None = None
    packing: str = ""         # sub-bit / codebook packing name
    width: str = ""           # WIDTHS key
    ggml_type: int = 0        # the single type a tier or width writes

    @property
    def bits_per_weight(self) -> float:
        if self.recipe is not None:
            return self.recipe.bits_per_weight
        return _bits_per_weight(self.packing or self.width)


def target_spec(target: str) -> TargetSpec:
    """Resolve *target* to a :class:`TargetSpec`."""
    kind, canonical = resolve_target(target)
    if kind == "recipe":
        return TargetSpec(kind, canonical, recipe=RECIPES[canonical])
    if kind == "width":
        return TargetSpec(kind, canonical, width=canonical,
                          ggml_type=WIDTHS[canonical][0])
    ggml_type, packing = TIER_TYPES[canonical]
    if packing not in PACKINGS and packing not in CODECS:
        raise HyprslugError(
            f"Tier {canonical} names packing {packing!r}, which does not exist."
        )
    return TargetSpec(kind, canonical, packing=packing, ggml_type=ggml_type)


def plan_tensors(
    model: GGUFFile,
    spec: TargetSpec,
    *,
    quantize_embeddings: bool | None = None,
    quantize_output: bool | None = None,
) -> list[TensorPlan]:
    """What *spec* would do to each of *model*'s tensors.

    The single place the selection rules live. :func:`quantize_gguf`
    calls it, and so does the bundler — so a rule added here (the
    row-length check, say) cannot apply to one and not the other.
    """
    if quantize_embeddings is None:
        # A width conversion has no reason to leave anything out: it is
        # not throwing away resolution to save space, it is restating
        # every weight at a different precision, and skipping the
        # embedding table would produce a "FP16" file with a Q8_0
        # embedding in it. The sub-bit tiers skip both by default because
        # at half a bit the embedding table *is* the model.
        quantize_embeddings = spec.kind in ("recipe", "width")
    if quantize_output is None:
        quantize_output = spec.kind in ("recipe", "width")

    n_layers = 1 + max(
        (_layer_of(t.name.lower()) for t in model.tensors), default=-1,
    )
    plans: list[TensorPlan] = []
    for tensor in model.tensors:
        lowered = tensor.name.lower()
        if spec.kind == "width":
            # A width conversion has no block, so the divisibility rule
            # that protects a block quantiser does not apply: every
            # tensor converts, including the 1-D norms a quantiser
            # deliberately leaves alone. Refusing them here would leave
            # a "FP16" file with F32 norms in it -- which loads, and is
            # not the file that was asked for.
            do_it = _readable(int(tensor.ggml_type))
            reason = "" if do_it else (
                f"source type {tensor.ggml_type} is one hyprslug cannot read"
            )
            if do_it and spec.width != "FP32" and str(
                    model.metadata.get("general.architecture", "")).lower().startswith("hnx0x"):
                # The HyperNix architectures (native/ggml-hnx) multiply by their
                # norms, gates, biases and Keel slots element-wise, and ggml's CPU
                # mul has no F16/BF16 second operand: a narrowed copy aborts at the
                # first token. So narrowing leaves those in F32, as llama.cpp's own
                # converter does. (Other architectures keep the full conversion.)
                keep = (
                    "1-D (norm or bias): kept F32, ggml cannot multiply by it narrower"
                    if len(tensor.shape) < 2 else never_quantize_reason(lowered)
                )
                if keep:
                    do_it, reason = False, keep
            if do_it and not quantize_embeddings and _is_embedding(lowered):
                do_it, reason = False, "token embeddings (--no-quantize-embeddings)"
            if do_it and not quantize_output and _is_output_head(lowered):
                do_it, reason = False, "output head (--no-quantize-output)"
            if do_it and int(tensor.ggml_type) == spec.ggml_type:
                # Already at the target width. Copying the bytes is both
                # faster and exactly lossless, where a decode/re-encode
                # round trip through F16 is only nearly so.
                do_it, reason = False, f"already {spec.width}"
            plans.append(TensorPlan(
                tensor,
                spec.ggml_type if do_it else tensor.ggml_type,
                "width" if do_it else "",
                reason,
            ))
            continue

        chosen = (
            _ingredient(spec.recipe.format_for(tensor.name, _layer_of(lowered), n_layers))
            if spec.recipe else ""
        )
        block = (
            llamaquants.FORMATS[chosen].block
            if chosen in llamaquants.FORMATS else BLOCK_SIZE
        )
        do_it, reason = _should_quantize(
            tensor,
            block=block,
            quantize_embeddings=quantize_embeddings,
            quantize_output=quantize_output,
        )
        if not do_it:
            plans.append(TensorPlan(tensor, tensor.ggml_type, "", reason))
        elif spec.recipe is not None and chosen in TIER_TYPES:
            # A hybrid's HyperNix ingredient: the tier's type, and its
            # name as the encoding so encode_tensor knows the packing.
            plans.append(TensorPlan(tensor, TIER_TYPES[chosen][0], chosen))
        elif spec.recipe is not None:
            plans.append(TensorPlan(
                tensor, llamaquants.FORMATS[chosen].ggml_type, chosen,
            ))
        else:
            plans.append(TensorPlan(tensor, spec.ggml_type, "sub-bit"))
    return plans


def encode_tensor(
    raw: bytes,
    source_type: int,
    plan: TensorPlan,
    spec: TargetSpec,
    *,
    importance: list[float] | None = None,
) -> tuple[bytes, int]:
    """Encode one tensor's bytes under *plan*. Returns ``(bytes, saturated)``.

    *saturated* counts weights F16 could not hold; zero for every other
    target. Raises :class:`HyprslugError` with the tensor named on any
    encoder failure, because "quantisation failed" halfway through a 70B
    is not an actionable message.
    """
    if plan.copied:
        return raw, 0
    values = _decode_floats(raw, source_type)
    if plan.encoding == "width":
        lost = _f16_would_overflow(values) if spec.width == "FP16" else 0
        return _encode_width(values, spec.width), lost
    if importance is not None:
        # An imatrix carries one number per *input channel*; a quantiser
        # wants one per weight, and a GGUF weight tensor is rows of
        # n_input elements, so the vector tiles. Where the two cannot be
        # reconciled the imatrix is a different model's, and applying it
        # would weight the wrong positions -- worse than not applying it,
        # so say so and carry on without it.
        expanded = expand_for_tensor(importance, len(values))
        if expanded is None:
            logger.warning(
                "hyprslug: imatrix for %s has %d entries, which does not divide "
                "the tensor's %d; ignoring it",
                plan.name, len(importance), len(values),
            )
        importance = expanded
    if plan.encoding in TIER_TYPES:
        packing = TIER_TYPES[plan.encoding][1]
        try:
            if packing in CODECS:
                return lowbit_quantize(values, packing), 0
            return quantize_tensor(values, packing, importance), 0
        except (SubBitError, LowBitError) as exc:
            raise HyprslugError(f"{plan.name}: {exc}") from exc
    if plan.encoding == "sub-bit":
        try:
            if spec.packing in CODECS:
                # A fixed codebook carries its own magnitude, so an
                # imatrix has nothing to decide here -- there is no scale
                # to steer and no sign to drop. Passing one would be
                # accepting an argument and ignoring it.
                return lowbit_quantize(values, spec.packing), 0
            return quantize_tensor(values, spec.packing, importance), 0
        except (SubBitError, LowBitError) as exc:
            raise HyprslugError(f"{plan.name}: {exc}") from exc
    try:
        return llamaquants.quantize_array(values, plan.encoding, importance), 0
    except llamaquants.LlamaQuantError as exc:
        raise HyprslugError(f"{plan.name}: {exc}") from exc


def write_provenance(
    writer: GGUFWriter, spec: TargetSpec, *, imatrix: bool = False, prefix: str = ""
) -> None:
    """Record what was done to the model, in the model.

    Not a sidecar. A sidecar can be lost in a copy, and then nothing
    about the file says what produced it — which is how a model ends up
    on a hub labelled ``Q4_K_M`` with no way to check.

    *prefix* namespaces the keys for one variant of a bundle, where the
    file carries several quantisations and one set of top-level keys
    could only describe one of them.
    """
    def _set(key: str, value: Any) -> None:
        writer.set_metadata(f"{prefix}{key}" if prefix else key, value)

    _set("hypernix.quantiser", "hyprslug")
    _set("hypernix.tier", spec.name)
    _set("hypernix.imatrix", bool(imatrix))
    if not prefix:
        # Overwrites the source's, which is the point: the key was
        # copied across with the rest of the metadata and then left to
        # describe a file that no longer existed.
        writer.set_metadata("general.file_type", file_type_for(spec),
                            type_hint=_UINT32)
        # llama.cpp writes this on every file it quantises and readers
        # use it to decide how to interpret the block layouts. A file
        # that carries quantised tensors and no version is a file that
        # was quantised by something that did not know it mattered.
        writer.set_metadata("general.quantization_version", 2,
                            type_hint=_UINT32)
    if spec.kind == "width":
        _set("hypernix.sub_bit", False)
        _set("hypernix.width", spec.width)
        description = (
            f"{spec.width} ({WIDTHS[spec.width][1] * 8} bits per weight, "
            f"no block scale) via hyprslug"
        )
    elif spec.kind == "tier":
        _set("hypernix.packing", spec.packing)
        _set("hypernix.sub_bit", True)
        description = (
            f"HyperNix {spec.name} ({_bits_per_weight(spec.packing):.3f} bpw)"
        )
    else:
        if spec.recipe is None:
            raise AssertionError('spec.recipe is not None')
        _set("hypernix.sub_bit", False)
        _set("hypernix.base_format", spec.recipe.base)
        if spec.recipe.rule is not None:
            _set("hypernix.hybrid", True)
            _set("hypernix.ingredients", ",".join(
                _ingredient(fmt) for fmt in spec.recipe.ingredients))
        if spec.recipe.needs_patched_llamacpp:
            _set("hypernix.needs", "ggml-hnx")
        rate = "bpw est." if spec.recipe.estimate else "bpw base"
        description = (
            f"{spec.recipe.name} ({spec.recipe.bits_per_weight:.2f} {rate}) "
            f"via hyprslug"
        )
    if prefix:
        _set("hypernix.description", description)
    else:
        writer.set_metadata("general.file_type_description", description)


def load_imatrix(path: str | Path) -> dict[str, list[float]]:
    """Read an importance matrix, keyed by tensor name.

    Both formats: llama.cpp's binary ``.imatrix`` — the one people share
    — and JSON. :mod:`hypernix.quant.imatrix` decides which by content
    rather than by suffix, because people rename these files.
    """
    from .imatrix import Imatrix, ImatrixError

    try:
        return Imatrix.load(path).to_simple_dict()
    except ImatrixError as exc:
        raise HyprslugError(f"Could not read imatrix {path}: {exc}") from exc


def is_brewer_source(path: str | Path) -> bool:
    """True for a HyperNix V2/V3-family model folder or a Brewer ``.pt``.

    V3, V3-2 and V3-3 folders have ``d_model`` configs and need the
    architecture-aware GGUF exporter before the generic HF converter.
    """
    candidate = Path(path)
    if candidate.is_file():
        return candidate.suffix.lower() == ".pt"
    # The V3 family has its own exporter; do not misroute it through the
    # V2-only Brewer exporter or the generic Hugging Face converter.
    config_path = candidate / "config.json"
    if config_path.is_file():
        try:
            import json
            arch = str(json.loads(config_path.read_text(encoding="utf-8")).get("arch", "")).lower()
        except (OSError, ValueError, TypeError):
            arch = ""
        if arch in ("hypernix0x-v3", "hypernix0x-v3-2", "hypernix0x-v3-3"):
            return True
    from ..hyperlink.brewed import is_brewed_dir

    if is_brewed_dir(candidate):
        return True
    # A folder uploaded from a training run has no config.json, and was
    # taken for a Hugging Face one: the generic converter then wrote
    # `general.architecture = hypernix`, which no llama.cpp opens. Its
    # tensor names say what it is.
    from ..models.brewer_gguf import has_brewer_weights

    return has_brewer_weights(candidate)


def quantize_gguf(
    source: str | Path,
    destination: str | Path,
    tier: str,
    *,
    imatrix: str | Path | dict[str, list[float]] | None = None,
    quantize_embeddings: bool | None = None,
    quantize_output: bool | None = None,
    progress: Callable[[dict], None] | None = None,
) -> QuantizeReport:
    """Quantise *source* to *tier*, writing *destination*.

    *tier* is either a llama.cpp quantisation — a block format like
    ``Q4_K`` or a mix like ``Q4_K_M`` — or one of the HyperNix sub-bit
    tiers in :data:`TIER_TYPES`. Returns a :class:`QuantizeReport`
    describing what was packed and what was not. Nothing here invokes
    llama.cpp, at any point, for any tier.

    *quantize_embeddings* and *quantize_output* default to what the
    target implies: a llama.cpp mix quantises both (with the head a step
    wider, as upstream does), and a sub-bit tier leaves both alone,
    because at half a bit the embedding table is the model.
    """
    source_path = Path(source)
    destination_path = Path(destination)
    spec = target_spec(tier)
    if not source_path.exists():
        raise HyprslugError(f"No such model: {source_path}")
    if is_brewer_source(source_path):
        return _quantize_brewer(
            source_path, destination_path, tier,
            imatrix=imatrix, quantize_embeddings=quantize_embeddings,
            quantize_output=quantize_output, progress=progress,
        )
    if source_path.is_dir():
        # A fused hnx0xv2image model is a folder of safetensors: it goes
        # into a GGUF of its own first. Any other folder used to reach
        # GGUFFile.read and die on IsADirectoryError.
        from ..models.hnx0xv2image_gguf import is_fused_folder

        if is_fused_folder(source_path):
            from ..models.hnx0xv2image_gguf import quantize as quantize_image

            return quantize_image(
                source_path, destination_path, tier,
                imatrix=imatrix, quantize_embeddings=quantize_embeddings,
                quantize_output=quantize_output, progress=progress,
            )
        raise HyprslugError(
            f"{source_path} is a folder. hyprslug quantises a GGUF, a HyperNix "
            f"V2/V3-family model folder or a fused hnx0xv2image folder; "
            f"convert a Hugging Face folder to GGUF first (`hnx convert`)."
        )

    weights_by_tensor: dict[str, list[float]] = {}
    if isinstance(imatrix, dict):
        weights_by_tensor = imatrix
    elif imatrix is not None:
        weights_by_tensor = load_imatrix(imatrix)

    started = time.time()
    try:
        model = GGUFFile.read(source_path)
    except GGUFError as exc:
        raise HyprslugError(f"{source_path}: {exc}") from exc

    report = QuantizeReport(
        tier=spec.name,
        packing=spec.packing or spec.width,
        source_bytes=source_path.stat().st_size,
        tensors_total=len(model.tensors),
    )

    writer = GGUFWriter(destination_path, alignment=model.alignment)
    writer.copy_metadata_from(model)
    write_provenance(writer, spec, imatrix=bool(weights_by_tensor))

    plans = plan_tensors(
        model, spec,
        quantize_embeddings=quantize_embeddings,
        quantize_output=quantize_output,
    )
    by_name: dict[str, TensorPlan] = {}
    for plan in plans:
        writer.add_tensor(plan.name, plan.source.shape, plan.ggml_type)
        by_name[plan.name] = plan
        if plan.copied:
            report.tensors_copied += 1
            report.elements_copied += plan.source.elements
            report.skipped.append((plan.name, plan.reason))
            continue
        report.tensors_quantized += 1
        report.elements_quantized += plan.source.elements
        label = plan.encoding if spec.kind == "recipe" else spec.name
        report.formats[label] = report.formats.get(label, 0) + 1
        if int(plan.source.ggml_type) not in _UNQUANTIZED:
            was = GGMLType(int(plan.source.ggml_type)).name
            report.requantized_from[was] = report.requantized_from.get(was, 0) + 1

    done = 0
    overflowed: dict[str, int] = {}

    def _data_for(declared: GGUFTensor) -> bytes:
        nonlocal done
        plan = by_name[declared.name]
        raw = model.tensor_bytes(plan.source)
        done += 1
        if progress is not None:
            try:
                progress({
                    "event": "tensor",
                    "name": declared.name,
                    "index": done,
                    "total": len(plans),
                    "quantized": not plan.copied,
                    "format": plan.encoding,
                })
            except Exception:  # noqa: BLE001 - a listener must not fail the run
                logger.debug("hyprslug: progress callback raised", exc_info=True)
        payload, saturated = encode_tensor(
            raw, int(plan.source.ggml_type), plan, spec,
            importance=weights_by_tensor.get(declared.name),
        )
        if saturated:
            # Saturating is the least bad option and it is still a loss,
            # so it is counted and shown rather than left for someone to
            # find in the perplexity.
            overflowed[declared.name] = saturated
        return payload

    try:
        writer.write(_data_for)
    except (GGUFError, OSError) as exc:
        raise HyprslugError(f"Could not write {destination_path}: {exc}") from exc

    report.output_bytes = destination_path.stat().st_size
    report.f16_overflows = dict(overflowed)
    report.seconds = time.time() - started
    if progress is not None:
        try:
            progress({"event": "done", **report.to_dict()})
        except Exception:  # noqa: BLE001
            logger.debug("hyprslug: progress callback raised", exc_info=True)
    return report


def _quantize_brewer(
    source: Path,
    destination: Path,
    tier: str,
    **options: Any,
) -> QuantizeReport:
    """A ``hyperNix0x-v2`` model: export to an F16 GGUF, then quantise that.

    The intermediate goes beside the destination rather than in the
    system temp directory, which on a lot of machines is a small tmpfs
    and a model's F16 copy is the largest file in the pipeline. It is
    removed afterwards whatever happens.
    """
    import tempfile

    from ..models.brewer_gguf import GGUFExportError, export_gguf

    config_path = source / "config.json" if source.is_dir() else None
    source_arch = "hyperNix0x-v2"
    if config_path is not None and config_path.is_file():
        try:
            import json
            source_arch = str(json.loads(config_path.read_text(encoding="utf-8")).get("arch", source_arch))
        except (OSError, ValueError, TypeError):
            pass

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".hyprslug-", dir=destination.parent) as scratch:
        staged = Path(scratch) / "model.f16.gguf"
        try:
            if source_arch.lower() in ("hypernix0x-v3", "hypernix0x-v3-2", "hypernix0x-v3-3"):
                from ..models.hnx0xv3_gguf import export_v3_folder

                export_v3_folder(source, staged, outtype="f16")
            else:
                export_gguf(source, staged, outtype="f16")
        except (GGUFExportError, OSError, ValueError) as exc:
            raise HyprslugError(f"Could not convert {source} to GGUF: {exc}") from exc
        report = quantize_gguf(staged, destination, tier, **options)
    report.converted_from = source_arch
    return report
