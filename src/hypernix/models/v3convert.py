"""hypernix.models.v3convert — move a model between HyperNix0xV3 (3.0), V3-2 (3.2) and V3-3 (3.3).

The three share their blocks (Tidepool attention, Keel state, the FFN): V3-2
arranges them as a prelude, a looped core and a coda, each behind a learned
skip gate, and V3-3 is V3-2's weights with a compact KV cache. So a trained
model can change architecture without retraining:

* **3.0 → 3.2 / 3.3** is exact. The V3 blocks are laid out as prelude, core
  (one pass) and coda; each skip gate is held open (weight 0, bias 30, so
  the gate is 1.0 in float32), the input injection and loop embeddings are
  zero, and there is no tool layer. The new model computes the old one's
  function (logits agree to float rounding, about 1e-4 on a trained model).
  ``loops`` above 1 repeats the core, which is a different function: a
  starting point for training a looped model, reported as not exact.
* **3.2 ↔ 3.3** is exact both ways: the same tensors, with or without the
  cache settings (``kv_bits`` and the rest).
* **3.2 / 3.3 → 3.0** unrolls the loop (the core's shared weights copied
  once per pass). It is exact only when the V3-2 extras do nothing: every
  skip gate fully open, no input injection or loop embedding, no tool layer
  and no early exit, which is what a 3.0 → 3.2 conversion produces. Anything
  else is refused, or, with ``force=True``, converted with them dropped and
  reported as not exact.

``convert_folder`` does it to a model folder (``config.json`` +
``model.safetensors`` + tokenizer files); ``hnx-v3convert`` is the command::

    hnx-v3convert my-v3 my-v33 --to 3.3 [--split 1,2,1] [--kv-bits 3] [--check]
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from .hnx0xv3 import HyperNix0xV3Config
from .hnx0xv3_2 import ARCH as V32
from .hnx0xv3_2 import ARCH_V33 as V33
from .hnx0xv3_2 import HyperNix0xV32Config, config_from_dict, model_for

__all__ = ["V3", "V32", "V33", "ALIASES", "OPEN_GATE_BIAS", "Converted", "target_arch", "default_split",
           "convert", "convert_folder", "check", "main"]

V3 = "hypernix0x-v3"
ALIASES = {
    "v3": V3, "3": V3, "3.0": V3, "3-0": V3, "v30": V3, "v3.0": V3, V3: V3,
    "v3-2": V32, "3.2": V32, "3-2": V32, "v32": V32, "v3.2": V32, V32: V32,
    "v3-3": V33, "3.3": V33, "3-3": V33, "v33": V33, "v3.3": V33, V33: V33,
}
#: A skip gate's bias that makes sigmoid(bias) exactly 1.0 in float32 (and bfloat16, float16).
OPEN_GATE_BIAS = 30.0
#: V3-3's cache settings; kept from a V3-3 source unless overridden.
KV_FIELDS = ("kv_bits", "kv_key_quant", "kv_recent", "kv_qat", "kv_seed")
#: Files a model folder carries besides its config and weights.
SIDE_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json",
              "char_vocab.json", "README.md")


@dataclass
class Converted:
    """A conversion's result: the new config, its weights, and whether it is the same function."""

    config: HyperNix0xV3Config
    state: dict[str, torch.Tensor]
    exact: bool
    notes: list[str] = field(default_factory=list)


def target_arch(name: str) -> str:
    """``hypernix0x-v3`` / ``-v3-2`` / ``-v3-3`` for a target spelled ``3.0``, ``v3-2``, ``3.3`` ..."""
    key = str(name).strip().lower()
    if key not in ALIASES:
        raise ValueError(f"unknown target {name!r}: 3.0 (v3), 3.2 (v3-2) or 3.3 (v3-3)")
    return ALIASES[key]


def default_split(n_layers: int) -> tuple[int, int, int]:
    """(prelude, core, coda) for *n_layers* V3 blocks: one each side of the core when there are three or more."""
    if n_layers < 1:
        raise ValueError("a model needs at least one block")
    if n_layers == 1:
        return 0, 1, 0
    if n_layers == 2:
        return 1, 1, 0
    return 1, n_layers - 2, 1


def _arch(config: Any) -> str:
    arch = config.get("arch") if isinstance(config, dict) else getattr(config, "arch", "")
    return str(arch or V3).lower()


def _base_fields(config: HyperNix0xV3Config) -> dict[str, Any]:
    """The fields every V3-family config shares (the blocks' shape and the rest of V3's)."""
    data = config.to_dict()
    return {k: data[k] for k in HyperNix0xV3Config.__dataclass_fields__ if k in data and k not in ("arch",)}


def _looped_config(base: dict[str, Any], target: str, split: tuple[int, int, int], loops: int,
                   kv: dict[str, Any], overrides: dict[str, Any]) -> HyperNix0xV32Config:
    n_prelude, n_core, n_coda = split
    fields: dict[str, Any] = {
        **base, "n_prelude": n_prelude, "n_core": n_core, "n_coda": n_coda, "n_loops": loops,
        "max_loops": 0, "tool_layer": False, "layer_drop": 0.0, "loop_exit_threshold": 0.0,
        "skip_threshold": 0.0,
    }
    if target == V33:
        fields.update(kv)
    fields.update(overrides)
    fields["arch"] = target
    fields["name"] = str(overrides.get("name") or base.get("name") or "model")
    config = config_from_dict(fields)
    assert isinstance(config, HyperNix0xV32Config)
    return config


def _v3_to_looped(config: HyperNix0xV3Config, state: dict[str, torch.Tensor], target: str,
                  split: tuple[int, int, int] | None, loops: int, kv: dict[str, Any],
                  overrides: dict[str, Any]) -> Converted:
    n = int(config.n_layers)
    split = tuple(split) if split is not None else default_split(n)  # type: ignore[assignment]
    assert split is not None
    if len(split) != 3 or sum(split) != n or split[1] < 1 or min(split) < 0:
        raise ValueError(f"split {split} must be (prelude, core, coda), core at least 1, adding up to "
                         f"the model's {n} blocks")
    new = _looped_config(_base_fields(config), target, split, loops, kv, overrides)
    sample = state["embed.weight"]
    d = int(config.d_model)
    out: dict[str, torch.Tensor] = {}
    names = ([f"prelude.{i}" for i in range(split[0])] + [f"core.{i}" for i in range(split[1])]
             + [f"coda.{i}" for i in range(split[2])])
    for key, tensor in state.items():
        if key.startswith("blocks."):
            index, rest = key[len("blocks."):].split(".", 1)
            out[f"{names[int(index)]}.block.{rest}"] = tensor
        else:
            out[key] = tensor
    for name in names:
        out[f"{name}.skip.weight"] = sample.new_zeros(1, d)
        out[f"{name}.skip.bias"] = sample.new_full((1,), OPEN_GATE_BIAS)
    out["inject_norm.weight"] = sample.new_ones(d)
    out["inject_scale"] = sample.new_zeros(d)
    out["loop_embed.weight"] = sample.new_zeros(new.max_loops, d)
    notes = [f"blocks laid out as prelude {split[0]}, core {split[1]} x {loops} pass(es), coda {split[2]}"]
    exact = loops == 1
    if not exact:
        notes.append(f"loops={loops} repeats the core: a different function, to train from (not exact)")
    return Converted(new, out, exact, notes)


def _gate_open(state: dict[str, torch.Tensor], prefix: str) -> bool:
    weight, bias = state.get(f"{prefix}.skip.weight"), state.get(f"{prefix}.skip.bias")
    if weight is None or bias is None:
        return False
    return bool((weight == 0).all()) and bool((torch.sigmoid(bias.float()) == 1.0).all())


def _looped_to_v3(config: HyperNix0xV32Config, state: dict[str, torch.Tensor], force: bool,
                  overrides: dict[str, Any]) -> Converted:
    loops = int(config.n_loops)
    problems = []
    if config.tool_layer or any(k.startswith(("tool.", "tool_gate.")) for k in state):
        problems.append("it has a tool layer")
    if config.loop_exit_threshold > 0:
        problems.append("it exits loops early (loop_exit_threshold)")
    if config.skip_threshold > 0:
        problems.append("it skips blocks at inference (skip_threshold)")
    if bool((state["inject_scale"] != 0).any()):
        problems.append("its input injection is on (inject_scale is not zero)")
    if bool((state["loop_embed.weight"][:loops] != 0).any()):
        problems.append("its loop embeddings are not zero")
    gated = ([f"prelude.{i}" for i in range(config.n_prelude)] + [f"core.{i}" for i in range(config.n_core)]
             + [f"coda.{i}" for i in range(config.n_coda)])
    shut = [p for p in gated if not _gate_open(state, p)]
    if shut:
        problems.append(f"skip gates that are not fully open ({', '.join(shut[:4])}{'...' if len(shut) > 4 else ''})")
    if problems and not force:
        raise ValueError("this V3-2/V3-3 model is not a V3 in disguise: " + "; ".join(problems)
                         + ". A V3 has none of these, so converting would change what it computes "
                         "(pass force=True / --force to drop them anyway).")
    order = ([f"prelude.{i}" for i in range(config.n_prelude)]
             + [f"core.{i}" for _ in range(loops) for i in range(config.n_core)]
             + [f"coda.{i}" for i in range(config.n_coda)])
    out: dict[str, torch.Tensor] = {}
    for key in ("embed.weight", "norm_out.weight", "lm_head.weight"):
        if key in state:
            out[key] = state[key]
    for index, prefix in enumerate(order):
        lead = f"{prefix}.block."
        for key, tensor in state.items():
            if key.startswith(lead):
                # Each pass of the core gets its own copy: the V3 blocks are separate parameters.
                out[f"blocks.{index}.{key[len(lead):]}"] = tensor.clone() if prefix.startswith("core.") else tensor
    base = _base_fields(config)
    base.update(overrides)
    base.update(n_layers=len(order), arch=V3, name=str(overrides.get("name") or config.name))
    new = HyperNix0xV3Config.from_dict(base)
    notes = [f"unrolled: prelude {config.n_prelude} + core {config.n_core} x {loops} + coda {config.n_coda} "
             f"= {len(order)} blocks"]
    if problems:
        notes.append("dropped (not exact): " + "; ".join(problems))
    return Converted(new, out, not problems, notes)


def convert(config: HyperNix0xV3Config, state: dict[str, torch.Tensor], target: str, *,
            split: tuple[int, int, int] | None = None, loops: int = 1, kv: dict[str, Any] | None = None,
            force: bool = False, **overrides: Any) -> Converted:
    """*config* and *state* (native names) as the architecture *target* (``3.0``, ``3.2``, ``3.3``...).

    *split* is (prelude, core, coda) for a 3.0 source; *kv* sets V3-3's cache
    fields (``kv_bits``...); other keyword arguments override config fields.
    """
    source, target = _arch(config), target_arch(target)
    state = {k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k: v for k, v in state.items()}
    if getattr(config, "tie_embeddings", True):
        state.pop("lm_head.weight", None)
    kv = dict(kv or {})
    unknown = set(kv) - set(KV_FIELDS)
    if unknown:
        raise ValueError(f"kv takes {', '.join(KV_FIELDS)}; not {', '.join(sorted(unknown))}")
    if source == target and not kv and not overrides and split is None and loops == 1:
        return Converted(config, dict(state), True, ["already this architecture"])
    if source == V3:
        if target == V3:
            return Converted(HyperNix0xV3Config.from_dict({**config.to_dict(), **overrides}), dict(state), True, [])
        return _v3_to_looped(config, state, target, split, loops, kv, overrides)
    assert isinstance(config, HyperNix0xV32Config)
    if split is not None or loops != 1:
        raise ValueError("split and loops apply to a 3.0 source; a 3.2/3.3 model keeps its layout "
                         "(set n_loops= to change the passes)")
    if target == V3:
        return _looped_to_v3(config, state, force, overrides)
    # 3.2 <-> 3.3: the same tensors; only the config changes.
    fields = config.to_dict()
    if target == V32:
        for name in KV_FIELDS:
            fields.pop(name, None)
    else:
        fields.update(kv)
    fields.update(overrides)
    fields["arch"] = target
    new = config_from_dict(fields)
    notes = ["same tensors; " + ("cache settings added" if target == V33 else "cache settings dropped")]
    if target == V33 and float(getattr(new, "kv_bits", 0)):
        notes.append(f"decoding through the {new.kv_bits:g}-bit cache is approximate; "
                     "the full forward pass is exact (kv_bits=0 makes the cache lossless too)")
    return Converted(new, dict(state), True, notes)


# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------

def _load_folder(folder: Path) -> tuple[HyperNix0xV3Config, dict[str, torch.Tensor]]:
    from safetensors.torch import load_file

    try:
        data = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{folder} has no readable config.json") from exc
    from .hnx0xv3_2 import is_v3_family

    if not is_v3_family(data):
        raise ValueError(f"{folder} is not a HyperNix0xV3-family model (arch {data.get('arch')!r})")
    weights = folder / "model.safetensors"
    if not weights.is_file():
        raise ValueError(f"{folder} has no model.safetensors")
    return config_from_dict(data), load_file(str(weights), device="cpu")


def _build(config: HyperNix0xV3Config, state: dict[str, torch.Tensor]) -> torch.nn.Module:
    model = model_for(config)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not (config.tie_embeddings and k == "lm_head.weight")]
    if missing or unexpected:
        raise ValueError(f"converted weights do not fit the new model: missing {missing[:5]}, "
                         f"unexpected {unexpected[:5]}")
    model.tie_weights()  # type: ignore[operator]
    return model.eval()


@torch.no_grad()
def check(source: tuple[HyperNix0xV3Config, dict[str, torch.Tensor]],
          converted: Converted, *, length: int | None = None, seed: int = 0) -> dict[str, float]:
    """Run both models on the same random tokens: the largest logit difference and top-1 agreement."""
    before, after = _build(*source), _build(converted.config, converted.state)
    cfg = source[0]
    n = int(length or min(cfg.max_seq_len, 2 * int(getattr(cfg, "window", 128)) + 7))
    ids = torch.randint(0, int(cfg.vocab_size), (1, n), generator=torch.Generator().manual_seed(seed))
    a, b = before(ids).float(), after(ids).float()
    return {"tokens": float(n), "max_abs_diff": float((a - b).abs().max()),
            "logit_scale": float(a.abs().max()), "top1_agreement": float((a.argmax(-1) == b.argmax(-1)).float().mean())}


def convert_folder(src: str | Path, dst: str | Path, target: str, *, split: tuple[int, int, int] | None = None,
                   loops: int = 1, kv: dict[str, Any] | None = None, force: bool = False, verify: bool = False,
                   **overrides: Any) -> dict[str, Any]:
    """Convert the model folder *src* into *dst*: config, weights and tokenizer files."""
    from safetensors.torch import save_file

    src, dst = Path(src), Path(dst)
    if src.resolve() == dst.resolve():
        raise ValueError("write the converted model to a new folder")
    config, state = _load_folder(src)
    result = convert(config, state, target, split=split, loops=loops, kv=kv, force=force, **overrides)
    dst.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.contiguous() for k, v in result.state.items()}
    if result.config.tie_embeddings:
        tensors.pop("lm_head.weight", None)
    save_file(tensors, str(dst / "model.safetensors"), metadata={"format": "pt"})
    (dst / "config.json").write_text(json.dumps(result.config.to_dict(), indent=2) + "\n", encoding="utf-8")
    for name in SIDE_FILES:
        if (src / name).is_file():
            shutil.copy2(src / name, dst / name)
    if (src / "tokenizer").is_dir():
        shutil.copytree(src / "tokenizer", dst / "tokenizer", dirs_exist_ok=True)
    report: dict[str, Any] = {"from": _arch(config), "to": result.config.arch, "exact": result.exact,
                              "notes": result.notes, "out": str(dst)}
    if verify:
        report["check"] = check((config, state), result)
    return report


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(prog="hnx-v3convert", description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("src", help="a HyperNix0xV3 / V3-2 / V3-3 model folder")
    parser.add_argument("dst", help="the new folder")
    parser.add_argument("--to", required=True, help="3.0 (v3), 3.2 (v3-2) or 3.3 (v3-3)")
    parser.add_argument("--split", help="prelude,core,coda for a 3.0 source (default 1,N-2,1)")
    parser.add_argument("--loops", type=int, default=1, help="core passes from a 3.0 source (above 1 is not exact)")
    parser.add_argument("--kv-bits", type=float, default=None, help="V3-3 cache bits (0 lossless; default 3)")
    parser.add_argument("--kv-recent", type=int, default=None, help="V3-3: newest tokens kept exactly")
    parser.add_argument("--name", default=None, help="the converted model's name")
    parser.add_argument("--force", action="store_true", help="3.2/3.3 -> 3.0: drop what a V3 cannot hold")
    parser.add_argument("--check", action="store_true", help="compare the two models' logits after converting")
    args = parser.parse_args(argv)
    kv = {k: v for k, v in (("kv_bits", args.kv_bits), ("kv_recent", args.kv_recent)) if v is not None}
    split = None
    if args.split:
        try:
            split = tuple(int(x) for x in args.split.split(","))
        except ValueError:
            parser.error("--split is three integers: prelude,core,coda")
    overrides = {"name": args.name} if args.name else {}
    try:
        report = convert_folder(args.src, args.dst, args.to, split=split, loops=args.loops,  # type: ignore[arg-type]
                                kv=kv, force=args.force, verify=args.check, **overrides)
    except ValueError as exc:
        print(f"hnx-v3convert: {exc}", file=sys.stderr)
        return 2
    print(f"✓ {report['from']} -> {report['to']}: {report['out']}" + ("" if report["exact"] else "  (NOT exact)"))
    for note in report["notes"]:
        print(f"  {note}")
    if "check" in report:
        c = report["check"]
        print(f"  check on {int(c['tokens'])} tokens: max |Δlogit| {c['max_abs_diff']:.3g} "
              f"(logits up to {c['logit_scale']:.3g}), top-1 agreement {c['top1_agreement']:.1%}")
    return 0


def cli_main() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    cli_main()
