"""Export a language model for HyperLink's built-in ExecuTorch fine-tuning.

HyperLink for iOS links ExecuTorch (the Swift package) for two things:
running ``.pte`` language models exported with ExecuTorch's own LLM export
(its ``TextRunner``), and basic fine-tuning on the phone. This module makes
the file the second needs.

A *trainable* ``.pte`` has three methods, and keeps no weights of its own
between calls. The app holds the weights and passes them in, so it can save
them, resume from them and hand them back to the PC without any ExecuTorch
training extension (the prebuilt Swift package has none):

``init_params() -> (*params)``
    The starting weights, in the order the sidecar JSON lists them.
``forward(ids, *params) -> logits``
    ``ids`` is ``int64[1, seq_len]``; ``logits`` is ``float32[1, seq_len, vocab]``.
``train_step(ids, targets, lr, *params) -> (loss, *new_params)``
    One step of plain SGD on next-token cross-entropy: the joint forward and
    backward graph from ``torch.export``, with ``p - lr * grad`` folded in.

``write_tokens`` and ``tokenize_text`` make the training data the app reads:
token ids as little-endian ``int32``, one file per corpus. ``read_weights``
loads weights the app saved (raw little-endian ``float32``, in parameter
order) back into a ``state_dict``.

ExecuTorch (``pip install executorch``) is needed to export, not to import
this module. Only models ``torch.export`` can trace export; a model whose
control flow depends on the data (an MoE router's top-k, for instance)
may not.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

FORMAT = "hypernix-executorch-trainable/1"
METHODS = ("init_params", "forward", "train_step")


class ExportError(RuntimeError):
    """The model could not be exported as a trainable ``.pte``."""


def _logits(out: Any) -> Any:
    if isinstance(out, (tuple, list)):
        out = out[0]
    return getattr(out, "logits", out)


def _graph_caller(ep: Any, param_names: Sequence[str]) -> Any:
    """An ``nn.Module`` that runs *ep*'s graph with its parameters passed in.

    Parameters become call arguments; buffers and lifted constants stay
    inside as registered buffers, so a re-export embeds them once.
    """
    import torch
    from torch.export.graph_signature import InputKind

    gm = ep.graph_module
    specs = list(ep.graph_signature.input_specs)
    consts = dict(ep.constants)
    state = dict(ep.state_dict)

    class Caller(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.g = gm
            self.layout: list[tuple[str, Any]] = []
            for i, spec in enumerate(specs):
                if spec.kind == InputKind.PARAMETER:
                    self.layout.append(("param", param_names.index(spec.target)))
                elif spec.kind == InputKind.USER_INPUT:
                    self.layout.append(("user", None))
                else:
                    value = state.get(spec.target, consts.get(spec.target))
                    if value is None:
                        raise ExportError(f"no value for graph input {spec.target!r}")
                    name = f"c{i}"
                    self.register_buffer(name, torch.as_tensor(value).detach().clone(),
                                         persistent=False)
                    self.layout.append(("const", name))

        def call(self, params: Sequence[Any], users: Sequence[Any]) -> Any:
            args, u = [], iter(users)
            for kind, ref in self.layout:
                if kind == "param":
                    args.append(params[ref])
                elif kind == "user":
                    args.append(next(u))
                else:
                    args.append(getattr(self, ref))
            return self.g(*args)

    return Caller()


def _no_fixed_names(ep: Any) -> Any:
    """Rename lifted constants so a second export does not collide with them."""
    gm = ep.graph_module
    for node in gm.graph.nodes:
        if node.op == "get_attr":
            new = "hnx_" + str(node.target).replace(".", "_")
            setattr(gm, new, getattr(gm, str(node.target)))
            node.target = new
    gm.recompile()
    return ep


def export_trainable(
    model: Any,
    out: str | Path,
    *,
    seq_len: int,
    vocab_size: int | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    """Write ``<out>`` (a ``.pte``) and ``<out>.json`` for on-device fine-tuning.

    *model* maps ``int64[1, T]`` token ids to logits (a tensor, a tuple whose
    first item is the logits, or an object with ``.logits``). It is copied
    to float32 on the CPU; the original is left as it was. Returns the
    sidecar's contents.
    """
    import copy

    import torch
    import torch.nn.functional as F
    from torch.export import export
    from torch.export.experimental import _export_forward_backward

    try:
        from executorch.exir import to_edge
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ExportError("exporting needs ExecuTorch: pip install executorch") from exc

    if seq_len < 2:
        raise ExportError("seq_len must be at least 2")
    out = Path(out)
    lm = copy.deepcopy(model).to("cpu", torch.float32).eval()
    # Tied weights (an output head sharing the embedding) break the joint
    # export, so the copy gets its own tensor for each name. They train
    # separately on the phone; read_weights drops the second of each pair
    # again, so the result still loads into the tied model.
    untied: list[str] = []
    seen: dict[int, str] = {}
    for full, param in list(lm.named_parameters(remove_duplicate=False)):
        if id(param) in seen:
            owner, _, leaf = full.rpartition(".")
            mod = lm.get_submodule(owner) if owner else lm
            setattr(mod, leaf, torch.nn.Parameter(param.detach().clone()))
            untied.append(full)
        else:
            seen[id(param)] = full

    class Logits(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.m = lm

        def forward(self, ids: Any) -> Any:
            return _logits(self.m(ids))

    class Loss(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.m = lm

        def forward(self, ids: Any, targets: Any) -> Any:
            logits = _logits(self.m(ids))
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            # A parameter the forward pass never reads (a spare head, an
            # unused gate) has no gradient, and the joint export refuses
            # that. Touching one element of each, times zero, gives every
            # parameter a gradient (zero for the unused ones) for the cost
            # of one multiply each.
            for p in self.parameters():
                loss = loss + p.reshape(-1)[0] * 0.0
            return loss

    named = [(n, p) for n, p in Logits().named_parameters()]
    names = [n for n, _ in named]
    params = tuple(p.detach().clone() for _, p in named)
    ids = torch.zeros(1, seq_len, dtype=torch.long)
    targets = torch.zeros(1, seq_len, dtype=torch.long)
    lr = torch.tensor(1e-3, dtype=torch.float32)

    with torch.no_grad():
        probe = Logits()(ids)
    vocab = int(vocab_size or probe.shape[-1])

    # The math kernel for attention: the fused CPU kernel's backward is not
    # an operator ExecuTorch can run.
    from torch.nn.attention import SDPBackend, sdpa_kernel

    try:
        with sdpa_kernel(SDPBackend.MATH):
            forward_ep = _no_fixed_names(export(Logits(), (ids,), strict=False))
            joint = _no_fixed_names(
                _export_forward_backward(export(Loss(), (ids, targets), strict=False))
            )
    except Exception as exc:
        raise ExportError(f"torch.export could not trace this model: {exc}") from exc

    grads_for = [o.target for o in joint.graph_signature.output_specs
                 if o.kind.name == "GRADIENT_TO_PARAMETER"]
    joint_names = [n[2:] if n.startswith("m.") else n for n in grads_for]
    logit_names = [n[2:] if n.startswith("m.") else n for n in names]
    fwd_call = _graph_caller(forward_ep, names)
    joint_call = _graph_caller(joint, names)
    grad_index = {n: i for i, n in enumerate(joint_names)}

    class Forward(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c = fwd_call

        def forward(self, ids: Any, *ps: Any) -> Any:
            return self.c.call(ps, (ids,))[0]

    class TrainStep(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c = joint_call

        def forward(self, ids: Any, targets: Any, lr: Any, *ps: Any) -> Any:
            out = self.c.call(ps, (ids, targets))
            loss, grads = out[0], out[1:]
            new = []
            for n, p in zip(logit_names, ps, strict=True):
                i = grad_index.get(n)
                new.append(p if i is None else p - lr * grads[i])
            return (loss, *new)

    class InitParams(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            for i, p in enumerate(params):
                self.register_buffer(f"w{i}", p)

        def forward(self) -> Any:
            return tuple(b.clone() for b in self.buffers())

    try:
        program = to_edge({
            "init_params": export(InitParams(), (), strict=False),
            "forward": export(Forward(), (ids, *params), strict=False),
            "train_step": export(TrainStep(), (ids, targets, lr, *params), strict=False),
        }).to_executorch()
    except Exception as exc:
        raise ExportError(f"ExecuTorch could not lower this model: {exc}") from exc

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(program.buffer)
    meta: dict[str, Any] = {
        "format": FORMAT,
        "name": name or out.stem,
        "seq_len": seq_len,
        "vocab_size": vocab,
        "num_params": int(sum(p.numel() for p in params)),
        "params": [{"name": n, "shape": list(p.shape)} for n, p in zip(logit_names, params, strict=True)],
        "frozen": [n for n in logit_names if n not in grad_index],
        "untied": untied,
        "methods": {
            "init_params": "() -> (*params)",
            "forward": "(ids int64[1,seq_len], *params) -> logits float32[1,seq_len,vocab]",
            "train_step": "(ids, targets int64[1,seq_len], lr float32[], *params) -> (loss, *params)",
        },
        "weights_file": "raw little-endian float32, parameters in this order",
        "tokens_file": "raw little-endian int32 token ids",
    }
    sidecar(out).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def sidecar(pte: str | Path) -> Path:
    """The JSON that describes a trainable ``.pte``: ``model.pte`` → ``model.json``."""
    return Path(pte).with_suffix(".json")


def write_tokens(ids: Iterable[int], out: str | Path) -> int:
    """Write token ids as little-endian int32, the app's training data. Returns the count."""
    import array

    data = array.array("i", (int(i) for i in ids))
    if sys.byteorder != "little":  # pragma: no cover - every supported host is little-endian
        data.byteswap()
    Path(out).write_bytes(data.tobytes())
    return len(data)


def tokenize_text(text: str | Path, tokenizer: str | Path, out: str | Path) -> int:
    """Tokenize a UTF-8 file with a ``tokenizer.json`` and write it for the app."""
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ExportError("tokenizing needs the tokenizers package") from exc
    tok = Tokenizer.from_file(str(tokenizer))
    ids = tok.encode(Path(text).read_text(encoding="utf-8")).ids
    return write_tokens(ids, out)


def read_weights(meta: str | Path | dict[str, Any], weights: str | Path) -> dict[str, Any]:
    """Weights the app saved, as a ``state_dict`` keyed by parameter name."""
    import numpy as np
    import torch

    info = json.loads(Path(meta).read_text(encoding="utf-8")) if not isinstance(meta, dict) else meta
    if info.get("format") != FORMAT:
        raise ExportError(f"not a {FORMAT} sidecar")
    flat = np.fromfile(str(weights), dtype="<f4")
    sizes = [int(np.prod(p["shape"])) for p in info["params"]]
    if flat.size != sum(sizes):
        raise ExportError(f"{weights} holds {flat.size} floats; the model has {sum(sizes)}")
    state, at = {}, 0
    for p, n in zip(info["params"], sizes, strict=True):
        state[p["name"]] = torch.from_numpy(flat[at:at + n].copy()).reshape(p["shape"])
        at += n
    for name in info.get("untied", []):
        state.pop(name, None)
    return state


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m hypernix.hyperlink.executorch_export",
        description="Make files for HyperLink's on-device ExecuTorch fine-tuning.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("trainable", help="export a brewed model folder as a trainable .pte")
    e.add_argument("folder", help="a brewed model folder (config.json + model.safetensors)")
    e.add_argument("out", help="the .pte to write; its .json is written beside it")
    e.add_argument("--seq-len", type=int, default=64)
    t = sub.add_parser("tokens", help="tokenize a text file for training on the phone")
    t.add_argument("text")
    t.add_argument("tokenizer", help="the model's tokenizer.json")
    t.add_argument("out")
    args = parser.parse_args(argv)

    if args.cmd == "trainable":
        from ..training.brewer import Brewer

        brewer = Brewer.from_dir(args.folder)
        meta = export_trainable(brewer.model, args.out, seq_len=args.seq_len,
                                name=Path(args.folder).name)
        print(f"wrote {args.out} and {sidecar(args.out).name}: "
              f"{meta['num_params']:,} parameters, {meta['seq_len']} tokens per step")
    else:
        count = tokenize_text(args.text, args.tokenizer, args.out)
        print(f"wrote {args.out}: {count:,} tokens")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
