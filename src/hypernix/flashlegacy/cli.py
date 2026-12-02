"""hypernix.flashlegacy.cli — ``hnx flash``."""
from __future__ import annotations

import argparse
import json
import sys

__all__ = ["cli_main"]

_USAGE = """usage: hnx flash <command> [options]

Attention and Canon+RoPE kernels for Pascal GPUs (GTX 10-series), after
"Outrageously Fast Training on Volta" and FlashAttention-3, compiled on
this machine with NVRTC and used only once verified against PyTorch.

commands:
  status    whether the kernels are built, verified and in use here
  build     compile for this GPU, verify every kernel, record the result
  verify    re-run verification on the built kernels
  remove    delete every build
  bench     time the kernels against PyTorch's attention on this GPU
  train     pretrain the paper's decoder on packed documents

Run `hnx flash <command> --help` for a command's options."""


def _status(argv: list[str]) -> int:
    from . import kernels

    parser = argparse.ArgumentParser(prog="hnx flash status")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    st = kernels.status()
    if args.json:
        print(json.dumps(st, indent=2))
        return 0
    print(f"kernels: {'in use' if st.get('active') else 'not in use'}")
    if st.get("reason"):
        print(f"why: {st['reason']}")
    for key in ("device", "arch", "nvrtc", "built", "dir"):
        if st.get(key) is not None:
            print(f"{key}: {st[key]}")
    for name, r in sorted(st.get("verification", {}).items()):
        mark = "ok  " if r["ok"] else "FAIL"
        print(f"  {mark} {name:24s} error {r['error']:.2e} (allowed {r['tolerance']:.0e})"
              + (f"  {r['note']}" if r.get("note") else ""))
    return 0


def _build(argv: list[str], verify_only: bool = False) -> int:
    from . import kernels

    parser = argparse.ArgumentParser(prog="hnx flash verify" if verify_only else "hnx flash build")
    parser.add_argument("--device", type=int, default=None)
    if not verify_only:
        parser.add_argument("--force", action="store_true", help="rebuild even if built")
    args = parser.parse_args(argv)
    try:
        manifest = (kernels.verify(args.device) if verify_only
                    else kernels.build(args.device, force=args.force))
    except Exception as exc:  # noqa: BLE001 - say what stopped it
        print(f"hnx flash: {exc}", file=sys.stderr)
        return 2
    results = manifest.get("verification", {})
    good = sorted(n for n, r in results.items() if r["ok"])
    bad = sorted(n for n, r in results.items() if not r["ok"])
    print(f"{manifest.get('device')} (sm_{manifest.get('arch')}), NVRTC {manifest.get('nvrtc')}: "
          f"{len(good)} of {len(results)} kernels verified")
    for name in bad:
        r = results[name]
        print(f"  not used: {name}: error {r['error']:.2e} (allowed {r['tolerance']:.0e})"
              + (f"  {r['note']}" if r.get("note") else ""))
    return 0 if good else 1


def _remove(argv: list[str]) -> int:
    from . import kernels

    argparse.ArgumentParser(prog="hnx flash remove").parse_args(argv)
    print(f"removed {kernels.remove()} build(s)")
    return 0


def _bench(argv: list[str]) -> int:
    from .bench import main as bench_main

    return bench_main(argv)


def _train(argv: list[str]) -> int:
    from .train import main as train_main

    return train_main(argv)


def cli_main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(_USAGE)
        return 0
    command, rest = argv[0], argv[1:]
    handlers = {"status": _status, "build": _build, "remove": _remove, "bench": _bench,
                "train": _train, "verify": lambda a: _build(a, verify_only=True)}
    handler = handlers.get(command)
    if handler is None:
        print(f"hnx flash: unknown command {command!r}\n\n{_USAGE}", file=sys.stderr)
        return 2
    return handler(rest)
