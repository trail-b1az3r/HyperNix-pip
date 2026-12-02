"""hypernix.benchie.cli — ``benchie`` and ``hnx benchie``.

    benchie                                  # the TUI
    benchie list
    benchie info rsostbtest-pro
    benchie run gsm8k --url http://localhost:8000 --model my-model --limit 100
    benchie run mmlu --gguf ./model.gguf
    benchie run hf:owner/dataset --question q --answer a --type exact --split test ...
    benchie runs
    benchie show RUN [--items]
    benchie leaderboard ww2bench
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

__all__ = ["main", "APP_DIR"]

APP_DIR = Path(__file__).resolve().parent / "benchie_app"

INSTALL_BUN_HINT = (
    "The Benchie TUI runs on Bun (OpenTUI's renderer needs it).\n"
    "  Install it:   curl -fsSL https://bun.sh/install | bash\n"
    "  or point HYPED_PRO_BUN at an existing bun binary.\n"
    "Every Benchie command also works without it: run `benchie --help`."
)


def _tui(argv: list[str]) -> int:
    from hypernix.interfaces.hyped_pro_otui import LaunchError, command_for, find_bun, prepare_app

    debug = bool(os.environ.get("BENCHIE_DEBUG"))
    try:
        bun = find_bun(debug=debug)
    except LaunchError as exc:
        print(INSTALL_BUN_HINT if "or later" not in str(exc) else str(exc).replace("hyped-pro", "benchie"),
              file=sys.stderr)
        return exc.exit_code
    try:
        app = prepare_app(APP_DIR, bun=bun, debug=debug, name="benchie", fallback="benchie list")
    except LaunchError as exc:
        print(str(exc), file=sys.stderr)
        return exc.exit_code
    env = os.environ.copy()
    env["BENCHIE_PYTHON"] = sys.executable
    # This package's own Bun app, as an argv list with no shell.
    # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-tainted-env-args.dangerous-subprocess-use-tainted-env-args
    return subprocess.call(command_for(bun, app, argv), env=env)


def _model_spec(args: argparse.Namespace, prefix: str = "") -> dict[str, Any] | None:
    url, model = getattr(args, f"{prefix}url"), getattr(args, f"{prefix}model")
    gguf = getattr(args, f"{prefix}gguf", None)
    common = {"max_tokens": args.max_tokens, "temperature": args.temperature}
    if gguf:
        return {"backend": "strife", "path": gguf, "gpu_layers": args.gpu_layers, **common}
    if url or model:
        return {"backend": "openai", "url": url, "model": model,
                "key_env": getattr(args, f"{prefix}key_env"), **common}
    return None


def _print_summary(record: dict[str, Any]) -> None:
    s = record.get("summary") or {}
    acc = s.get("accuracy")
    print(f"\n{record['benchmark']['name']} on {record['model'].get('model')}: "
          + (f"{100 * acc:.1f}% ({s['correct']}/{s['scored']}), 95% CI "
             f"{100 * s['ci95'][0]:.1f}-{100 * s['ci95'][1]:.1f}%" if acc is not None else "nothing scored"))
    if s.get("traps"):
        print(f"  trap answers: {s['traps']}")
    if s.get("errors"):
        print(f"  model errors (counted wrong): {s['errors']}")
    if s.get("judged"):
        print(f"  graded by the judge: {s['judged']}")
    for reason, n in (s.get("skipped_reasons") or {}).items():
        print(f"  skipped {n}: {reason}")
    print(f"  run: {record['id']}  ({record.get('status')})")


def _run(args: argparse.Namespace) -> int:
    from . import registry, runner
    from .models import open_model

    if args.benchmark.startswith("hf:"):
        if not args.question or not args.answer:
            print("benchie run hf:...: needs --question and --answer", file=sys.stderr)
            return 2
        bench = registry.custom(args.benchmark[3:], config=args.config, split=args.split or "test",
                                question=args.question, answer=args.answer, choices=args.choices,
                                kind=args.type)
    else:
        bench = registry.get(args.benchmark)
    spec = _model_spec(args)
    if spec is None:
        print("benchie run: name a model: --url URL --model NAME, or --gguf FILE", file=sys.stderr)
        return 2
    model = open_model(spec)
    judge_spec = _model_spec(args, "judge_") if args.judge_url or args.judge_model else None
    judge = open_model(judge_spec) if judge_spec else None

    def events(e: dict[str, Any]) -> None:
        if args.events:
            print(json.dumps(e, default=str), flush=True)
        elif e["event"] == "item" and not e["skipped"] and e["scored"] % 10 == 0:
            print(f"  {e['scored']} scored, {100 * (e['accuracy'] or 0):.1f}%", file=sys.stderr)

    record = runner.run(bench, model, limit=args.limit, judge=judge, resume=args.resume,
                        refresh=args.refresh, events=events)
    if not args.events:
        _print_summary(record)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] == "tui":
        return _tui(argv[1:])
    parser = argparse.ArgumentParser(prog="benchie", description="Bench a model on any benchmark.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list", help="the benchmarks Benchie knows")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("info", help="one benchmark, and this machine's results on it")
    p.add_argument("benchmark")
    p = sub.add_parser("run", help="run a benchmark on a model")
    p.add_argument("benchmark", help="an id from `benchie list`, or hf:OWNER/NAME, or a local file as hf:path")
    p.add_argument("--url", help="OpenAI-compatible base URL (T1, LM Studio, llama.cpp, ...)")
    p.add_argument("--model", help="the model name the endpoint serves")
    p.add_argument("--key-env", default="BENCHIE_API_KEY", help="environment variable holding the key")
    p.add_argument("--gguf", help="run a local GGUF file with Strife instead")
    p.add_argument("--gpu-layers", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--limit", type=int, default=None, help="only the first N items")
    p.add_argument("--resume", default=None, help="a run id to carry on")
    p.add_argument("--refresh", action="store_true", help="fetch the rows again")
    p.add_argument("--judge-url")
    p.add_argument("--judge-model")
    p.add_argument("--judge-key-env", default="BENCHIE_JUDGE_KEY")
    p.add_argument("--judge-gguf", default=None)
    p.add_argument("--events", action="store_true", help="print progress as JSON lines")
    for flag in ("question", "answer", "choices", "config", "split"):
        p.add_argument(f"--{flag}")
    p.add_argument("--type", default="exact", choices=["exact", "numeric", "mc"])
    sub.add_parser("runs", help="runs on this machine").add_argument("--json", action="store_true")
    p = sub.add_parser("show", help="one run")
    p.add_argument("run")
    p.add_argument("--items", action="store_true")
    p = sub.add_parser("leaderboard", help="a benchmark's published and local leaderboards")
    p.add_argument("benchmark")
    p.add_argument("--local", action="store_true", help="only this machine's runs")
    args = parser.parse_args(argv)

    from . import leaderboards, registry, runner
    from .data import DataError

    try:
        if args.cmd == "list":
            benches = list(registry.BENCHMARKS.values())
            if args.json:
                print(json.dumps([b.as_dict() for b in benches], indent=2))
            else:
                for b in benches:
                    print(f"{b.icon} {b.id:16s} {b.kind:11s} {b.name} — {b.summary}"
                          + (" [gated]" if b.gated else ""))
            return 0
        if args.cmd == "info":
            b = registry.get(args.benchmark)
            print(f"{b.icon} {b.name} ({b.id}) by {b.author}: {b.kind}\n{b.summary}")
            for label, value in (("dataset", b.dataset and f"{b.dataset} [{b.config}/{b.split}]"),
                                 ("rows", b.rows), ("license", b.license), ("page", b.homepage),
                                 ("note", b.note)):
                if value:
                    print(f"  {label}: {value}")
            return 0
        if args.cmd == "run":
            return _run(args)
        if args.cmd == "runs":
            runs = runner.list_runs()
            if args.json:
                print(json.dumps(runs, indent=2))
            for r in runs if not args.json else []:
                s = r.get("summary") or {}
                acc = s.get("accuracy")
                print(f"{r['id']}  {r['benchmark']:16s} {str(r['model'])[:28]:28s} {r['status']:9s} "
                      + (f"{100 * acc:5.1f}% of {s['scored']}" if acc is not None else ""))
            return 0
        if args.cmd == "show":
            record = runner.load_run(args.run, with_items=args.items)
            print(json.dumps(record, indent=2, default=str))
            return 0
        if args.cmd == "leaderboard":
            b = registry.get(args.benchmark)
            if b.leaderboard and not args.local:
                board = leaderboards.fetch(b)
                print(f"{b.name}, published ({board['page']}):")
                for i, row in enumerate(board["rows"], 1):
                    print(f"  {i:3d}. {row['score']:.4f}  {row['model']}")
            local = runner.local_leaderboard(b.id)
            print(f"{b.name}, this machine:" if local else f"{b.name}: no runs on this machine yet")
            for i, row in enumerate(local, 1):
                print(f"  {i:3d}. {100 * row['accuracy']:5.1f}%  {row['model']}  (n={row['scored']}, {row['run']})")
            return 0
    except (ValueError, DataError) as exc:
        print(f"benchie: {exc}", file=sys.stderr)
        return 2
    return 0


def cli_main(argv: list[str]) -> int:
    return main(argv)


if __name__ == "__main__":
    sys.exit(main())
