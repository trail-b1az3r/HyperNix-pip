"""``hnx cuda-cc61`` — build CUDA 13.x back up to compute capability 6.1.

    hnx cuda-cc61 status                     what is installed and what a build would do
    hnx cuda-cc61 build                      clone + modify into a staging directory
    hnx cuda-cc61 install                    show the commands that replace the system CUDA
    hnx cuda-cc61 install --yes              ...and run them (pacman asks before replacing)
    hnx cuda-cc61 restore --yes              put the original package back
    hnx cuda-cc61 route -- -arch=sm_61 x.cu  which compiler the router would pick

``build`` writes only into the staging directory (``~/.cache/hypernix/cuda-cc61/<version>``
unless ``--stage`` says otherwise). Only ``install --yes`` and ``restore --yes``
change the system, and they do it through the scripts ``build`` wrote, which
can be read first. Exit codes: 0 fine, 1 failed, 2 blocked (the plan names why),
3 nothing to do.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from . import cuda_cc61 as cc

__all__ = ["main", "cli_main"]


def _print_plan(plan: cc.Plan) -> None:
    s, leg = plan.system, plan.legacy
    print(f"status:   {plan.status}")
    print(f"system:   {'CUDA ' + s.version_str + ' at ' + str(s.root) if s else 'none found'}")
    if plan.owner.manager != "none":
        print(f"package:  {plan.owner.name} {plan.owner.version} ({plan.owner.manager})")
    print(f"sm_61 by: {'CUDA ' + leg.version_str + ' at ' + str(leg.root) if leg else 'none found'}")
    gpu = f"{plan.native_arch // 10}.{plan.native_arch % 10}" if plan.native_arch else "unknown"
    print(f"GPU:      compute {gpu}, driver {plan.driver or 'unknown'}")
    for p in plan.problems:
        print(f"problem:  {p}")
    for w in plan.warnings:
        print(f"warning:  {w}")
    for a in plan.actions:
        print(f"  - {a}")


def _exit_for(plan: cc.Plan) -> int:
    return {"ready": 0, "blocked": 2, "not-needed": 3, "installed": 3}.get(plan.status, 1)


def _stage_for(args: argparse.Namespace, plan: cc.Plan) -> Path:
    if args.stage:
        return Path(args.stage).expanduser()
    if plan.system is None:
        raise SystemExit("no CUDA toolkit found; pass --stage")
    return cc.default_stage_dir(plan.system)


def _run_script(path: Path, yes: bool, as_json: bool) -> int:
    if not path.is_file():
        print(f"{path} does not exist; run 'hnx cuda-cc61 build' first", file=sys.stderr)
        return 1
    text = path.read_text(encoding="utf-8")
    if not yes:
        if as_json:
            print(json.dumps({"script": str(path), "commands": text, "ran": False}))
        else:
            print(f"# {path} (run again with --yes to execute it)")
            print(text, end="")
        return 0
    print(f"running {path}", file=sys.stderr)
    return subprocess.call(["sh", str(path)])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="hnx cuda-cc61",
        description="Clone the system CUDA 13.x, route sm_61 builds to a 12.x toolkit, and swap it in.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 2)[-1] if __doc__ else None,
    )
    sub = p.add_subparsers(dest="action", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--legacy-root", help="the CUDA 12.x toolkit to build sm_61 with (default: search /opt/cuda-12*, /usr/local/cuda-12*)")
        sp.add_argument("--system-root", help="the CUDA 13.x toolkit to clone (default: CUDA_HOME, nvcc on PATH, /opt/cuda)")
        sp.add_argument("--stage", help="staging directory (default: ~/.cache/hypernix/cuda-cc61/<version>)")
        sp.add_argument("--json", action="store_true", help="machine-readable output")

    common(sub.add_parser("status", help="what is installed and what a build would do"))
    b = sub.add_parser("build", help="clone and modify into the staging directory")
    common(b)
    b.add_argument("--embed-legacy", action="store_true",
                   help="copy the 12.x toolkit into the clone (for one that no package owns)")
    for name, helptext in (("install", "replace the system CUDA with the clone"),
                           ("restore", "put the original CUDA back")):
        sp = sub.add_parser(name, help=helptext)
        common(sp)
        sp.add_argument("--yes", action="store_true", help="run the commands instead of printing them")
    r = sub.add_parser("route", help="which compiler the router would pick for an nvcc command line")
    r.add_argument("--native-arch", type=int, default=None, help="this GPU as a number, e.g. 61")
    r.add_argument("nvcc_args", nargs=argparse.REMAINDER)

    args = p.parse_args(argv)

    if args.action == "route":
        nvcc_args = [a for a in args.nvcc_args if a != "--"] if args.nvcc_args[:1] == ["--"] else args.nvcc_args
        native = args.native_arch if args.native_arch is not None else cc.detect_native_arch()
        print(cc.route_args(nvcc_args, dict(os.environ), native))
        return 0

    plan, legacy_owner = cc.gather(legacy_root=args.legacy_root, system_root=args.system_root)

    if args.action == "status":
        if args.json:
            print(json.dumps(plan.to_dict(), indent=2))
        else:
            _print_plan(plan)
        return _exit_for(plan)

    if args.action == "build":
        if not plan.ok:
            if args.json:
                print(json.dumps(plan.to_dict(), indent=2))
            else:
                _print_plan(plan)
            return _exit_for(plan)
        stage = _stage_for(args, plan)
        print(f"cloning CUDA {plan.system.version_str} into {stage} ...", file=sys.stderr)
        result = cc.build_clone(plan, stage, embed_legacy=args.embed_legacy, legacy_owner=legacy_owner)
        if args.json:
            print(json.dumps({"plan": plan.to_dict(), "build": result.to_dict()}, indent=2))
        else:
            print(f"built {result.clone_root} ({result.copied_files} entries copied)")
            print(f"router: {result.wrapper}")
            if result.pkgbuild:
                print(f"package recipe: {result.pkgbuild}")
            print(f"next: hnx cuda-cc61 install   (shows {result.install_script}; --yes runs it)")
        return 0

    # install / restore read the scripts build wrote, whatever the system looks like now.
    if args.stage:
        stage = Path(args.stage).expanduser()
    elif plan.system is not None:
        manifest = plan.system.root / cc.MANIFEST_NAME
        version = plan.system.version_str
        if manifest.is_file():
            try:
                version = json.loads(manifest.read_text())["system"]["version"]
            except (OSError, ValueError, KeyError):
                pass
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        stage = base / "hypernix" / "cuda-cc61" / (version or "unknown")
    else:
        print("no CUDA toolkit found; pass --stage", file=sys.stderr)
        return 1
    script = stage / ("install.sh" if args.action == "install" else "restore.sh")
    return _run_script(script, args.yes, args.json)


def cli_main() -> None:
    sys.exit(main())


if __name__ == "__main__":  # pragma: no cover
    cli_main()
