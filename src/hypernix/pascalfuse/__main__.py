"""python -m hypernix.pascalfuse build | status | verify | remove"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    from . import kernels

    parser = argparse.ArgumentParser(prog="python -m hypernix.pascalfuse", description=kernels.__doc__.splitlines()[0])
    parser.add_argument("command", choices=["build", "status", "verify", "remove"])
    parser.add_argument("--force", action="store_true", help="build again even if this GPU has a build")
    args = parser.parse_args(argv)
    if args.command == "build":
        manifest = kernels.build(force=args.force)
        for name, r in sorted(manifest["verification"].items()):
            mark = "✓" if r.get("ok") else "✗"
            print(f"{mark} {name}: error {r.get('error')} {r.get('note', '')}".rstrip())
        return 0 if all(r.get("ok") for r in manifest["verification"].values()) else 1
    if args.command == "verify":
        results = kernels.verify()
        print(json.dumps(results, indent=2))
        return 0 if all(r.get("ok") for r in results.values()) else 1
    if args.command == "remove":
        return kernels.remove()
    print(json.dumps(kernels.status(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
