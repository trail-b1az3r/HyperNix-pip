"""Hash completed SafeTensors weight artifacts for integrity verification.

The digest is over the exact bytes on disk (not decoded tensor values).
Directories and sharded snapshots are processed in stable relative-path
order. The JSON manifest is informational and must be distributed through
a trusted channel; a hash alone does not establish publisher identity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Iterable
from pathlib import Path

_ALGORITHMS = {"sha256": hashlib.sha256, "sha3-256": hashlib.sha3_256}


def _algorithm(name: str):
    try:
        return _ALGORITHMS[name.lower().replace("_", "-")]
    except KeyError as exc:
        raise ValueError("algorithm must be 'sha256' or 'sha3-256'") from exc


def hash_file(path: str | os.PathLike[str], *, algorithm: str = "sha256",
              chunk_size: int = 1024 * 1024) -> str:
    """Return the hex digest of a file, streaming in bounded memory."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    digest = _algorithm(algorithm)()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safetensors_files(path: str | os.PathLike[str]) -> list[Path]:
    """Resolve a single .safetensors file or all such files in a directory."""
    target = Path(path).expanduser()
    if target.is_file():
        if target.suffix != ".safetensors":
            raise ValueError(f"not a .safetensors file: {target}")
        return [target]
    if not target.is_dir():
        raise FileNotFoundError(target)
    files = sorted(p for p in target.rglob("*.safetensors") if p.is_file())
    if not files:
        raise FileNotFoundError(f"no .safetensors files found under {target}")
    return files


def hash_safetensors(path: str | os.PathLike[str], *, algorithm: str = "sha256",
                     chunk_size: int = 1024 * 1024) -> dict:
    """Hash a file or snapshot; returns per-file and aggregate digests.

    The aggregate is a deterministic digest over each relative POSIX path,
    a NUL separator, the file's raw digest bytes, and a newline. It detects
    missing, renamed, reordered-independent, and modified shard files.
    """
    files = safetensors_files(path)
    root = files[0].parent if len(files) == 1 and files[0] == Path(path).expanduser() else Path(path).expanduser()
    factory = _algorithm(algorithm)
    entries = []
    aggregate = factory()
    for file in files:
        relative = file.name if file == root else file.relative_to(root).as_posix()
        digest = hash_file(file, algorithm=algorithm, chunk_size=chunk_size)
        entries.append({"path": relative, "size_bytes": file.stat().st_size, "digest": digest})
        aggregate.update(relative.encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(bytes.fromhex(digest))
        aggregate.update(b"\n")
    return {
        "format": "hypernix-safetensors-hash-v1",
        "algorithm": algorithm.lower().replace("_", "-"),
        "files": entries,
        "file_count": len(entries),
        "total_bytes": sum(item["size_bytes"] for item in entries),
        "digest": aggregate.hexdigest(),
    }


def write_manifest(path: str | os.PathLike[str], output: str | os.PathLike[str],
                   *, algorithm: str = "sha256") -> dict:
    """Write a UTF-8 JSON integrity manifest next to a completed snapshot."""
    report = hash_safetensors(path, algorithm=algorithm)
    destination = Path(output).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, destination)
    return report


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hash completed SafeTensors weights.")
    parser.add_argument("path", help="a .safetensors file or snapshot directory")
    parser.add_argument("-a", "--algorithm", choices=sorted(_ALGORITHMS), default="sha256")
    parser.add_argument("-o", "--output", help="write a JSON manifest to this path")
    args = parser.parse_args(argv)
    try:
        report = hash_safetensors(args.path, algorithm=args.algorithm)
        if args.output:
            destination = Path(args.output).expanduser()
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + ".tmp")
            temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            os.replace(temporary, destination)
        print(json.dumps(report, indent=2))
        return 0
    except (OSError, ValueError) as exc:
        print(f"hypernix-weights-hash: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["hash_file", "safetensors_files", "hash_safetensors", "write_manifest", "main"]
