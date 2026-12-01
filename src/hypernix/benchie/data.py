"""hypernix.benchie.data — rows from the Hugging Face Hub or a local file.

Hub datasets come through the Hub's dataset-viewer API
(``datasets-server.huggingface.co/rows``), 100 rows a request, with the
standard library alone; gated datasets need a token (``HF_TOKEN``, or the one
``huggingface-cli login`` saved) and the dataset's terms accepted on its page.
Fetched rows are cached under ``~/.hypernix/benchie/data`` so a second run
reads them from disk. Local ``.jsonl``, ``.json`` (a list) and ``.csv`` files
are read directly.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

__all__ = ["DataError", "hf_token", "rows", "fetch_json", "cache_dir"]

API = os.environ.get("HNX_BENCHIE_ROWS_API", "https://datasets-server.huggingface.co/rows")
PAGE = 100
USER_AGENT = "hypernix-benchie"


class DataError(RuntimeError):
    """The rows could not be read; the message says why and what to do."""


def cache_dir() -> Path:
    return Path(os.path.expanduser("~")) / ".hypernix" / "benchie" / "data"


def hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token
    try:
        from huggingface_hub import get_token

        return get_token()
    except Exception:  # noqa: BLE001 - no hub client or no saved token
        return None


def fetch_json(url: str, *, token: str | None = None, timeout: float = 60.0) -> Any:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - https only
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = json.loads(exc.read().decode("utf-8")).get("error", "")
        except Exception:  # noqa: BLE001
            pass
        if exc.code in (401, 403):
            raise DataError(f"the Hub refused access ({exc.code}){': ' + detail if detail else ''}. "
                            "For a gated dataset accept its terms on the dataset page and set "
                            "HF_TOKEN (or run `huggingface-cli login`).") from exc
        raise DataError(f"HTTP {exc.code} from {url.split('?')[0]}"
                        f"{': ' + detail if detail else ''}") from exc
    except urllib.error.URLError as exc:
        raise DataError(f"could not reach {urllib.parse.urlsplit(url).netloc}: {exc.reason}") from exc


def _cache_path(dataset: str, config: str | None, split: str) -> Path:
    # The endpoint is part of the key: rows from another API (a mirror, a
    # test server) are never served as the Hub's.
    key = hashlib.sha256(f"{API}|{dataset}|{config}|{split}".encode()).hexdigest()[:12]
    safe = dataset.replace("/", "__")
    return cache_dir() / f"{safe}-{config or 'default'}-{split}-{key}.jsonl"


def _hub_rows(dataset: str, config: str | None, split: str, limit: int | None,
              refresh: bool) -> Iterator[dict[str, Any]]:
    path = _cache_path(dataset, config, split)
    if path.exists() and not refresh:
        with open(path, encoding="utf-8") as handle:
            for n, line in enumerate(handle):
                if limit is not None and n >= limit:
                    return
                yield json.loads(line)
        return
    token = hf_token()
    fetched: list[dict[str, Any]] = []
    offset, total = 0, None
    while total is None or offset < total:
        want = PAGE if limit is None else min(PAGE, limit - offset)
        if want <= 0:
            break
        query = urllib.parse.urlencode({"dataset": dataset, "config": config or "default",
                                        "split": split, "offset": offset, "length": want})
        page = fetch_json(f"{API}?{query}", token=token)
        total = int(page.get("num_rows_total", 0))
        chunk = [r["row"] for r in page.get("rows", [])]
        if not chunk:
            break
        for row in chunk:
            fetched.append(row)
            yield row
        offset += len(chunk)
    if limit is None or (total is not None and len(fetched) >= total):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        with open(tmp, "w", encoding="utf-8") as handle:
            for row in fetched:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp.replace(path)


def _local_rows(path: Path, limit: int | None) -> Iterator[dict[str, Any]]:
    if not path.exists():
        raise DataError(f"{path} does not exist")
    suffix = path.suffix.lower()
    count = 0
    if suffix == ".jsonl":
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    if limit is not None and count >= limit:
                        return
                    count += 1
                    yield json.loads(line)
    elif suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("rows") or data.get("data") or []
        yield from (data if limit is None else data[:limit])
    elif suffix == ".csv":
        with open(path, encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if limit is not None and count >= limit:
                    return
                count += 1
                yield dict(row)
    else:
        raise DataError(f"{path}: Benchie reads .jsonl, .json and .csv files")


def rows(dataset: str, config: str | None = None, split: str = "test", *, limit: int | None = None,
         refresh: bool = False) -> Iterator[dict[str, Any]]:
    """Rows of a Hub dataset (``owner/name``) or a local file path."""
    local = Path(dataset).expanduser()
    if local.suffix.lower() in (".jsonl", ".json", ".csv") or local.exists():
        yield from _local_rows(local, limit)
        return
    yield from _hub_rows(dataset, config, split, limit, refresh)
