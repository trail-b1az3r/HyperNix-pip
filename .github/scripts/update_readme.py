#!/usr/bin/env python3
"""Update only the PyPI version badge inside the README header.

The rest of the marked header is maintained in README.md. In particular,
license badges and other manually maintained links must never be regenerated
from this script.
"""
import re
import sys
from pathlib import Path
from urllib.parse import quote

import requests

README = Path("README.md")
MARKER_START = "<!-- README_HEADER_START -->"
MARKER_END = "<!-- README_HEADER_END -->"


def get_pypi_version(package="hypernix"):
    try:
        response = requests.get(
            f"https://pypi.org/pypi/{package}/json", timeout=10
        )
        response.raise_for_status()
        version = response.json().get("info", {}).get("version")
        return version if isinstance(version, str) and version else None
    except (requests.RequestException, ValueError, TypeError):
        return None


def update_pypi_badge(readme_text, version):
    """Replace the version in the existing PyPI badge, leaving all else intact."""
    if readme_text.count(MARKER_START) != 1 or readme_text.count(MARKER_END) != 1:
        raise ValueError("README must contain exactly one pair of header markers")

    start = readme_text.index(MARKER_START)
    end = readme_text.index(MARKER_END, start)
    if end < start:
        raise ValueError("README header markers are out of order")

    header = readme_text[start:end + len(MARKER_END)]
    image_tags = re.findall(r"<img\b[^>]*>", header, flags=re.IGNORECASE)
    pypi_tags = [
        tag for tag in image_tags
        if re.search(r'\balt=["\']PyPI["\']', tag, flags=re.IGNORECASE)
    ]
    if len(pypi_tags) != 1:
        raise ValueError(
            f"Expected exactly one PyPI badge inside README header; found {len(pypi_tags)}"
        )

    old_tag = pypi_tags[0]
    src_match = re.search(r'\bsrc=(["\'])(.*?)\1', old_tag, flags=re.IGNORECASE)
    if not src_match or not src_match.group(2).startswith(
        "https://img.shields.io/badge/PyPI-v"
    ):
        raise ValueError("PyPI badge does not have the expected shields.io URL")

    badge_url = src_match.group(2)
    prefix = "https://img.shields.io/badge/PyPI-v"
    suffix = badge_url[len(prefix):].split("?", 1)
    query = "?" + suffix[1] if len(suffix) == 2 else ""
    new_url = prefix + quote(version, safe=".-") + query
    new_tag = (
        old_tag[:src_match.start(2)]
        + new_url
        + old_tag[src_match.end(2):]
    )
    new_header = header.replace(old_tag, new_tag, 1)
    return readme_text[:start] + new_header + readme_text[end + len(MARKER_END):]


def main():
    version = get_pypi_version()
    if version is None:
        print("PyPI version lookup failed; README was not changed.")
        return 0

    if not README.is_file():
        print("README.md was not found; refusing to create or prepend a header.", file=sys.stderr)
        return 1

    original = README.read_text(encoding="utf-8")
    try:
        updated = update_pypi_badge(original, version)
    except ValueError as exc:
        print(f"README header validation failed: {exc}", file=sys.stderr)
        return 1

    if updated == original:
        print(f"PyPI badge is already current ({version}); no changes.")
        return 0

    README.write_text(updated, encoding="utf-8")
    print(f"Updated PyPI badge to {version}; all other header content was preserved.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
