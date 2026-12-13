"""Tests for the canonical changelog format defined by wiki/Changelog-guide.md."""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CHANGELOG = ROOT / "wiki" / "Changelog.md"
GUIDE = ROOT / "wiki" / "Changelog-guide.md"
BROKEN = ROOT / "BROKEN.md"

CATEGORIES = (
    "Beta / Dev → Release Summary",
    "Breaking Changes",
    "Added",
    "Changed",
    "API Changes",
    "Architecture",
    "CLI and UX",
    "Performance",
    "Compatibility",
    "Security",
    "Fixed",
    "Dependencies and Packaging",
    "Data, Checkpoints, and Migrations",
    "Deprecated",
    "Removed",
    "Documentation",
    "Site Changes",
    "Tests",
    "Known Issues",
    "Temporary Workarounds",
    # Guide v2.2.1.
    "Caveats",
    "Notes",
)
CATEGORY_SET = set(CATEGORIES)
#: Guide v3: the sections of an entry for 0.73.2 or later, in order.
PLAIN_SECTIONS = (
    "Beta / Dev → Release Summary",
    "Features",
    "API",
    "Changes",
    "Performance",
    "Compatibility",
    "Security",
    "Fixes",
    "Packaging",
    "Data and Migrations",
    "Deprecated",
    "Removed",
    "Documentation",
    "Site",
    "Tests",
    "Known Issues",
    "Workarounds",
    "Caveats",
    "Notes",
)
SUMMARY = "Beta / Dev → Release Summary"
SYMBOLS = (
    "๋࣭⭑", "✨", "𖥔", "𖢥", "🐛", "🛡️", "🔁", "🔧", "⚡", "🔒", "⚠️",
    "🧪", "📚", "🛜", "🔌", "🔗", "❌", "✂️", "꩜", "❗", "🩹", "♻️", "📦", "🛈",
)


@pytest.fixture(scope="module")
def text() -> str:
    return CHANGELOG.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def guide() -> str:
    return GUIDE.read_text(encoding="utf-8")


def _entries(text: str) -> list[tuple[str, str]]:
    all_headings = list(re.finditer(r"^##\s+(.+?)\s*$", text, flags=re.M))
    entries: list[tuple[str, str]] = []
    for index, match in enumerate(all_headings):
        header = match.group(1).strip()
        if not re.match(r"^v?\d+\.\d+\.\d+", header):
            continue
        next_index = index + 1
        end = all_headings[next_index].start() if next_index < len(all_headings) else len(text)
        entries.append((header, text[match.end():end]))
    return entries


def _label(header: str) -> str:
    return header.split(" — ", 1)[0].strip().lstrip("v")


def uses_plain_format(label: str) -> bool:
    """Guide v3: 0.73.2 and every release after it, but not 0.73.2's own
    pre-releases, which were written in the symbol format."""
    match = re.match(r"^v?(\d+)\.(\d+)\.(\d+)(.*)$", label.strip())
    if not match:
        return False
    base = tuple(int(x) for x in match.groups()[:3])
    tail = re.sub(r"\.post\d+$", "", match.group(4))
    if base == (0, 73, 2):
        return not tail
    return base > (0, 73, 2)


def _legacy(entries):
    return [(h, b) for h, b in entries if not uses_plain_format(_label(h))]


def _plain(entries):
    return [(h, b) for h, b in entries if uses_plain_format(_label(h))]


def _release_kind(version: str) -> str:
    v = version.strip().lower().lstrip("v")
    base = re.match(r"^\d+\.\d+\.\d+", v)
    tail = v[base.end():] if base else v
    compact = re.sub(r"[._ -]+", "", tail)
    if re.search(r"(?:b\d+|beta\d*)$", compact):
        return "beta"
    if re.search(r"(?:a\d+|alpha\d*)$", compact):
        return "alpha"
    if re.search(r"(?:rc\d+|releasecandidate\d*)$", compact):
        return "rc"
    if re.search(r"(?:dev\d*|development)$", compact):
        return "dev"
    return "stable" if not tail.strip() else "other"


class TestGuideAgreement:
    def test_all_categories_are_present_in_the_guide(self, guide):
        missing = [category for category in CATEGORIES if f"`{category}`" not in guide]
        assert not missing, missing

    def test_summary_heading_is_documented(self, guide):
        assert f"### {SUMMARY}" in guide

    def test_every_guide_symbol_is_in_the_changelog_legend(self, text, guide):
        legend = text.split("## Legend", 1)[1].split("\n## ", 1)[0]
        missing = [symbol for symbol in SYMBOLS if symbol in guide and symbol not in legend]
        assert not missing, missing


class TestEveryReleaseEntry:
    def test_there_are_release_entries(self, text):
        assert _entries(text)

    def test_release_labels_are_unique(self, text):
        entries = _entries(text)
        labels = [header.split(" — ", 1)[0].strip() for header, _body in entries]
        assert len(labels) == len(set(labels)), "duplicate release headings remain"

    def test_all_level3_headings_are_canonical_categories(self, text):
        bad: list[str] = []
        for header, body in _legacy(_entries(text)):
            for heading in re.findall(r"^###\s+(.+)$", body, re.M):
                if heading.strip() not in CATEGORY_SET:
                    bad.append(f"{header}: {heading.strip()}")
        assert not bad, bad

    def test_no_category_is_empty(self, text):
        for header, body in _legacy(_entries(text)):
            blocks = re.split(r"^###\s+", body, flags=re.M)[1:]
            for block in blocks:
                name = block.splitlines()[0].strip()
                if name not in CATEGORY_SET:
                    continue
                content = "\n".join(block.splitlines()[1:]).strip()
                assert content, f"empty category: {header}: {name}"

    def test_category_order_follows_the_guide(self, text):
        positions = {name: index for index, name in enumerate(CATEGORIES)}
        errors: list[str] = []
        for header, body in _legacy(_entries(text)):
            used = [h.strip() for h in re.findall(r"^###\s+(.+)$", body, re.M)]
            indexes = [positions[x] for x in used]
            if indexes != sorted(indexes):
                errors.append(f"{header}: {used}")
        assert not errors, errors

    def test_every_top_level_change_line_has_a_symbol(self, text):
        bad: list[str] = []
        for header, body in _legacy(_entries(text)):
            current_category = None
            in_details = False
            for line in body.splitlines():
                # Guide v2.2.1: a major feature carries a <details> dropdown
                # with its expanded change list, which is not a change line.
                if line.strip().startswith("<details"):
                    in_details = True
                if in_details:
                    in_details = not line.strip().startswith("</details>")
                    continue
                if line.startswith("### "):
                    current_category = line[4:].strip()
                    continue
                if not current_category or line.startswith("#### "):
                    continue
                if current_category == SUMMARY and not line.startswith(("  ", "\t")):
                    continue
                if not line.strip():
                    continue
                if line.startswith(" ") or line.startswith("\t"):
                    continue
                if not any(line.startswith(symbol + " ") for symbol in SYMBOLS):
                    bad.append(f"{header} / {current_category}: {line[:100]}")
        assert not bad, bad[:50]

    def test_stable_releases_following_prereleases_have_a_summary(self, text):
        entries = _entries(text)
        problems: list[str] = []
        for index, (header, body) in enumerate(entries):
            label = header.split(" — ", 1)[0].strip().lstrip("v")
            if _release_kind(label) != "stable" or not re.match(r"^\d+\.\d+\.\d+$", label):
                continue
            prerelease_seen = False
            for older_header, _older_body in entries[index + 1:]:
                older_label = older_header.split(" — ", 1)[0].strip().lstrip("v")
                if not older_label.startswith(label):
                    continue
                if _release_kind(older_label) in {"alpha", "beta", "rc", "dev"}:
                    prerelease_seen = True
                    break
            if prerelease_seen and f"### {SUMMARY}" not in body:
                problems.append(header)
        assert not problems, problems


class TestPlainFormat:
    """Guide v3, for 0.73.2 and later: no symbols, BROKEN.md, three blank
    lines before every section."""

    def test_the_rule_starts_at_0_73_2(self):
        assert uses_plain_format("0.73.2")
        assert uses_plain_format("0.73.2.post1")
        assert uses_plain_format("0.73.3.dev1")
        assert uses_plain_format("0.74.0")
        assert not uses_plain_format("0.73.2.dev1")
        assert not uses_plain_format("0.73.1")
        assert not uses_plain_format("0.72.8")

    def test_the_guide_documents_it(self, guide):
        assert "## Format for 0.73.2 and later" in guide
        missing = [name for name in PLAIN_SECTIONS if f"`{name}`" not in guide]
        assert not missing, missing
        assert "BROKEN.md" in guide

    def test_there_are_plain_entries(self, text):
        assert _plain(_entries(text))

    def test_sections_are_known_and_in_order(self, text):
        positions = {name: index for index, name in enumerate(PLAIN_SECTIONS)}
        errors: list[str] = []
        for header, body in _plain(_entries(text)):
            used = [h.strip() for h in re.findall(r"^###\s+(.+)$", body, re.M)]
            unknown = [h for h in used if h not in positions]
            if unknown:
                errors.append(f"{header}: unknown {unknown}")
                continue
            indexes = [positions[x] for x in used]
            if indexes != sorted(indexes) or len(set(indexes)) != len(indexes):
                errors.append(f"{header}: {used}")
        assert not errors, errors

    def test_three_blank_lines_before_every_section(self, text):
        errors: list[str] = []
        for header, body in _plain(_entries(text)):
            lines = body.splitlines()
            for index, line in enumerate(lines):
                if not (line.startswith("### ") or line.startswith("<details")):
                    continue
                before = lines[max(0, index - 4):index]
                if len(before) < 4 or any(x.strip() for x in before[1:]) or not before[0].strip():
                    errors.append(f"{header}: {line}")
        assert not errors, errors

    def test_no_legend_symbols(self, text):
        bad: list[str] = []
        for header, body in _plain(_entries(text)):
            for line in body.splitlines():
                stripped = line.strip()
                if any(stripped.startswith(symbol) for symbol in SYMBOLS):
                    bad.append(f"{header}: {line[:80]}")
        assert not bad, bad

    def test_changes_are_bullets(self, text):
        bad: list[str] = []
        for header, body in _plain(_entries(text)):
            section = None
            in_details = False
            for line in body.splitlines():
                if line.strip().startswith("<details"):
                    in_details = True
                if in_details:
                    in_details = not line.strip().startswith("</details>")
                    continue
                if line.startswith("### "):
                    section = line[4:].strip()
                    continue
                if section in (None, SUMMARY) or not line.strip() or line[:1] in (" ", "\t"):
                    continue
                if not line.startswith("- "):
                    bad.append(f"{header} / {section}: {line[:80]}")
        assert not bad, bad

    def test_every_entry_says_what_broke(self, text):
        broken = BROKEN.read_text(encoding="utf-8")
        headings = set(re.findall(r"^##\s+(\S+)\s*$", broken, re.M))
        errors: list[str] = []
        for header, body in _plain(_entries(text)):
            line = next((x for x in body.splitlines() if x.startswith("Breaking changes:")), None)
            if line is None:
                errors.append(f"{header}: no 'Breaking changes:' line")
            elif line.strip() != "Breaking changes: none.":
                label = _label(header)
                anchor = label.replace(".", "")
                if f"BROKEN.md#{anchor})" not in line or label not in headings:
                    errors.append(f"{header}: {line}")
        assert not errors, errors

    def test_broken_md_only_lists_real_releases(self, text):
        broken = BROKEN.read_text(encoding="utf-8")
        labels = {_label(h) for h, _b in _entries(text)}
        listed = [x for x in re.findall(r"^##\s+(.+?)\s*$", broken, re.M) if re.match(r"^\d", x)]
        assert all(x in labels for x in listed), listed


class TestNewestEntry:
    @pytest.fixture
    def newest(self, text):
        entries = _entries(text)
        assert entries
        return entries[0]

    def test_newest_header_has_version_and_date(self, newest):
        header, _body = newest
        version = header.split(" — ", 1)[0].strip()
        if re.search(r"\.post\d+$", version):
            return  # a patch release; the next test holds its header
        assert re.match(r"^\d+\.\d+\.\d+[^—]* — \d{4}-\d{2}-\d{2}$", header), header

    def test_a_newest_patch_release_is_headed_as_the_guide_says(self, newest):
        """`## 0.72.7.post14 — patch 14 - headline change or fix`, per
        wiki/Changelog-guide.md's rule for patch releases posted on PyPI."""
        header, _body = newest
        version = header.split(" — ", 1)[0].strip()
        post = re.search(r"\.post(\d+)$", version)
        if post is None:
            return  # a dated release; the test above holds its header
        # A patch can follow a pre-release too (0.73.0a1.post1): PEP 440 allows it.
        patch = re.match(r"^\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?\.post\d+ — patch (\d+) - \S.*$",
                         header)
        assert patch, header
        assert int(patch.group(1)) == int(post.group(1)), header

    def test_newest_matches_package_version(self, newest):
        header, _body = newest
        package_version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
        entry_version = header.split(" — ", 1)[0].strip().lstrip("v")
        assert entry_version == package_version
