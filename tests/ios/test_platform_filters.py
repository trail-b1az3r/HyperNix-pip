"""XcodeGen's platformFilter is case-sensitive.

It takes ``iOS``, ``macOS`` or ``all``. Anything else, ``ios`` included,
is read as ``all`` without a word, which embedded the iPhone-only Live
Activity extension in the Mac Catalyst build and failed it with "Your
target is built for macOS but contains embedded content built for the
iOS platform (HyperLinkWidgets.appex)".
"""
from __future__ import annotations

import re
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2] / "ios" / "project.yml"


def test_every_platform_filter_is_spelled_as_xcodegen_reads_it():
    values = re.findall(r"^\s*platformFilter:\s*(\S+)", PROJECT.read_text(encoding="utf-8"), re.M)
    assert values, "project.yml has no platformFilter; the widget would ship in the Mac app"
    assert set(values) <= {"iOS", "macOS", "all"}, values
