"""HyperLink 0.73.3: flat background, the OG theme, iOS 27 long-running
Shortcuts actions and the server on the phone.

Static checks on the Swift sources: CI's Xcode cannot build the iOS 27
part, so these hold the shape of it.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "ios" / "HyperLink" / "Sources"
sys.path.insert(0, str(ROOT / "src"))


def swift(name: str) -> str:
    return next(SOURCES.rglob(name)).read_text(encoding="utf-8")


def test_no_gradient_behind_the_screens():
    source = "\n".join(p.read_text(encoding="utf-8") for p in SOURCES.rglob("*.swift"))
    assert "MeshGradient" not in source


def test_og_theme_uses_the_hypernix_design_system():
    from hypernix.scriptgen.theme import PALETTE

    source = swift("Theme.swift")
    entry = re.search(r'id: "og",(.*?)\n\s*\),', source, re.S)
    assert entry, "no OG theme"
    body = entry.group(1).lower()
    for colour in (PALETTE.red, PALETTE.obsidian, PALETTE.charcoal, PALETTE.slate, PALETTE.edge):
        assert "0x" + colour.lstrip("#") in body, colour
    assert "alwaysdark: true" in body
    # The default stays HyperNix green even though OG is listed first.
    assert 'named("hypernix", in: all)' in source


def test_long_running_actions_are_gated_to_ios_27():
    source = swift("LongRunningIntents.swift")
    assert source.lstrip().split("\n#if ", 1)[1].startswith("compiler(>=6.4)")
    assert source.rstrip().endswith("#endif")
    assert source.count("LongRunningIntent, CancellableIntent") == 2
    assert source.count("@available(iOS 27.0, *)") >= 2
    assert "performBackgroundTask" in source and "onCancel:" in source
    assert "progress.completedUnitCount" in source


def test_phone_server_routes_and_token():
    source = swift("PhoneServer.swift")
    for route in ('"/health"', '"/maintenance/ping"', '"/v1/models"', '"/v1/chat/completions"'):
        assert route in source, route
    assert "request.bearer != token" in source
    assert "text/event-stream" in source
    assert "isIdleTimerDisabled = true" in source
    hub = swift("OnDeviceHub.swift")
    assert "PhoneServer(inference: inference)" in hub
    assert "serveSection" in swift("OnDeviceSettingsView.swift")
