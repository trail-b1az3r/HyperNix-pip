"""MultiLlama must select the HyperNix fork from GGUF architecture metadata."""
from __future__ import annotations

import sys
from types import SimpleNamespace

from hypernix.models import multilama
from hypernix.quant import runtime_bridge


def test_auto_selects_hypernix_for_hnx_architecture(tmp_path, monkeypatch):
    model = tmp_path / "checkpoint.gguf"
    model.write_bytes(b"gguf")
    field = SimpleNamespace(parts=[None, b"hnx0xv3-2"])
    fake_gguf = SimpleNamespace(GGUFReader=lambda _path: SimpleNamespace(fields={"general.architecture": field}))
    monkeypatch.setitem(sys.modules, "gguf", fake_gguf)
    assert multilama.auto_select_backend(str(model), "") == "hypernix"


def test_hypernix_backend_never_uses_stock_llama_server(monkeypatch):
    backend = multilama.get_backend("hypernix")
    monkeypatch.delenv("HYPERNIX_MULTILAMA_HYPERNIX_BIN", raising=False)
    monkeypatch.setattr(runtime_bridge, "find_build", lambda: (_ for _ in ()).throw(runtime_bridge.BridgeError("missing")))
    monkeypatch.setattr(multilama.shutil, "which", lambda _name: "/usr/bin/llama-server")
    assert multilama.locate_binary(backend) is None
