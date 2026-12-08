"""--runtime server says what is really serving the run (the PyTorch fallback is not llama.cpp)."""
from __future__ import annotations

import json
import types

from hypernix.benchie import hnx, models
from hypernix.hyperlink import managed


def test_server_runtime_reports_the_placement_reason(tmp_path, monkeypatch, capsys):
    (tmp_path / "config.json").write_text(json.dumps({"name": "Tiny"}))
    monkeypatch.setattr(hnx, "resolve", lambda source: tmp_path)

    class FakeRunner:
        def __init__(self, port=0):
            pass

        def load(self, folder, model_id, backend="auto"):
            placement = types.SimpleNamespace(reason="native HyperNix model in PyTorch (no llama.cpp)",
                                              to_dict=lambda: {})
            return types.SimpleNamespace(model_id=model_id, base_url="http://127.0.0.1:1", path=str(folder),
                                         placement=placement)

        def unload(self):
            pass

    monkeypatch.setattr(managed, "ManagedRunner", FakeRunner)
    model = models.HyperNixModel("x", runtime="server")
    err = capsys.readouterr().err
    assert "--runtime server" in err and "no llama.cpp" in err
    model.close()
