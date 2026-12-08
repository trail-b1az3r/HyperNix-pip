"""V3-family dispatch through -P and HyprSlug."""
from __future__ import annotations

import json
from types import SimpleNamespace

from hypernix.quant import hyprslug
from hypernix.quant.convertq import convert_and_quantize, source_kind


def _v33_folder(root):
    root.mkdir()
    (root / "config.json").write_text(json.dumps({
        "arch": "hypernix0x-v3-3",
        "name": "tiny-v33",
        "d_model": 32,
        "n_layers": 4,
        "n_heads": 4,
        "n_kv_heads": 2,
        "vocab_size": 64,
        "kv_bits": 2.5,
        "kv_key_quant": "mse",
        "kv_recent": 32,
    }), encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"placeholder")
    return root


def test_v33_folder_and_safetensors_are_brewer_sources(tmp_path):
    folder = _v33_folder(tmp_path / "v33")
    assert hyprslug.is_brewer_source(folder)
    assert hyprslug.is_brewer_source(folder / "model.safetensors")
    assert source_kind(folder) == "brewer"
    assert source_kind(folder / "model.safetensors") == "brewer"


def test_hyprslug_dispatches_v33_folder_to_native_export_path(tmp_path, monkeypatch):
    folder = _v33_folder(tmp_path / "v33")
    destination = tmp_path / "v33.Q4_K_M.gguf"
    seen = {}

    def fake_quantize_brewer(source, dest, tier, **options):
        seen.update(source=source, destination=dest, tier=tier)
        return SimpleNamespace(converted_from=None)

    monkeypatch.setattr(hyprslug, "_quantize_brewer", fake_quantize_brewer)
    report = hyprslug.quantize_gguf(folder, destination, "Q4_K_M")
    assert seen == {"source": folder, "destination": destination, "tier": "Q4_K_M"}
    assert report.converted_from is None



def test_hyprslug_direct_safetensors_normalizes_to_v33_folder(tmp_path, monkeypatch):
    folder = _v33_folder(tmp_path / "v33")
    destination = tmp_path / "direct.Q4_K_M.gguf"
    exported = {}
    report = SimpleNamespace(converted_from=None)

    def fake_export(source, staged, *, outtype):
        exported.update(source=source, outtype=outtype)
        staged.write_bytes(b"fake-gguf")

    def fake_quantize(source, dest, tier, **options):
        dest.write_bytes(b"quantized")
        return report

    from hypernix.models import hnx0xv3_gguf

    monkeypatch.setattr(hnx0xv3_gguf, "export_v3_folder", fake_export)
    monkeypatch.setattr(hyprslug, "quantize_gguf", fake_quantize)
    report = hyprslug._quantize_brewer(folder / "model.safetensors", destination, "Q4_K_M")
    assert exported == {"source": folder, "outtype": "f16"}
    assert report.converted_from == "hypernix0x-v3-3"

def test_convert_quantize_uses_v3_exporter_for_v33(tmp_path, monkeypatch):
    folder = _v33_folder(tmp_path / "v33")
    output = tmp_path / "v33.Q4_K_M.gguf"
    exported = {}
    report = SimpleNamespace(converted_from=None)

    def fake_export(source, destination, *, outtype):
        exported.update(source=source, destination=destination, outtype=outtype)
        destination.write_bytes(b"fake-gguf")

    def fake_quantize(source, destination, tier, **kwargs):
        assert source.is_file()
        destination.write_bytes(b"quantized")
        return report

    from hypernix.models import hnx0xv3_gguf

    monkeypatch.setattr(hnx0xv3_gguf, "export_v3_folder", fake_export)
    monkeypatch.setattr(hyprslug, "quantize_gguf", fake_quantize)
    result = convert_and_quantize(folder / "model.safetensors", "Q4_K_M", output)
    assert exported["source"] == folder
    assert exported["outtype"] == "f16"
    assert result.output == output
    assert report.converted_from == "hypernix0x-v3-3"
