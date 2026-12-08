"""Architecture-aware quantization dispatch for HyperNix V3-family folders."""
from __future__ import annotations

import json

from hypernix.quant.convertq import source_kind
from hypernix.quant.hyprslug import is_brewer_source


def test_v3_family_folders_are_not_misidentified_as_generic_hf(tmp_path):
    for arch in ("hypernix0x-v3", "hypernix0x-v3-2", "hypernix0x-v3-3"):
        folder = tmp_path / arch
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps({"arch": arch, "d_model": 32}), encoding="utf-8")
        (folder / "model.safetensors").write_bytes(b"placeholder")
        assert is_brewer_source(folder)
        assert source_kind(folder) == "brewer"
