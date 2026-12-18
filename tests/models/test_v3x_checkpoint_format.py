"""The HyperNix0xV3-family checkpoint format is stable (0.73.3.dev4).

V3, V3-2 and V3-3 left "experimental" when their format was frozen: a
``config.json`` with these keys and a ``model.safetensors`` with exactly these
tensor names and shapes. This pins both for a small model of each, so a change
that would stop older checkpoints from loading fails here first. A deliberate
change needs a migration (``hypernix.models.v3convert``) and a new golden file,
regenerated with ``python tests/models/test_v3x_checkpoint_format.py``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from hypernix.models.hnx0xv3 import HyperNix0xV3Config  # noqa: E402
from hypernix.models.hnx0xv3_2 import HyperNix0xV32Config, config_from_dict, model_for  # noqa: E402
from hypernix.models.hnx0xv3_3 import HyperNix0xV33Config  # noqa: E402

GOLDEN = Path(__file__).parent / "data" / "v3x_checkpoint_format.json"
CLASSES = {"v3": HyperNix0xV3Config, "v3-2": HyperNix0xV32Config, "v3-3": HyperNix0xV33Config}


def current() -> dict:
    kw = json.loads(GOLDEN.read_text())["config"] if GOLDEN.exists() else {}
    out: dict = {"config": kw, "archs": {}}
    for key, cls in CLASSES.items():
        cfg = cls(**kw)
        out["archs"][key] = {"arch": cfg.arch, "config_keys": sorted(cfg.to_dict()),
                             "tensors": {k: list(v.shape) for k, v in model_for(cfg).state_dict().items()}}
    return out


@pytest.mark.parametrize("key", sorted(CLASSES))
def test_tensor_names_and_shapes_are_unchanged(key):
    golden = json.loads(GOLDEN.read_text())["archs"][key]
    now = current()["archs"][key]
    assert now["arch"] == golden["arch"]
    missing = sorted(set(golden["tensors"]) - set(now["tensors"]))
    added = sorted(set(now["tensors"]) - set(golden["tensors"]))
    reshaped = sorted(k for k in set(golden["tensors"]) & set(now["tensors"])
                      if golden["tensors"][k] != now["tensors"][k])
    assert not (missing or added or reshaped), f"missing {missing[:5]} added {added[:5]} reshaped {reshaped[:5]}"


@pytest.mark.parametrize("key", sorted(CLASSES))
def test_config_keys_only_grow(key):
    """A new config field (with a default) is compatible; a removed one is not."""
    golden = json.loads(GOLDEN.read_text())["archs"][key]
    assert set(golden["config_keys"]) <= set(current()["archs"][key]["config_keys"])


@pytest.mark.parametrize("key", sorted(CLASSES))
def test_a_saved_checkpoint_round_trips(key, tmp_path):
    from safetensors.torch import load_file, save_model

    kw = json.loads(GOLDEN.read_text())["config"]
    cfg = CLASSES[key](**kw)
    torch.manual_seed(0)
    model = model_for(cfg).eval()
    cfg.save(tmp_path / "config.json")
    save_model(model, str(tmp_path / "model.safetensors"))
    again = model_for(config_from_dict(json.loads((tmp_path / "config.json").read_text()))).eval()
    missing, unexpected = again.load_state_dict(load_file(str(tmp_path / "model.safetensors")), strict=False)
    assert not unexpected and all("lm_head" in k for k in missing)
    again.tie_weights()
    ids = torch.randint(0, kw["vocab_size"], (1, 20))
    with torch.no_grad():
        assert torch.allclose(model(ids), again(ids), atol=1e-6)


if __name__ == "__main__":  # regenerate after a deliberate, migrated format change
    GOLDEN.write_text(json.dumps(current(), indent=1, sort_keys=True))
    sys.exit(0)
