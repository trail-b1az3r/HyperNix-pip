"""Strife runs HyperNix0xV3, V3-2, V3-3 and V4.1 GGUFs through PyTorch.

Each is exported, inspected, loaded by the engine, and its logits (a prompt,
then token by token) equal the PyTorch model's; rewinding goes back to a
snapshot.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gguf")

IDS = list(range(5, 61))


def _tokenizer():
    from hypernix.vocab import hnx47847_path

    return hnx47847_path()


def _check(model, out):
    from hypernix.strife import Engine
    from hypernix.strife.inspect import inspect_model

    report = inspect_model(out)
    assert report.runnable, report.problems
    assert report.details["runtime"] == "torch"
    engine = Engine(out, n_ctx=128)
    try:
        m = engine.model
        state = m.new_state(128)
        first = m.forward(IDS[:40], state, all_logits=True)
        state.checkpoint()
        got = np.concatenate([first] + [m.forward([t], state, all_logits=True) for t in IDS[40:]])
        with torch.no_grad():
            ref = model(torch.tensor([IDS]))[0].float().numpy()
        assert np.abs(got - ref).max() < 1e-3
        assert state.rewind(50) == 40                       # back to the snapshot after the prompt
        np.testing.assert_allclose(m.forward(IDS[40:44], state), ref[43], atol=1e-3)
        assert state.rewind(20) == 0 and state.n == 0       # nothing earlier: back to the start
    finally:
        engine.close()


def test_v41(tmp_path):
    from hypernix.models import hnx0xv4_1 as v41
    from hypernix.models.hnx0xv4_1_gguf import export_v41_gguf, gguf_name, torch_key

    torch.manual_seed(0)
    cfg = dataclasses.replace(v41.preset("cpu-nano"), kv_bits=0, window=16, tide_chunk=8, max_seq_len=128)
    model = v41.HyperNix0xV41Model(cfg).eval()
    for key in model.state_dict():
        assert torch_key(gguf_name(key)) == key
    out = tmp_path / "v41.gguf"
    export_v41_gguf(model.state_dict(), cfg, out, tokenizer=_tokenizer(), outtype="f32")
    _check(model, out)


@pytest.mark.parametrize("which", ["v3", "v3-2", "v3-3"])
def test_v3_family(tmp_path, which):
    from hypernix.models import hnx0xv3, hnx0xv3_2, hnx0xv3_3
    from hypernix.models.hnx0xv3_gguf import export_v3_gguf

    mod, cls = {"v3": (hnx0xv3, hnx0xv3.HyperNix0xV3Model),
                "v3-2": (hnx0xv3_2, hnx0xv3_2.HyperNix0xV32Model),
                "v3-3": (hnx0xv3_3, hnx0xv3_3.HyperNix0xV33Model)}[which]
    torch.manual_seed(0)
    base = mod.preset("cpu-nano")
    extra = {"kv_bits": 0} if "kv_bits" in base.__dataclass_fields__ else {}
    cfg = dataclasses.replace(base, vocab_size=47847, max_seq_len=128, **extra)
    model = cls(cfg).eval()
    out = tmp_path / f"{which}.gguf"
    export_v3_gguf(model.state_dict(), cfg, out, tokenizer=_tokenizer(), outtype="f32")
    _check(model, out)
