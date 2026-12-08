"""hypernix.models.v3convert: HyperNix0xV3 (3.0) <-> V3-2 (3.2) <-> V3-3 (3.3)."""
from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from safetensors.torch import save_file  # noqa: E402

from hypernix.models import v3convert  # noqa: E402
from hypernix.models.hnx0xv3 import HyperNix0xV3Config  # noqa: E402
from hypernix.models.hnx0xv3_2 import HyperNix0xV32Config, model_for  # noqa: E402
from hypernix.models.hnx0xv3_3 import HyperNix0xV33Config  # noqa: E402

BASE = dict(vocab_size=61, d_model=32, n_heads=4, n_kv_heads=2, max_seq_len=96, window=8, chunk=4,
            n_slots=2, slot_dim=16, rope_theta=10_000.0, name="t")


def _v3(n_layers: int = 4, seed: int = 0):
    torch.manual_seed(seed)
    config = HyperNix0xV3Config(**BASE, n_layers=n_layers)
    return config, model_for(config).eval()


def _ids(n: int = 40) -> torch.Tensor:
    return torch.randint(0, 61, (2, n), generator=torch.Generator().manual_seed(3))


def _run(converted: v3convert.Converted) -> torch.nn.Module:
    return v3convert._build(converted.config, converted.state)


@pytest.mark.parametrize("target,arch", [("3.2", "hypernix0x-v3-2"), ("v3-3", "hypernix0x-v3-3")])
@pytest.mark.parametrize("n_layers", [1, 2, 4, 5])
def test_v3_becomes_v3_2_or_v3_3_computing_the_same_function(target, arch, n_layers):
    config, model = _v3(n_layers)
    out = v3convert.convert(config, model.state_dict(), target)
    assert out.exact and out.config.arch == arch
    assert out.config.n_prelude + out.config.n_core + out.config.n_coda == n_layers
    with torch.no_grad():
        assert torch.allclose(_run(out)(_ids()), model(_ids()), atol=1e-4)


def test_split_and_cache_settings():
    config, model = _v3(5)
    out = v3convert.convert(config, model.state_dict(), "3.3", split=(2, 1, 2), kv={"kv_bits": 0, "kv_recent": 8})
    assert (out.config.n_prelude, out.config.n_core, out.config.n_coda) == (2, 1, 2)
    assert out.config.kv_bits == 0 and out.config.kv_recent == 8
    with pytest.raises(ValueError, match="adding up"):
        v3convert.convert(config, model.state_dict(), "3.2", split=(1, 1, 1))
    with pytest.raises(ValueError, match="kv takes"):
        v3convert.convert(config, model.state_dict(), "3.3", kv={"bits": 3})
    with pytest.raises(ValueError, match="unknown target"):
        v3convert.convert(config, model.state_dict(), "3.9")


def test_v3_3_cache_decodes_the_converted_v3_losslessly():
    config, model = _v3(4)
    out = v3convert.convert(config, model.state_dict(), "3.3", kv={"kv_bits": 0})
    v33 = _run(out)
    ids = _ids(30)[:1]
    expected = model.generate(ids, max_new_tokens=10)
    assert torch.equal(v33.generate(ids, max_new_tokens=10), expected)


def test_v3_2_and_v3_3_swap_configs_over_the_same_tensors():
    torch.manual_seed(1)
    config = HyperNix0xV32Config(**BASE, n_prelude=1, n_core=2, n_loops=2, n_coda=1)
    model = model_for(config).eval()
    state = model.state_dict()
    to33 = v3convert.convert(config, state, "3.3", kv={"kv_bits": 2.5})
    assert isinstance(to33.config, HyperNix0xV33Config) and to33.config.kv_bits == 2.5 and to33.exact
    back = v3convert.convert(to33.config, to33.state, "3.2")
    assert type(back.config) is HyperNix0xV32Config and not hasattr(back.config, "kv_bits")
    assert back.config.n_loops == 2 and back.config.tool_layer is True
    for key, tensor in state.items():
        if key != "lm_head.weight":
            assert torch.equal(back.state[key], tensor)
    with torch.no_grad():
        assert torch.equal(_run(back)(_ids()), model(_ids()))


def test_back_to_v3_unrolls_exactly_and_round_trips():
    config, model = _v3(4)
    looped = v3convert.convert(config, model.state_dict(), "3.3")
    back = v3convert.convert(looped.config, looped.state, "3.0")
    assert back.exact and back.config.arch == "hypernix0x-v3" and back.config.n_layers == 4
    for key, tensor in model.state_dict().items():
        if key != "lm_head.weight":
            assert torch.equal(back.state[key], tensor), key


def test_more_loops_is_reported_and_unrolls_to_the_same_function():
    config, model = _v3(4)
    looped = v3convert.convert(config, model.state_dict(), "3.2", loops=3)
    assert not looped.exact and looped.config.n_loops == 3
    unrolled = v3convert.convert(looped.config, looped.state, "3.0")
    assert unrolled.exact and unrolled.config.n_layers == 1 + 2 * 3 + 1
    with torch.no_grad():
        assert torch.allclose(_run(unrolled)(_ids()), _run(looped)(_ids()), atol=1e-4)
    # Each pass has its own copy once unrolled: training one does not move the others.
    assert unrolled.state["blocks.1.ffn.up_proj.weight"].data_ptr() != unrolled.state["blocks.3.ffn.up_proj.weight"].data_ptr()


def test_a_real_v3_2_is_not_turned_into_a_v3_silently():
    torch.manual_seed(2)
    config = HyperNix0xV32Config(**BASE, n_prelude=1, n_core=1, n_loops=2, n_coda=1)
    model = model_for(config)
    with pytest.raises(ValueError, match="tool layer.*input injection.*skip gates"):
        v3convert.convert(config, model.state_dict(), "3.0")
    forced = v3convert.convert(config, model.state_dict(), "3.0", force=True)
    assert not forced.exact and forced.config.n_layers == 4 and "dropped" in forced.notes[-1]


def test_folders_and_the_command_line(tmp_path, capsys):
    config, model = _v3(4)
    src = tmp_path / "v3"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(config.to_dict()))
    save_file({k: v.contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"},
              str(src / "model.safetensors"))
    (src / "tokenizer.json").write_text("{}")
    assert v3convert.main([str(src), str(tmp_path / "v33"), "--to", "3.3", "--kv-bits", "0", "--check"]) == 0
    out = capsys.readouterr().out
    assert "hypernix0x-v3 -> hypernix0x-v3-3" in out and "top-1 agreement 100.0%" in out
    written = json.loads((tmp_path / "v33" / "config.json").read_text())
    assert written["arch"] == "hypernix0x-v3-3" and written["kv_bits"] == 0
    assert (tmp_path / "v33" / "tokenizer.json").read_text() == "{}"
    assert v3convert.main([str(tmp_path / "v33"), str(tmp_path / "v3b"), "--to", "3.0"]) == 0
    assert json.loads((tmp_path / "v3b" / "config.json").read_text())["n_layers"] == 4
    assert v3convert.main([str(src), str(src), "--to", "3.2"]) == 2
    with pytest.raises(SystemExit):
        v3convert.main([str(src), str(tmp_path / "x"), "--to", "3.2", "--split", "a,b"])
