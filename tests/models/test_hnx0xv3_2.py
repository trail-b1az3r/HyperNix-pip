"""HyperNix0xV3-2: looped blocks, layer skipping, the tool layer, and brewer building it."""
from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from hypernix.models import brewer_adapter  # noqa: E402
from hypernix.models.hnx0xv3 import is_v3_config  # noqa: E402
from hypernix.models.hnx0xv3_2 import (  # noqa: E402
    PRESETS,
    HyperNix0xV32Config,
    HyperNix0xV32Model,
    is_v32_config,
    preset,
    tool_mask,
)
from hypernix.training import brewer  # noqa: E402


def _tiny(**over):
    base = dict(vocab_size=64, d_model=32, n_heads=4, n_kv_heads=2, max_seq_len=96, window=16,
                chunk=8, n_slots=4, slot_dim=16, n_prelude=1, n_core=2, n_loops=2, n_coda=1,
                name="t")
    base.update(over)
    return HyperNix0xV32Config(**base)


def test_depth_is_bought_with_shared_weights():
    cfg = _tiny(n_loops=3, tool_layer=False)
    assert cfg.unique_blocks == 4 and cfg.effective_depth() == 1 + 2 * 3 + 1
    more = _tiny(n_loops=6, tool_layer=False)
    # Only the loop embeddings grow.
    assert more.approx_params() == cfg.approx_params() + (more.max_loops - cfg.max_loops) * 32
    assert cfg.approx_params() == HyperNix0xV32Model(cfg).num_params()


def test_causal_and_loops_are_an_inference_dial():
    torch.manual_seed(0)
    model = HyperNix0xV32Model(_tiny()).eval()
    ids = torch.randint(0, 64, (1, 60))
    base = model(ids)
    edited = ids.clone()
    edited[0, 50] = (edited[0, 50] + 1) % 64
    assert torch.allclose(base[0, :50], model(edited)[0, :50], atol=1e-5)
    # More passes, same weights: a different (deeper) answer.
    deeper = model(ids, loops=4)
    assert model.last_run["loops"] == 4
    assert not torch.allclose(base, deeper)
    with pytest.raises(ValueError):
        model(ids, loops=5)


def test_training_losses_reach_every_part():
    torch.manual_seed(0)
    cfg = _tiny(tool_token_ids=[5, 6], n_experts=2, experts_active=1)
    model = HyperNix0xV32Model(cfg).train()
    ids = torch.randint(7, 64, (2, 40))
    ids[0, 4], ids[0, 12] = 5, 6
    logits = model(ids)
    aux = model.auxiliary_loss(ids)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), ids.flatten()) + aux
    loss.backward()
    assert aux.item() > 0
    assert model.tool_gate.weight.grad is not None and model.tool_gate.weight.grad.abs().sum() > 0
    assert model.core[0].skip.weight.grad is not None
    assert model.loop_embed.weight.grad[: cfg.n_loops].abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_tool_mask_marks_calls_inclusive():
    ids = torch.tensor([[1, 5, 2, 3, 6, 4, 5, 7]])
    assert tool_mask(ids, 5, 6).tolist() == [[0, 1, 1, 1, 1, 0, 1, 1]]


def test_the_tool_layer_is_skipped_when_no_token_wants_it():
    torch.manual_seed(0)
    model = HyperNix0xV32Model(_tiny()).eval()          # the gate starts off (bias -2)
    ids = torch.randint(0, 64, (1, 20))
    model(ids)
    assert model.last_run["tool_layer"] is False
    with torch.no_grad():
        model.tool_gate.bias.fill_(5.0)
    model(ids)
    assert model.last_run["tool_layer"] is True


def test_only_the_tool_layer_can_be_tuned():
    model = HyperNix0xV32Model(_tiny())
    n = model.freeze_all_but_tool_layer()
    assert n == sum(p.numel() for p in model.tool_parameters())
    assert not model.embed.weight.requires_grad
    with pytest.raises(ValueError):
        HyperNix0xV32Model(_tiny(tool_layer=False)).freeze_all_but_tool_layer()


def test_blocks_and_loops_can_be_skipped_at_inference():
    torch.manual_seed(0)
    model = HyperNix0xV32Model(_tiny(skip_threshold=0.5, n_loops=3)).eval()
    ids = torch.randint(0, 64, (1, 20))
    model(ids)
    assert model.last_run["skipped_blocks"] == 0         # gates start on
    with torch.no_grad():
        model.coda[0].skip.bias.fill_(-5.0)
    model(ids)
    assert model.last_run["skipped_blocks"] == 1
    early = HyperNix0xV32Model(_tiny(loop_exit_threshold=10.0, n_loops=3)).eval()
    early(ids)
    assert early.last_run["loops"] == 1                 # any change is "small enough"


def test_layer_drop_only_in_training():
    torch.manual_seed(0)
    model = HyperNix0xV32Model(_tiny(layer_drop=0.9))
    ids = torch.randint(0, 64, (1, 16))
    model.eval()
    a, b = model(ids), model(ids)
    assert torch.equal(a, b)


def test_presets_and_the_gtx1080():
    assert {"cpu-nano", "small", "xl", "gtx1080"} <= set(PRESETS)
    g = preset("gtx1080")
    e = g.estimates()
    assert g.precision == "fp32" and e["effective_depth"] == 16 and e["unique_blocks"] == 8
    # Weights, fp32 master, Adam and gradients well inside 8 GB, leaving room for activations.
    assert e["training_vram_bytes"] < 4 * 1024**3


def test_brew_new_E_v3_2_and_roundtrip(tmp_path, capsys):
    brewer.cli_main(["new", "--preset", "cpu-nano", "-E", "v3-2", "--name", "v32",
                     "--save-dir", str(tmp_path)])
    brewer.cli_main(["new", "--preset", "cpu-nano", "-E", "--name", "v3", "--save-dir", str(tmp_path)])
    v32 = json.loads((tmp_path / "v32" / "config.json").read_text())
    v3 = json.loads((tmp_path / "v3" / "config.json").read_text())
    assert is_v32_config(v32) and not is_v3_config(v32) and is_v3_config(v3)
    assert "core" in capsys.readouterr().out
    assert isinstance(brewer.load_config(tmp_path / "v32" / "config.json"), HyperNix0xV32Config)


def test_save_reload_and_adapter(tmp_path):
    torch.manual_seed(0)
    b = brewer.Brewer(_tiny(), save_dir=tmp_path / "m")
    b.build()
    folder = b.save()
    again = brewer.Brewer.from_dir(folder)
    ids = torch.randint(0, 64, (1, 20))
    b.model.eval()
    again.model.eval()
    with torch.no_grad():
        assert torch.allclose(b.model(ids), again.model(ids), atol=1e-6)
        adapted, cfg = brewer_adapter.load(folder)
        assert adapted.arch == "hyperNix0x-v3-2" and is_v32_config(cfg.to_dict())


def test_brewer_trains_v3_2(tmp_path):
    corpus = tmp_path / "c.txt"
    corpus.write_text("the quick brown fox jumps over the lazy dog. " * 200)
    torch.manual_seed(0)
    b = brewer.Brewer(_tiny(), save_dir=tmp_path / "m")
    losses: list[float] = []
    b.train(corpus, steps=200, lr=3e-3, batch_size=4, device="cpu",
            log_callback=lambda step, loss: losses.append(loss))
    assert losses and losses[-1] < losses[0]
