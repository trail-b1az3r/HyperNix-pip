"""The paper's decoder, packing, training, and `hnx flash`."""
from __future__ import annotations

import json

import pytest
import torch
from _fl_emu import emu_fixture  # noqa: F401 - the `emu` fixture

from hypernix.flashlegacy import kernels, model, train


def _cu(*lengths):
    return torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)


def test_presets_and_shapes():
    with torch.device("meta"):
        assert model.PaperDecoder(model.PRESETS["paper"]).num_parameters() == 128_691_200
    m = model.PaperDecoder(model.PRESETS["tiny"])
    tokens = torch.randint(0, 259, (30,))
    h = m(tokens, _cu(10, 20))
    assert h.shape == (30, 64) and h.dtype == torch.float32
    with pytest.raises(ValueError, match="head_dim"):
        model.PaperDecoder(model.DecoderConfig(width=96, heads=2, kv_heads=2))


def test_documents_do_not_see_each_other():
    torch.manual_seed(0)
    m = model.PaperDecoder(model.PRESETS["tiny"]).eval()
    a = torch.randint(0, 259, (12,))
    b1, b2 = torch.randint(0, 259, (9,)), torch.randint(0, 259, (9,))
    with torch.no_grad():
        h1 = m(torch.cat([a, b1]), _cu(12, 9))
        h2 = m(torch.cat([a, b2]), _cu(12, 9))
    assert torch.allclose(h1[:12], h2[:12], atol=1e-6)
    assert not torch.allclose(h1[12:], h2[12:])


def test_grouped_heads_and_no_canon_build_and_run():
    cfg = model.DecoderConfig(vocab=50, width=64, layers=1, heads=2, kv_heads=1, mlp_hidden=64,
                              canon=False, attn_dtype="float32")
    m = model.PaperDecoder(cfg)
    loss = m.loss(torch.randint(0, 50, (16,)), _cu(7, 9))
    loss.backward()
    assert torch.isfinite(loss)


def test_loss_does_not_predict_across_documents():
    torch.manual_seed(1)
    m = model.PaperDecoder(model.PRESETS["tiny"])
    tokens = torch.randint(0, 259, (20,))
    loss = m.loss(tokens, _cu(10, 10))
    hidden = m(tokens, _cu(10, 10))
    labels = torch.cat([tokens[1:10], torch.tensor([-100]), tokens[11:20], torch.tensor([-100])])
    want = torch.nn.functional.cross_entropy(hidden @ m.embed.weight.t(), labels, ignore_index=-100)
    assert torch.allclose(loss, want, atol=1e-5)


def test_the_kernel_path_trains_like_the_reference(emu, monkeypatch):
    torch.manual_seed(2)
    ref_model = model.PaperDecoder(model.PRESETS["tiny"])
    kern_model = model.PaperDecoder(model.PRESETS["tiny"])
    kern_model.load_state_dict(ref_model.state_dict())
    tokens = torch.randint(0, 259, (40,))
    cu = _cu(17, 23)
    ref_loss = ref_model.loss(tokens, cu)
    ref_loss.backward()
    monkeypatch.setattr(kernels, "available", lambda name, device: emu)
    kern_loss = kern_model.loss(tokens, cu)
    kern_loss.backward()
    assert torch.allclose(kern_loss, ref_loss, atol=1e-5)
    for (n, a), (_, b) in zip(ref_model.named_parameters(), kern_model.named_parameters(), strict=True):
        assert torch.allclose(a.grad, b.grad, atol=1e-5, rtol=1e-4), n


def test_pack_lays_documents_end_to_end_and_splits_at_rows():
    docs = iter([[1, 2, 3], [4, 5, 6, 7, 8], [9], [10, 11, 12, 13]])
    batches = list(train.pack(docs, context=4, rows=2))
    tokens, cu = batches[0]
    assert tokens.tolist() == [1, 2, 3, 4, 5, 6, 7, 8]
    assert cu.tolist() == [0, 3, 4, 8]                # 4,5,6,7,8 split at the row edge
    for t, c in batches:
        assert c[0] == 0 and c[-1] == len(t) == 8
        assert all(b - a <= 4 for a, b in zip(c[:-1].tolist(), c[1:].tolist(), strict=True))
    with pytest.raises(ValueError):
        next(train.pack(iter([[1]]), context=1, rows=1))


def test_reading_documents(tmp_path):
    txt = tmp_path / "a.txt"
    txt.write_text("one\nline\n\n\ntwo\n")
    assert list(train.read_documents(txt)) == ["one\nline\n", "two\n"]
    js = tmp_path / "a.jsonl"
    js.write_text(json.dumps({"text": "x"}) + "\n\n" + json.dumps({"text": ""}) + "\n")
    assert list(train.read_documents(js)) == ["x"]
    assert train.ByteTokenizer().encode("hi") == [256, 104, 105, 257]
    with pytest.raises(ValueError, match="this machine"):
        train.load_tokenizer(str(tmp_path / "no-such-tokenizer"))


def test_training_lowers_the_loss_and_saves(tmp_path):
    data = tmp_path / "corpus.txt"
    data.write_text("\n\n".join(["the cat sat on the mat. " * 4] * 20))
    lines = []
    summary = train.train(model.PRESETS["tiny"], str(data), steps=25, context=64, micro_batch=2,
                          lr=3e-3, device="cpu", out=str(tmp_path / "run"), log=lines.append)
    assert summary["last_loss"] < summary["first_loss"] * 0.7
    assert summary["micro_batch_rows"] == 2 and summary["accumulation"] == 1
    assert (tmp_path / "run" / "model.pt").exists()
    saved = json.loads((tmp_path / "run" / "train-summary.json").read_text())
    assert saved["steps"] == 25 and len(saved["history"]) == 25
    assert any("kernels: off" in line for line in lines)


def test_auto_micro_batch_on_a_cpu_is_one(tmp_path):
    data = tmp_path / "c.txt"
    data.write_text("abc " * 50)
    summary = train.train(model.PRESETS["tiny"], str(data), steps=1, context=32, device="cpu",
                          log=lambda _m: None)
    assert summary["micro_batch_rows"] == 1
    assert summary["micro_batch_trials"][0]["note"].startswith("CPU")


def test_command_line(tmp_path, capsys):
    from hypernix.interfaces.cli import main

    data = tmp_path / "c.txt"
    data.write_text("hello world. " * 40)
    assert main(["flash", "train", "--preset", "tiny", "--data", str(data), "--steps", "2",
                 "--context", "32", "--micro-batch", "1", "--device", "cpu"]) == 0
    assert "step" in capsys.readouterr().out
    assert main(["flash", "status"]) == 0
    assert "not in use" in capsys.readouterr().out
    if not torch.cuda.is_available():
        assert main(["flash", "bench"]) == 2
        assert "CUDA" in capsys.readouterr().err
        assert main(["flash", "build"]) == 2
    assert main(["flash", "nonsense"]) == 2
    assert main(["flash"]) == 0
