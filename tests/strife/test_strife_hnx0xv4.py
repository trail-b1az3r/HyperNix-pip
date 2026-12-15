"""HyperNix0xV4 as GGUF (``hnx0xv4``), run by Strife.

* the exporter writes every tensor, the n-gram hashing, the token folding,
  the tokenizer and its chat template;
* Strife's logits equal PyTorch's, for a whole prompt and token by token,
  dense and V4-MoE, with the n-gram memory's convolution live;
* rewinding a V4 sequence goes back to a checkpoint (or the start, with the
  n-gram history refilled with padding) and gives the same logits again;
* the Strife server answers a chat with a V4 model;
* ``brew export --format gguf`` and the runner's Strife conversion use it.
"""
from __future__ import annotations

import json
import socket
import threading
import urllib.request

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gguf")
pytest.importorskip("tokenizers")

from hypernix.models import hnx0xv4 as v4  # noqa: E402
from hypernix.models.hnx0xv4_gguf import (  # noqa: E402
    export_v4_folder,
    export_v4_gguf,
    gguf_tensors,
)

SMALL = dict(d_model=32, n_layers=4, n_heads=2, attn_heads=4, n_kv_heads=2, max_seq_len=256, window=6,
             chunk_size=8, ngram_heads=2, ngram_table=53, name="t")
IDS = [5, 900, 77, 1234, 9, 9, 9, 40000, 3, 17, 222, 1000, 5, 900, 77, 1234, 9, 9, 9, 40000, 3]


def _folder(path, *, moe: bool, seed: int = 0):
    from safetensors.torch import save_file

    from hypernix.vocab import load_hnx47847, write_tokenizer_files

    cls = v4.HyperNix0xV4MoEConfig if moe else v4.HyperNix0xV4Config
    extra = dict(n_experts=4, n_shared_experts=2, tie_embeddings=False, ngram_orders=[2, 3, 4]) if moe else {}
    cfg = cls(**{**SMALL, **extra})
    torch.manual_seed(seed)
    model = v4.HyperNix0xV4Model(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "conv" in name or "o_proj" in name or "down_proj" in name:
                p.normal_(0, 0.2)       # the zero-initialised n-gram convolution, live
    model.set_compression(load_hnx47847())
    path.mkdir(parents=True, exist_ok=True)
    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    if cfg.tie_embeddings:
        state.pop("lm_head.weight")
    save_file(state, str(path / "model.safetensors"))
    cfg.save(path / "config.json")
    write_tokenizer_files(path)
    model.eval()
    return model, cfg


@pytest.fixture(scope="module", params=["dense", "moe"])
def exported(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(f"v4-{request.param}")
    model, cfg = _folder(root / "m", moe=request.param == "moe")
    report = export_v4_folder(root / "m", root / "m.gguf", outtype="f32")
    return model, cfg, root / "m.gguf", report


def test_the_file_carries_the_architecture_tokenizer_and_hashing(exported):
    from hypernix.quant.gguf import GGUFFile

    model, cfg, path, report = exported
    assert report.notes == [] and report.n_vocab == 47847
    md = GGUFFile.read(path).metadata
    assert md["general.architecture"] == "hnx0xv4"
    assert md["hnx0xv4.attention.recurrent_layers"] == [k == "gdn" for k in cfg.layer_kinds()]
    assert md["hnx0xv4.engram.layers"] == cfg.engram_layers()
    first = model.blocks[cfg.engram_layers()[0]].engram
    assert md["hnx0xv4.engram.multipliers"][:max(cfg.ngram_orders)] == first.multipliers.tolist()
    assert md["hnx0xv4.engram.compress"] == model.compress.tolist()
    assert "<|im_start|>" in md["tokenizer.chat_template"]
    assert md["tokenizer.ggml.pre"] == "qwen2"
    if cfg.n_experts:
        assert md["hnx0xv4.expert_count"] == 4 and md["hnx0xv4.expert_shared_feed_forward_length"] == 2 * cfg.expert_d_ff


def test_every_weight_is_written(exported):
    model, cfg, _path, _ = exported
    tensors, unused = gguf_tensors(model.state_dict(), cfg)
    assert unused == []
    assert ("output.weight" in tensors) == (not cfg.tie_embeddings)


def test_strife_logits_equal_pytorch(exported):
    from hypernix.strife import Engine

    model, _cfg, path, _ = exported
    with torch.no_grad():
        ref = model(torch.tensor([IDS]))[0].float().numpy()
    engine = Engine(path, n_ctx=64)
    try:
        whole = engine.model.forward(IDS, engine.model.new_state(64), all_logits=True)
        np.testing.assert_allclose(whole, ref, atol=2e-5, rtol=0)
        state = engine.model.new_state(64)
        steps = [engine.model.forward(IDS[:7], state, all_logits=True)]
        steps += [engine.model.forward([t], state, all_logits=True) for t in IDS[7:]]
        np.testing.assert_allclose(np.concatenate(steps), ref, atol=2e-5, rtol=0)
    finally:
        engine.close()


def test_rewind_restores_the_recurrent_state(exported):
    from hypernix.strife import Engine

    _model, _cfg, path, _ = exported
    engine = Engine(path, n_ctx=64)
    try:
        m = engine.model
        state = m.new_state(64)
        m.forward(IDS[:8], state)
        state.checkpoint()
        after = m.forward(IDS[8:12], state)
        assert state.rewind(10) == 8
        np.testing.assert_allclose(m.forward(IDS[8:12], state), after, atol=1e-6)
        assert state.rewind(3) == 0                     # no checkpoint before 3: back to the start
        hist = [k for k in state.rec if isinstance(k, str)]
        assert hist and all(np.all(state.rec[k] == state._fill[k]) for k in hist)
        np.testing.assert_allclose(m.forward(IDS[:12], state, all_logits=True)[-1], after, atol=1e-5)
    finally:
        engine.close()


def test_quantised_files_still_agree(exported, tmp_path):
    from hypernix.strife import Engine

    model, cfg, path, _ = exported
    out = tmp_path / "q.gguf"
    export_v4_gguf(model.state_dict(), cfg, out, folder=path.parent / "m", outtype="q8_0")
    with torch.no_grad():
        ref = model(torch.tensor([IDS]))[0, -1].float().numpy()
    engine = Engine(out, n_ctx=64)
    try:
        got = engine.model.forward(IDS, engine.model.new_state(64))
    finally:
        engine.close()
    assert np.abs(got - ref).max() < 0.05 * max(1.0, np.abs(ref).max())


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_the_strife_server_answers_a_chat(exported):
    from hypernix.strife import Engine, SamplerConfig
    from hypernix.strife.server import build_server

    _model, cfg, path, _ = exported
    if cfg.n_experts:
        pytest.skip("one server round trip is enough")
    engine = Engine(path, n_ctx=128)
    port = _free_port()
    server = build_server(engine, port=port, alias="v4")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30) as resp:
            assert json.loads(resp.read())["data"][0]["architecture"] == "hnx0xv4"
        messages = [{"role": "user", "content": "hello"}]
        body = json.dumps({"messages": messages, "max_tokens": 5, "temperature": 0}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=60) as resp:
            answer = json.loads(resp.read())
        expected = engine.generate(messages=messages, max_tokens=5,
                                   sampling=SamplerConfig(temperature=0, repeat_penalty=1.0))
        assert answer["choices"][0]["message"]["content"] == expected.text
        prompt = engine.tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        assert prompt.startswith("<|im_start|>user\nhello<|im_end|>")
    finally:
        server.shutdown()
        server.server_close()
        engine.close()


def test_brewer_exports_v4_as_gguf(tmp_path):
    from hypernix.quant.gguf import GGUFFile
    from hypernix.training.brewer import Brewer

    brewer = Brewer(v4.HyperNix0xV4Config(**SMALL), name="t", save_dir=tmp_path / "t")
    brewer.build()
    from hypernix.vocab import write_tokenizer_files

    write_tokenizer_files(brewer.save_dir)
    out = brewer.export(tmp_path / "t.gguf", fmt="gguf", outtype="f32")
    assert GGUFFile.read(out).metadata["general.architecture"] == "hnx0xv4"
    with pytest.raises(ValueError, match="no HNXG form"):
        brewer.export(tmp_path / "t.hnxg", fmt="hnxg")


def test_the_runner_converts_v4_for_strife(tmp_path, monkeypatch):
    from hypernix.hyperlink.managed import ManagedError, brewed_gguf_for_strife

    monkeypatch.setenv("T1_CONFIG_DIR", str(tmp_path / "t1"))
    _folder(tmp_path / "m", moe=False)
    first = brewed_gguf_for_strife(tmp_path / "m")
    assert first.is_file() and brewed_gguf_for_strife(tmp_path / "m") == first     # cached
    from hypernix.strife.inspect import inspect_model

    assert inspect_model(first).runnable
    # A V3-family folder is converted too (tests/strife/test_strife_v3_folders.py);
    # one with no weights says so.
    v3 = tmp_path / "v3"
    v3.mkdir()
    (v3 / "config.json").write_text(json.dumps({"arch": "hypernix0x-v3-2"}))
    with pytest.raises(ManagedError, match="no weights"):
        brewed_gguf_for_strife(v3)


def test_strife_opens_a_brewed_v4_folder_and_describes_it(tmp_path, monkeypatch, capsys):
    """A brewed V4 or V4-MoE folder runs as it is: converted once into the runner's cache."""
    from hypernix.strife import cli
    from hypernix.strife.errors import StrifeError
    from hypernix.strife.models import resolve_model

    monkeypatch.setenv("T1_CONFIG_DIR", str(tmp_path / "t1"))
    folder = tmp_path / "brewed-moe"
    _folder(folder, moe=True)
    first = resolve_model(str(folder))
    assert first.suffix == ".gguf" and (tmp_path / "t1") in first.parents
    assert resolve_model(str(folder)) == first                      # cached, not converted again
    assert cli.cli_main(["inspect", str(folder)]) == 0
    out = capsys.readouterr().out
    assert "Gated DeltaNet-2" in out and "sliding-window attention" in out
    assert "n-gram memory at layer" in out and "experts: 2 of 4" in out
    v3 = tmp_path / "v3"
    v3.mkdir()
    (v3 / "config.json").write_text('{"arch": "hypernix0x-v3-2"}')
    with pytest.raises(StrifeError) as err:
        resolve_model(str(v3))
    assert err.value.code == "strife.model.brewed"
