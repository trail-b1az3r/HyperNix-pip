"""Strife opens brewed HyperNix0xV3, V3-2 and V3-3 folders as they are.

The folder is converted once into the runner's cache (like a V4 folder),
inspected as a PyTorch-run model, and generates the same greedy tokens as
the PyTorch model it came from.
"""
from __future__ import annotations

import dataclasses

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gguf")
pytest.importorskip("safetensors")
# write_tokenizer_files() saves the folder's tokenizer through Transformers.
pytest.importorskip("tokenizers")
pytest.importorskip("transformers")


def _folder(path, which: str):
    from safetensors.torch import save_file

    from hypernix.models import hnx0xv3, hnx0xv3_2, hnx0xv3_3
    from hypernix.vocab import write_tokenizer_files

    mod, cls = {"v3": (hnx0xv3, hnx0xv3.HyperNix0xV3Model),
                "v3-2": (hnx0xv3_2, hnx0xv3_2.HyperNix0xV32Model),
                "v3-3": (hnx0xv3_3, hnx0xv3_3.HyperNix0xV33Model)}[which]
    base = mod.preset("cpu-nano")
    extra = {"kv_bits": 0} if "kv_bits" in base.__dataclass_fields__ else {}
    cfg = dataclasses.replace(base, vocab_size=47847, max_seq_len=128, **extra)
    torch.manual_seed(0)
    model = cls(cfg).eval()
    path.mkdir(parents=True)
    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    if getattr(cfg, "tie_embeddings", False):
        state.pop("lm_head.weight", None)
    save_file(state, str(path / "model.safetensors"))
    cfg.save(path / "config.json")
    write_tokenizer_files(path)
    return model


@pytest.mark.parametrize("which", ["v3", "v3-2", "v3-3"])
def test_a_brewed_v3_folder_runs_in_strife(tmp_path, monkeypatch, capsys, which):
    from hypernix.strife import Engine, SamplerConfig, cli
    from hypernix.strife.models import resolve_model

    monkeypatch.setenv("T1_CONFIG_DIR", str(tmp_path / "t1"))
    folder = tmp_path / f"brewed-{which}"
    model = _folder(folder, which)

    gguf = resolve_model(str(folder))
    assert gguf.suffix == ".gguf" and (tmp_path / "t1") in gguf.parents
    assert resolve_model(str(folder)) == gguf                    # cached

    assert cli.cli_main(["inspect", str(folder)]) == 0
    assert "run through PyTorch" in capsys.readouterr().out

    engine = Engine(gguf, n_ctx=128)
    try:
        prompt = engine.tokenizer.encode("hello there")
        out = engine.generate(prompt_ids=prompt, max_tokens=6, ignore_eos=True,
                              sampling=SamplerConfig(temperature=0, repeat_penalty=1.0))
        ids = list(prompt)
        with torch.no_grad():
            for _ in range(6):
                ids.append(int(model(torch.tensor([ids]))[0, -1].argmax()))
        assert list(out.tokens) == ids[len(prompt):]
    finally:
        engine.close()
