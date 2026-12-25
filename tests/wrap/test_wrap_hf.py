"""hypernix.wrap: HyperNix0xV3, V3-2, V3-3, V4, V4.1 and V4.2 behind Transformers and lm-eval."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from safetensors.torch import save_file  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

from hypernix.models.hnx0xv3 import HyperNix0xV3Config  # noqa: E402
from hypernix.models.hnx0xv3_2 import HyperNix0xV32Config, model_for  # noqa: E402
from hypernix.models.hnx0xv3_3 import HyperNix0xV33Config  # noqa: E402
from hypernix.models.hnx0xv4 import HyperNix0xV4Config  # noqa: E402
from hypernix.models.hnx0xv4_1 import HyperNix0xV41Config  # noqa: E402
from hypernix.models.hnx0xv4_2 import HyperNix0xV42Config, HyperNix0xV42MoEConfig  # noqa: E402
from hypernix.models.hnx0xv4_2_5 import HyperNix0xV425Config, HyperNix0xV425MoEConfig  # noqa: E402
from hypernix.models.hnx0xv5 import HyperNix0xV5Config  # noqa: E402
from hypernix.wrap import hf  # noqa: E402

CHARS = list(" abcdefghijklmnopqrstuvwxyz.,")
EOS = "<|endoftext|>"
BASE = dict(vocab_size=len(CHARS) + 1, d_model=32, n_heads=4, n_kv_heads=2, max_seq_len=64, window=8,
            chunk=4, n_slots=2, slot_dim=16, rope_theta=10_000.0)
LOOPED = dict(n_prelude=1, n_core=1, n_loops=2, n_coda=1, tool_layer=False, layer_drop=0.0)
ARCHS = {
    "v3": lambda: HyperNix0xV3Config(**BASE, n_layers=2, name="t"),
    "v3-2": lambda: HyperNix0xV32Config(**BASE, **LOOPED, name="t"),
    "v3-3": lambda: HyperNix0xV33Config(**BASE, **LOOPED, kv_bits=3, name="t"),
}
V4_BASE = dict(vocab_size=len(CHARS) + 1, d_model=32, n_layers=4, n_heads=2, attn_heads=4, n_kv_heads=2,
               max_seq_len=64, window=8, chunk_size=8, ngram_heads=2, ngram_table=101, ngram_compress=False)
V41_EXTRA = dict(tide_chunk=4, n_slots=2, n_prelude=1, n_coda=1, n_loops=2, kv_bits=3.0, kv_recent=4)
ARCHS.update({
    "v4": lambda: HyperNix0xV4Config(**V4_BASE, name="t"),
    "v4.1": lambda: HyperNix0xV41Config(**V4_BASE, **V41_EXTRA, name="t"),
    "v4.2": lambda: HyperNix0xV42Config(**V4_BASE, **V41_EXTRA, name="t"),
    "v4.2-moe": lambda: HyperNix0xV42MoEConfig(**V4_BASE, **V41_EXTRA, n_experts=4, name="t"),
    "v4.2.5": lambda: HyperNix0xV425Config(**V4_BASE, **V41_EXTRA, name="t"),
    "v4.2.5-moe": lambda: HyperNix0xV425MoEConfig(**V4_BASE, **V41_EXTRA, n_experts=4, name="t"),
    "v5": lambda: HyperNix0xV5Config(**V4_BASE, **V41_EXTRA, name="t"),
})
LOSSY = {"hypernix0x-v3-3", "hypernix0x-v4.1", "hypernix0x-v4.2", "hypernix0x-v4.2-moe", "hypernix0x-v4.2.5",
         "hypernix0x-v4.2.5-moe", "hypernix0x-v5"}


def _wake(model: torch.nn.Module) -> None:
    """V4.x's zero-initialised parts (Canon, the n-gram convolutions, the loop
    embedding) given values, so a test can tell them apart from missing ones."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(k in name for k in ("canon", "engram.conv", "loop_embed", "v_mix")):
                p.normal_(0, 0.2)


def _tokenizer_json(path: Path) -> None:
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers

    vocab = {EOS: 0, **{c: i + 1 for i, c in enumerate(CHARS)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token=EOS))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex("."), behavior="isolated")
    tok.decoder = decoders.Fuse()
    tok.add_special_tokens([EOS])
    tok.save(str(path))


def _native(folder: Path, arch: str, seed: int = 0) -> tuple[Path, torch.nn.Module]:
    torch.manual_seed(seed)
    config = ARCHS[arch]()
    model = model_for(config).eval()
    _wake(model)
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(config.to_dict()))
    state = {k: v.contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    save_file(state, str(folder / "model.safetensors"))
    _tokenizer_json(folder / "tokenizer.json")
    return folder, model


@pytest.fixture(params=list(ARCHS))
def native(request, tmp_path):
    return _native(tmp_path / request.param, request.param)


def _ids(tokenizer, text: str) -> torch.Tensor:
    return tokenizer(text, return_tensors="pt").input_ids


def test_logits_are_the_native_models(native):
    folder, ref = native
    model, tokenizer = hf.from_pretrained(folder)
    assert tokenizer.eos_token == EOS and tokenizer.pad_token == EOS
    assert model.config.eos_token_id == 0 and model.config.max_position_embeddings == 64
    ids = _ids(tokenizer, "the tide pool is full of small creatures, and more")
    with torch.no_grad():
        assert torch.equal(model(ids).logits, ref(ids))
        assert torch.equal(model(ids, attention_mask=torch.ones_like(ids)).logits, ref(ids))


def test_padding_gives_each_row_its_own_logits(native):
    folder, ref = native
    model, tokenizer = hf.from_pretrained(folder)
    texts = ["a short one", "a longer line of text than that"]
    for side in ("left", "right"):
        tokenizer.padding_side = side
        batch = tokenizer(texts, return_tensors="pt", padding=True)
        with torch.no_grad():
            logits = model(**batch).logits
            for row, text in enumerate(texts):
                keep = batch.attention_mask[row].bool()
                assert torch.allclose(logits[row, keep], ref(_ids(tokenizer, text))[0], atol=1e-5)
                assert not logits[row, ~keep].any()


def test_generate_is_native_greedy_decoding(native):
    folder, ref = native
    _lossless(folder)
    model, tokenizer = hf.from_pretrained(folder)
    ids = _ids(tokenizer, "the sea")
    # The native model's own greedy decoding, full pass each step, with end-of-text
    # banned as min_new_tokens bans it (a tiny random model can pick it early).
    expected = ids
    with torch.no_grad():
        for _ in range(12):
            logits = ref(expected)[:, -1]
            logits[:, tokenizer.eos_token_id] = float("-inf")
            expected = torch.cat([expected, logits.argmax(-1, keepdim=True)], 1)
    out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=12, min_new_tokens=12,
                         do_sample=False)
    assert torch.equal(out, expected)


def test_labels_give_the_shifted_cross_entropy(native):
    folder, _ = native
    model, tokenizer = hf.from_pretrained(folder)
    ids = _ids(tokenizer, "count the crabs")
    out = model(ids, labels=ids)
    manual = torch.nn.functional.cross_entropy(out.logits[0, :-1], ids[0, 1:])
    assert torch.allclose(out.loss, manual)
    out.loss.backward()  # trainable: Trainer and PEFT train through it
    assert model.model.embed.weight.grad is not None
    with pytest.raises(ValueError, match="longer"):
        model(torch.zeros(1, 65, dtype=torch.long), labels=torch.zeros(1, 65, dtype=torch.long))


def test_loops_reach_the_looped_core(tmp_path):
    folder, ref = _native(tmp_path / "v32", "v3-2")
    model, tokenizer = hf.from_pretrained(folder)
    ids = _ids(tokenizer, "around and around")
    with torch.no_grad():
        assert torch.equal(model(ids, loops=3).logits, ref(ids, loops=3))
        assert not torch.equal(model(ids, loops=3).logits, model(ids).logits)
    out = model.generate(ids, max_new_tokens=4, min_new_tokens=4, do_sample=False, loops=3)
    assert out.shape[1] == ids.shape[1] + 4


@pytest.mark.parametrize("arch", ["v4.1", "v4.2", "v4.2-moe", "v4.2.5", "v4.2.5-moe", "v5"])
def test_loops_reach_v4_x_looped_cores(tmp_path, arch):
    folder, ref = _native(tmp_path / arch, arch)
    model, tokenizer = hf.from_pretrained(folder)
    ids = _ids(tokenizer, "around and around")
    with torch.no_grad():
        assert torch.equal(model(ids, loops=3).logits, ref(ids, loops=3))
        assert not torch.equal(model(ids, loops=3).logits, model(ids).logits)


def test_v4_x_mirrors_its_attention_heads_and_decodes_through_its_own_cache(tmp_path):
    folder, ref = _native(tmp_path / "v42", "v4.2")
    model, tokenizer = hf.from_pretrained(folder)
    assert model.config.num_attention_heads == 4 and model.config.num_hidden_layers == 4
    assert model._cache_reader() is model.model
    out = model(**tokenizer("the tide", return_tensors="pt"), use_cache=True)
    assert isinstance(out.past_key_values, hf.HyperNixCache) and out.past_key_values.tokens() == 8


def test_loops_on_a_v3_model_is_an_error(tmp_path):
    # V3 has no looped core: loops= must fail loudly, not be silently ignored.
    folder, _ = _native(tmp_path / "v3", "v3")
    model, tokenizer = hf.from_pretrained(folder)
    ids = _ids(tokenizer, "around and around")
    with pytest.raises(ValueError, match="loops is for the looped models"):
        model(ids, loops=2)
    with pytest.raises(ValueError, match="loops is for"):
        model.generate(ids, max_new_tokens=2, do_sample=False, loops=2)


def test_from_pretrained_takes_torch_dtype(tmp_path):
    folder, _ = _native(tmp_path / "v3", "v3")
    model, _ = hf.from_pretrained(folder, torch_dtype=torch.bfloat16)
    assert next(model.parameters()).dtype == torch.bfloat16
    with pytest.raises(ValueError, match="not both"):
        hf.from_pretrained(folder, dtype="float32", torch_dtype="float32")


def test_export_reloads_through_auto_classes(native, tmp_path):
    folder, ref = native
    out = hf.export(folder, tmp_path / "exported")
    config = json.loads((out / "config.json").read_text())
    assert config["model_type"] == "hypernix_native"
    assert config["auto_map"]["AutoModelForCausalLM"] == "modeling_hypernix.HyperNixForCausalLM"
    assert "hypernix.wrap.hf" in (out / "modeling_hypernix.py").read_text()
    ids = torch.tensor([[3, 4, 5, 6, 7, 8, 9, 10, 11]])
    with torch.no_grad():
        assert torch.equal(AutoModelForCausalLM.from_pretrained(str(out)).eval()(ids).logits, ref(ids))
        assert torch.equal(hf.load_model(out)(ids).logits, ref(ids))
        remote = AutoModelForCausalLM.from_pretrained(str(out), trust_remote_code=True).eval()
        assert torch.equal(remote(ids).logits, ref(ids))


def test_v3_3_compact_cache_is_still_the_native_models(tmp_path):
    folder, ref = _native(tmp_path / "v33", "v3-3")
    model, tokenizer = hf.from_pretrained(folder)
    ids = _ids(tokenizer, "a compact cache")
    assert torch.equal(model.model.generate(ids, max_new_tokens=6), ref.generate(ids, max_new_tokens=6))


def test_other_models_are_refused_clearly(tmp_path):
    folder = tmp_path / "v2"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"arch": "hypernix0x-v2", "vocab_size": 10}))
    with pytest.raises(ValueError, match="Ministral"):
        hf.load_model(folder)


def test_lm_eval_hf_model_agrees_with_benchies_native_runner(tmp_path):
    pytest.importorskip("lm_eval")
    from lm_eval.api.instance import Instance

    from hypernix.benchie.lmeval import lm_class
    from hypernix.wrap.lmeval import hf_lm

    folder, _ = _native(tmp_path / "v3", "v3")
    pairs = [("the tide", " pool"), ("small", " crabs, and"), ("", "a fish")]
    requests = [Instance("loglikelihood", {}, pair, i) for i, pair in enumerate(pairs)]
    wrapped = hf_lm(str(folder), batch_size=2).loglikelihood(requests)
    native = lm_class()(pretrained=str(folder)).loglikelihood(requests)
    for (a, greedy_a), (b, greedy_b) in zip(wrapped, native, strict=True):
        assert a == pytest.approx(b, abs=1e-4) and greedy_a == greedy_b


def test_cli_generate_export_and_lm_eval_engine(tmp_path, capsys, monkeypatch):
    from hypernix.wrap.cli import main

    folder, ref = _native(tmp_path / "v3", "v3")
    assert main(["generate", str(folder), "the sea", "--max-new-tokens", "5"]) == 0
    assert capsys.readouterr().out.startswith("the sea")
    assert main(["export", str(folder), str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "modeling_hypernix.py").is_file()
    assert main(["generate", str(tmp_path / "v2-missing"), "x"]) == 2

    seen = {}
    monkeypatch.setattr("hypernix.benchie.cli.main", lambda argv: seen.setdefault("argv", argv) and 0)
    main(["lm-eval", str(folder), "--tasks", "arc_easy", "--limit", "5", "--batch-size", "4"])
    assert seen["argv"][:6] == ["lm-eval", str(folder), "--tasks", "arc_easy", "--engine", "hf"]
    assert "--limit" in seen["argv"] and "4" in seen["argv"]


def test_a_tokenizer_without_a_chat_template_gets_the_native_plain_format(tmp_path):
    from hypernix.models.neo_oven import preheat_brewed

    folder, _ = _native(tmp_path / "v3", "v3")
    tokenizer = hf.load_tokenizer(folder)
    messages = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi there"}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    assert text == "system: be brief\nuser: hi there\nassistant: "
    oven = preheat_brewed(folder, device="cpu")
    assert list(oven._format_chat(messages)) == tokenizer(text, add_special_tokens=False).input_ids


def _chatml_tokenizer_json(path: Path) -> None:
    """The test tokenizer with ChatML's turn markers, as a hypernix401 chat model's has (ids 1 and 2)."""
    from tokenizers import Tokenizer

    _tokenizer_json(path)
    tok = Tokenizer.from_file(str(path))
    tok.add_special_tokens(["<|im_start|>", "<|im_end|>"])
    tok.save(str(path))


def test_a_chatml_tokenizer_without_a_template_is_prompted_in_chatml(tmp_path):
    from hypernix.models.neo_oven import preheat_brewed

    folder, _ = _native(tmp_path / "v3", "v3")
    _chatml_tokenizer_json(folder / "tokenizer.json")
    tokenizer = hf.load_tokenizer(folder)
    messages = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi there"}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    assert text == ("<|im_start|>system\nbe brief<|im_end|>\n<|im_start|>user\nhi there<|im_end|>\n"
                    "<|im_start|>assistant\n")
    oven = preheat_brewed(folder, device="cpu")
    assert list(oven._format_chat(messages)) == tokenizer(text, add_special_tokens=False).input_ids


def test_a_chatml_model_stops_at_im_end_and_its_export_keeps_that(tmp_path):
    folder, _ = _native(tmp_path / "v3", "v3")
    _chatml_tokenizer_json(folder / "tokenizer.json")
    tokenizer = hf.load_tokenizer(folder)
    end, eos = tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id
    assert tokenizer.eos_token == EOS                       # padding and plain text still end at <|endoftext|>
    assert hf.load_model(folder).generation_config.eos_token_id == [end, eos]
    out = hf.export(folder, tmp_path / "out")
    template = out / "chat_template.jinja"           # Transformers 5 writes it beside tokenizer_config.json
    saved = template.read_text() if template.is_file() else \
        json.loads((out / "tokenizer_config.json").read_text())["chat_template"]
    assert saved == hf.CHATML_CHAT_TEMPLATE
    assert json.loads((out / "generation_config.json").read_text())["eos_token_id"] == [end, eos]
    reloaded = hf.load_tokenizer(out)
    assert reloaded.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False,
                                        add_generation_prompt=True) == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"


def test_a_tokenizer_without_chatml_markers_stops_at_eos_alone(tmp_path):
    folder, _ = _native(tmp_path / "v3", "v3")
    assert hf.load_model(folder).generation_config.eos_token_id == hf.load_tokenizer(folder).eos_token_id


# -- generate() through the compact cache ------------------------------------------------

def _lossless(folder: Path) -> None:
    """A V3-3 folder's cache made lossless, so cached decoding must equal a full pass."""
    config = json.loads((folder / "config.json").read_text())
    if config["arch"] in LOSSY:
        config["kv_bits"] = 0
        (folder / "config.json").write_text(json.dumps(config))


def _both(model, **kwargs):
    torch.manual_seed(7)
    cached = model.generate(**kwargs, use_cache=True)
    torch.manual_seed(7)
    full = model.generate(**kwargs, use_cache=False)
    return cached, full


def test_cached_generation_equals_the_full_pass(native):
    folder, _ = native
    _lossless(folder)
    model, tokenizer = hf.from_pretrained(folder)
    enc = tokenizer("the tide pool is full of small creatures, and", return_tensors="pt")
    cached, full = _both(model, **enc, max_new_tokens=30, min_new_tokens=30, do_sample=False)
    assert torch.equal(cached, full)
    cached, full = _both(model, **enc, max_new_tokens=12, do_sample=True, top_k=5, temperature=0.9)
    assert torch.equal(cached, full)


def test_cached_generation_shares_the_weights_and_falls_back_where_it_cannot_follow(tmp_path):
    folder, _ = _native(tmp_path / "v3", "v3")
    model, tokenizer = hf.from_pretrained(folder)
    reader = model._cache_reader()
    assert reader.prelude[0].block.tidepool.q_proj.weight.data_ptr() == \
        model.model.blocks[0].tidepool.q_proj.weight.data_ptr()
    enc = tokenizer("the sea and the sand", return_tensors="pt")
    out = model(**enc, use_cache=True)
    assert isinstance(out.past_key_values, hf.HyperNixCache) and out.past_key_values.tokens() == 20
    assert model(**enc).past_key_values is None                      # plain forward: no cache
    # Beams reorder the cache, padding and a context past max_seq_len (64) cannot use it: same results.
    cached, full = _both(model, **enc, max_new_tokens=8, num_beams=2, do_sample=False)
    assert torch.equal(cached, full)
    tokenizer.padding_side = "left"
    batch = tokenizer(["a short one", "a longer line of text"], return_tensors="pt", padding=True)
    rows = model(**batch, use_cache=True).past_key_values       # a padded batch: one cache per row
    assert rows.rows is not None and [rows.tokens(0), rows.tokens(1)] == [11, 21]
    cached, full = _both(model, **batch, max_new_tokens=8, do_sample=False)
    assert torch.equal(cached, full)
    cached, full = _both(model, **enc, max_new_tokens=60, min_new_tokens=60, do_sample=False)
    assert cached.shape[1] == 80 and torch.equal(cached, full)


@pytest.mark.parametrize("arch", ["v3-2", "v4.1", "v4.2", "v4.2.5", "v5"])
def test_cached_generation_with_loops(tmp_path, arch):
    folder, _ = _native(tmp_path / arch, arch)
    _lossless(folder)
    model, tokenizer = hf.from_pretrained(folder)
    enc = tokenizer("around and around", return_tensors="pt")
    cached, full = _both(model, **enc, max_new_tokens=10, min_new_tokens=10, do_sample=False, loops=3)
    assert torch.equal(cached, full)


def test_lm_eval_stops_at_a_special_token_stop_in_a_batch(tmp_path):
    pytest.importorskip("lm_eval")
    from hypernix.wrap.lmeval import hf_lm

    folder, _ = _native(tmp_path / "v3", "v3")
    lm = hf_lm(str(folder), batch_size=2)
    ab, cd = lm.tokenizer("ab").input_ids, lm.tokenizer("cd").input_ids
    lm._stops = [EOS, "Question:"]
    # The end-of-text token is a stop: the text ends there, as Benchie's native runner ends it.
    assert lm.tok_decode(ab + [0] + cd) == "ab"
    assert lm.tok_decode(ab + cd) == "abcd"
    assert lm.tok_decode(ab + [0] + cd, skip_special_tokens=False) == f"ab{EOS}cd"
