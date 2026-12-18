"""hnx0xv4ximage: Qwen3.8, Qwen4 and LFM3 image encoders on HyperNix0xV4 / V4.1 models.

Nothing is downloaded. Tiny checkpoints laid out like the real repos
(``model.visual.*`` beside ``model.language_model.*`` in sharded files for
Qwen, ``model.vision_tower.*`` and ``model.multi_modal_projector.*`` in one
file for LFM3) are written to disk, and the Hugging Face file system is
replaced by one that reads them and counts the bytes it hands out, so the
tests see that only the encoder is fetched.
"""
from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("PIL")
pytest.importorskip("safetensors")
pytest.importorskip("tokenizers")

from safetensors.torch import load_file, save_file  # noqa: E402

from hypernix.models import hnx0xv4ximage as v4x  # noqa: E402
from hypernix.models import hnx0xv4ximage_cli as cli  # noqa: E402
from hypernix.models import hnx0xv4ximage_encoders as enc  # noqa: E402

QWEN_VC = {"depth": 2, "hidden_size": 32, "hidden_act": "gelu_pytorch_tanh", "intermediate_size": 64,
           "in_channels": 3, "num_heads": 4, "num_position_embeddings": 64, "out_hidden_size": 48,
           "patch_size": 4, "spatial_merge_size": 2, "temporal_patch_size": 2, "deepstack_visual_indexes": []}
LFM3_VC = {"conv_kernel_size": 3, "hidden_size": 32, "in_channels": 3, "intermediate_size": 64,
           "layer_types": ["conv", "full_attention", "conv"], "num_attention_heads": 4, "num_hidden_layers": 3,
           "num_key_value_heads": 2, "norm_eps": 1e-5, "patch_size": 4,
           "rope_parameters": {"rope_theta": 1e6, "rope_type": "axial"}, "spatial_merge_size": 2,
           "temporal_patch_size": 2}
PRE = {"patch_size": 4, "temporal_patch_size": 2, "merge_size": 2, "image_mean": [0.5] * 3, "image_std": [0.5] * 3}


def _qwen_repo(folder, out_hidden=48):
    """A two-shard Qwen-style checkpoint: the vision tower is split across both, next to text weights."""
    torch.manual_seed(1)
    vc = {**QWEN_VC, "out_hidden_size": out_hidden}
    tower = enc.QwenVisionTower(vc)
    vision = {f"model.visual.{k}": v.to(torch.bfloat16) for k, v in tower.state_dict().items()}
    text = {f"model.language_model.layers.{i}.mlp.weight": torch.randn(256, 256).to(torch.bfloat16)
            for i in range(8)}
    keys = sorted(vision)
    shard1 = {**{k: vision[k] for k in keys[::2]}, **dict(list(text.items())[:4])}
    shard2 = {**{k: vision[k] for k in keys[1::2]}, **dict(list(text.items())[4:])}
    folder.mkdir(parents=True)
    save_file(shard1, str(folder / "model-00001-of-00002.safetensors"))
    save_file(shard2, str(folder / "model-00002-of-00002.safetensors"))
    wm = {k: "model-00001-of-00002.safetensors" for k in shard1}
    wm.update({k: "model-00002-of-00002.safetensors" for k in shard2})
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
    (folder / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "vision_config": vc,
                                                    "text_config": {"hidden_size": out_hidden}}))
    (folder / "preprocessor_config.json").write_text(json.dumps(PRE))
    (folder / "LICENSE").write_text("Apache-2.0")
    return vision


def _lfm3_repo(folder):
    torch.manual_seed(2)
    proj = {"downsample_factor": 2, "projector_hidden_size": 40, "projector_bias": True,
            "projector_hidden_act": "gelu", "projector_layer_norm_eps": 1e-6, "text_hidden_size": 24}
    tower = enc.Lfm3VisionTower(LFM3_VC, proj)
    vision = {f"model.{k}": v.to(torch.bfloat16) for k, v in tower.state_dict().items()}
    text = {"model.language_model.embed_tokens.weight": torch.randn(512, 24).to(torch.bfloat16)}
    folder.mkdir(parents=True)
    save_file({**text, **vision}, str(folder / "model.safetensors"))
    (folder / "config.json").write_text(json.dumps({
        "model_type": "lfm3_vl", "downsample_factor": 2, "projector_bias": True, "projector_hidden_act": "gelu",
        "projector_hidden_size": 40, "projector_layer_norm_eps": 1e-6, "vision_config": LFM3_VC,
        "text_config": {"hidden_size": 24}}))
    (folder / "processor_config.json").write_text(json.dumps({"image_processor": PRE}))
    return vision


class _FakeHfFs:
    """HfFileSystem over local folders (``repos[repo_id] = folder``), counting the bytes it reads."""

    repos: dict = {}
    read_bytes = 0

    def __init__(self, token=None):
        pass

    def _local(self, path):
        repo, _, name = path.partition("/")
        owner_rest = name.split("/", 1)
        repo = f"{repo}/{owner_rest[0]}".split("@")[0]
        return self.repos[repo] / owner_rest[1]

    def isfile(self, path):
        return self._local(path).is_file()

    def open(self, path, mode="rb"):
        fh = self._local(path).open(mode)
        cls = type(self)

        class Counting:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                fh.close()

            def read(self, n=-1):
                data = fh.read(n)
                cls.read_bytes += len(data)
                return data

            def seek(self, pos):
                fh.seek(pos)

            def close(self):
                fh.close()

        return Counting()


@pytest.fixture
def fake_hub(monkeypatch):
    import huggingface_hub

    _FakeHfFs.repos = {}
    _FakeHfFs.read_bytes = 0
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", _FakeHfFs)
    return _FakeHfFs


def _image(color, size=(40, 24)):
    from PIL import Image

    return Image.new("RGB", size, color)


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------

def test_the_three_encoders_point_at_released_vision_models():
    assert set(enc.ENCODERS) == {"qwen3.8", "qwen4", "lfm3"}
    assert enc.ENCODERS["qwen3.8"].repo == "Qwen/Qwen3.8-27B"
    assert enc.ENCODERS["qwen4"].repo == "Qwen/Qwen4-35B-A3B"
    assert enc.ENCODERS["lfm3"].repo == "LiquidAI/LFM3-VL-2B"
    assert enc.source("Qwen-3.8").name == "qwen3.8"
    with pytest.raises(enc.EncoderError, match="qwen3.8, qwen4, lfm3"):
        enc.source("clip")


@pytest.mark.parametrize("name", ["qwen3.8", "qwen4"])
def test_download_fetches_only_the_qwen_vision_tensors(tmp_path, fake_hub, name):
    vision = _qwen_repo(tmp_path / "repo")
    fake_hub.repos[enc.ENCODERS[name].repo] = tmp_path / "repo"
    total = sum(p.stat().st_size for p in (tmp_path / "repo").glob("*.safetensors"))
    out = enc.download(name, tmp_path / "eye")
    state = load_file(str(out / enc.ENCODER_WEIGHTS))
    assert set(state) == {k.removeprefix("model.visual.") for k in vision}
    for k, v in vision.items():
        assert torch.equal(state[k.removeprefix("model.visual.")], v)
    assert fake_hub.read_bytes < total / 2             # the text weights were never read
    meta = json.loads((out / enc.ENCODER_FILE).read_text())
    assert (meta["encoder"], meta["family"], meta["out_size"]) == (name, "qwen", 48)
    assert (out / "LICENSE").read_text() == "Apache-2.0"


def test_download_fetches_only_the_lfm3_encoder_and_projector(tmp_path, fake_hub):
    vision = _lfm3_repo(tmp_path / "repo")
    fake_hub.repos["LiquidAI/LFM3-VL-2B"] = tmp_path / "repo"
    out = enc.download("lfm3", tmp_path / "eye")
    state = load_file(str(out / enc.ENCODER_WEIGHTS))
    assert set(state) == {k.removeprefix("model.") for k in vision}
    assert not any("language_model" in k for k in state)
    meta = enc.read_meta(out)
    assert meta["projector"]["text_hidden_size"] == 24 and meta["out_size"] == 24


def test_another_repo_and_a_revision_can_be_named(tmp_path, fake_hub):
    _qwen_repo(tmp_path / "repo", out_hidden=40)
    fake_hub.repos["someone/Qwen4-mirror"] = tmp_path / "repo"
    out = enc.download("qwen4", tmp_path / "eye", repo="someone/Qwen4-mirror", revision="v1")
    meta = enc.read_meta(out)
    assert meta["source_repo"] == "someone/Qwen4-mirror" and meta["revision"] == "v1" and meta["out_size"] == 40


def test_extract_from_a_folder_on_disk(tmp_path):
    _lfm3_repo(tmp_path / "LFM3-VL-2B")
    out = enc.extract(tmp_path / "LFM3-VL-2B", "lfm3", tmp_path / "eye")
    assert enc.load(out).out_size == 24


def test_a_model_with_no_vision_tower_is_refused(tmp_path):
    folder = tmp_path / "text-only"
    folder.mkdir()
    save_file({"model.embed.weight": torch.zeros(4, 4)}, str(folder / "model.safetensors"))
    (folder / "config.json").write_text(json.dumps({"model_type": "qwen3_5_text"}))
    with pytest.raises(enc.EncoderError, match="no vision_config"):
        enc.extract(folder, "qwen4", tmp_path / "eye")


def test_patches_come_in_merge_block_order():
    spec = {"patch_size": 2, "merge_size": 2, "temporal_patch_size": 2, "image_mean": [0, 0, 0],
            "image_std": [1, 1, 1]}
    import numpy as np
    from PIL import Image

    # 8x8 pixels: each 2x2 patch is filled with its own (row, col) index.

    arr = np.zeros((8, 8, 3), dtype=np.uint8)
    for r in range(4):
        for c in range(4):
            arr[2 * r:2 * r + 2, 2 * c:2 * c + 2, 0] = 10 * r
            arr[2 * r:2 * r + 2, 2 * c:2 * c + 2, 1] = 10 * c
    patches, grid = enc.preprocess(Image.fromarray(arr), spec, max_tokens=4, min_tokens=4)
    assert grid == (4, 4)
    rows = (patches[:, 0] * 255 / 10).round().long()                  # first value of channel 0
    cols = (patches[:, 2 * 2 * 2] * 255 / 10).round().long()          # first value of channel 1
    pos = enc.block_positions(4, 4, 2)
    assert torch.equal(rows, pos[:, 0]) and torch.equal(cols, pos[:, 1])
    assert pos[:4].tolist() == [[0, 0], [0, 1], [1, 0], [1, 1]]       # one 2x2 block, then the next


@pytest.mark.parametrize("family", ["qwen", "lfm3"])
def test_an_encoder_gives_one_token_per_merged_block(tmp_path, family):
    if family == "qwen":
        _qwen_repo(tmp_path / "repo")
        out = enc.extract(tmp_path / "repo", "qwen4", tmp_path / "eye")
    else:
        _lfm3_repo(tmp_path / "repo")
        out = enc.extract(tmp_path / "repo", "lfm3", tmp_path / "eye")
    e = enc.load(out)
    patches, grid = enc.preprocess(_image((200, 30, 30), (48, 24)), e.spec, max_tokens=8)
    feats = e.encode(patches, grid)
    assert feats.shape == (e.tokens_for(grid), e.out_size)
    assert torch.isfinite(feats).all()
    # a different picture gives different features
    other = e.encode(*enc.preprocess(_image((30, 30, 200), (48, 24)), e.spec, max_tokens=8))
    assert not torch.allclose(feats, other)


def test_smart_resize_keeps_the_aspect_and_the_bounds():
    h, w = enc.smart_resize(1000, 500, 32, 16 * 1024, 256 * 1024)
    assert h % 32 == 0 and w % 32 == 0 and h * w <= 256 * 1024 and abs(h / w - 2) < 0.2
    assert enc.smart_resize(10, 10, 32, 16 * 1024, 256 * 1024) == (128, 128)


# ---------------------------------------------------------------------------
# V4.x models take embeddings
# ---------------------------------------------------------------------------

TINY_V4 = dict(d_model=32, n_layers=4, n_heads=2, attn_heads=4, n_kv_heads=2, max_seq_len=256, window=16,
               chunk_size=8, ngram_heads=2, ngram_table=101, name="t")


def _v4_model(arch, vocab):
    from hypernix.models import hnx0xv4, hnx0xv4_1

    torch.manual_seed(0)
    if arch == "v4":
        return hnx0xv4.HyperNix0xV4Model(hnx0xv4.HyperNix0xV4Config(vocab_size=vocab, **TINY_V4))
    cfg = hnx0xv4_1.HyperNix0xV41Config(vocab_size=vocab, tide_chunk=4, n_slots=4, kv_bits=0,
                                        **{**TINY_V4, "n_layers": 6})
    return hnx0xv4_1.HyperNix0xV41Model(cfg)


@pytest.mark.parametrize("arch", ["v4", "v4.1"])
def test_inputs_embeds_of_the_token_embeddings_match_the_tokens(arch):
    model = _v4_model(arch, 97).eval()
    ids = torch.randint(1, 97, (1, 21))
    with torch.no_grad():
        a = model(ids)
        b = model(ids, inputs_embeds=model.embed(ids))
        cache = model.new_cache()
        c = torch.cat([model(ids[:, :9], cache=cache, inputs_embeds=model.embed(ids[:, :9]))]
                      + [model(ids[:, i:i + 1], cache=cache) for i in range(9, 21)], 1)
    assert torch.allclose(a, b, atol=1e-5)
    assert torch.allclose(a, c, atol=1e-4)


# ---------------------------------------------------------------------------
# Fused: a V4.x folder with a character tokenizer
# ---------------------------------------------------------------------------

SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|pad|>"]
CHARS = [chr(c) for c in range(32, 127)] + ["\n"]
VOCAB = {t: i for i, t in enumerate(SPECIALS + CHARS)}


def _v4_folder(folder, arch):
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers

    model = _v4_model(arch, len(VOCAB))
    folder.mkdir(parents=True)
    model.cfg.save(folder / "config.json")
    state = {k: v for k, v in model.state_dict().items() if k != "lm_head.weight"}
    save_file({k: v.contiguous() for k, v in state.items()}, str(folder / "model.safetensors"))
    tok = Tokenizer(models.WordLevel(VOCAB, unk_token="<|pad|>"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), "isolated")
    tok.decoder = decoders.Fuse()
    tok.add_special_tokens(SPECIALS)
    tok.save(str(folder / "tokenizer.json"))
    return folder


@pytest.fixture(scope="module")
def squares(tmp_path_factory):
    root = tmp_path_factory.mktemp("squares")
    _image((220, 20, 20)).save(root / "red.png")
    _image((20, 20, 220)).save(root / "blue.png")
    rows = [{"image": "red.png", "prompt": "Colour?", "response": "red"},
            {"image": "blue.png", "prompt": "Colour?", "response": "blue"}]
    (root / "data.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return root


@pytest.mark.parametrize("arch", ["v4", "v4.1"])
def test_a_fused_v4x_model_learns_to_tell_two_images_apart(tmp_path, squares, arch):
    _qwen_repo(tmp_path / "repo")
    eye = enc.extract(tmp_path / "repo", "qwen3.8", tmp_path / "eye")
    text = _v4_folder(tmp_path / "v4", arch)
    model = v4x.fuse(eye, text, max_image_tokens=8)
    before = {k: v.clone() for k, v in model.text_model.state_dict().items()}
    enc_before = {k: v.clone() for k, v in model.encoder.state_dict().items()}
    report = v4x.train(model, squares / "data.jsonl", stage="all", steps=80, lr=3e-3, batch_size=2)
    assert report.last < report.first / 4
    assert model.generate(squares / "red.png", "Colour?", max_new_tokens=6) == "red"
    assert model.generate(squares / "blue.png", "Colour?", max_new_tokens=6) == "blue"
    assert any(not torch.equal(before[k], v) for k, v in model.text_model.state_dict().items())

    out = model.save(tmp_path / "fused")
    again = v4x.load(out)
    assert again.generate(squares / "blue.png", "Colour?", max_new_tokens=6) == "blue"
    assert json.loads((out / "config.json").read_text())["text_arch"].startswith("hypernix0x-v4")
    del enc_before


def test_the_adapter_stage_leaves_the_encoder_and_text_model_alone(tmp_path, squares):
    _lfm3_repo(tmp_path / "repo")
    eye = enc.extract(tmp_path / "repo", "lfm3", tmp_path / "eye")
    model = v4x.fuse(eye, _v4_folder(tmp_path / "v4", "v4"), max_image_tokens=8)
    text = {k: v.clone() for k, v in model.text_model.state_dict().items()}
    vision = {k: v.clone() for k, v in model.encoder.state_dict().items()}
    report = v4x.train(model, squares / "data.jsonl", stage="adapter", steps=5, batch_size=2)
    assert len(report.losses) == 5
    assert all(torch.equal(text[k], v) for k, v in model.text_model.state_dict().items())
    assert all(torch.equal(vision[k], v) for k, v in model.encoder.state_dict().items())


def test_fuse_refuses_a_model_that_is_not_v4x(tmp_path):
    _qwen_repo(tmp_path / "repo")
    eye = enc.extract(tmp_path / "repo", "qwen4", tmp_path / "eye")
    other = tmp_path / "v2"
    other.mkdir()
    (other / "config.json").write_text(json.dumps({"arch": "hypernix0x-v3"}))
    with pytest.raises(v4x.ImageV4Error, match="hnx0xv4ximage is for"):
        v4x.fuse(eye, other)
    with pytest.raises(v4x.ImageV4Error, match="download it first"):
        v4x.fuse("qwen4", other)


def test_the_cli_lists_gets_fuses_and_captions(tmp_path, fake_hub, squares, capsys):
    assert cli.cli_main(["encoders"]) == 0
    assert "Qwen/Qwen4-35B-A3B" in capsys.readouterr().out
    _qwen_repo(tmp_path / "repo")
    fake_hub.repos["Qwen/Qwen4-35B-A3B"] = tmp_path / "repo"
    assert cli.cli_main(["get-encoder", "qwen4", "-o", str(tmp_path / "eye")]) == 0
    text = _v4_folder(tmp_path / "v4", "v4.1")
    assert cli.cli_main(["fuse", str(tmp_path / "eye"), str(text), "-o", str(tmp_path / "f"),
                         "--max-image-tokens", "8", "--device", "cpu"]) == 0
    assert cli.cli_main(["train", str(tmp_path / "f"), "--data", str(squares / "data.jsonl"), "--steps", "2",
                         "--batch-size", "1", "--device", "cpu"]) == 0
    capsys.readouterr()
    assert cli.cli_main(["caption", str(tmp_path / "f"), str(squares / "red.png"), "--max-new-tokens", "2",
                         "--device", "cpu"]) == 0
    assert cli.cli_main(["info", str(tmp_path / "eye")]) == 0
    assert '"encoder": "qwen4"' in capsys.readouterr().out
    assert cli.cli_main(["fuse", str(tmp_path / "nope"), str(text), "-o", str(tmp_path / "g"),
                         "--device", "cpu"]) == 2
