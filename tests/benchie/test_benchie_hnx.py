"""Benchie on HyperNix's own models: finding and fetching them, running them in this
process, and lm-eval on them. Nothing here touches the network: the Hub's calls are
replaced, and a fake ``lm_eval`` stands in where the real one is not installed."""
from __future__ import annotations

import json
import shutil
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from hypernix.benchie import hnx, lmeval, models  # noqa: E402
from hypernix.benchie.cli import main  # noqa: E402
from hypernix.models.hnx0xv3 import HyperNix0xV3Config  # noqa: E402
from hypernix.models.hnx0xv3_3 import HyperNix0xV33Config  # noqa: E402
from hypernix.training.brewer import Brewer  # noqa: E402


class _Opaque:
    """A Python object in a checkpoint: loading it needs full unpickling."""


CHARS = list(" abcdefghijklmnopqrstuvwxyz.?:\n0123456789")


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HNX_BREWER_MODELS", raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _brew(folder: Path, cfg_cls=HyperNix0xV3Config, **over) -> Path:
    torch.manual_seed(0)
    base = dict(vocab_size=len(CHARS), d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=64,
                window=8, chunk=4, n_slots=2, slot_dim=16, rope_theta=10_000.0, name=folder.name)
    if cfg_cls is HyperNix0xV33Config:
        base.pop("n_layers")
        base.update(n_prelude=1, n_core=1, n_loops=2, n_coda=0, tool_layer=False)
    b = Brewer(cfg_cls(**{**base, **over}), save_dir=folder)
    b.build()
    b.char_vocab = list(CHARS)
    return b.save()


# -- finding and fetching -------------------------------------------------------------------

def test_resolve_folder_brewed_name_and_env(home, monkeypatch):
    folder = _brew(home / "brewer_models" / "tiny")
    assert hnx.resolve(str(folder)) == folder.resolve()
    assert hnx.resolve("tiny") == folder.resolve()                # brew's own folder, by name
    other = _brew(home / "elsewhere" / "other")
    monkeypatch.setenv("HNX_BREWER_MODELS", str(other.parent))
    assert hnx.resolve("other") == other.resolve()
    (home / "notamodel").mkdir()
    with pytest.raises(ValueError, match="not a HyperNix model folder"):
        hnx.resolve(str(home / "notamodel"))
    with pytest.raises(ValueError, match="not a model folder"):
        hnx.resolve("no such thing at all", download=False)


def test_hub_ids_are_downloaded_once_and_only_the_model_files(home, monkeypatch):
    source = _brew(home / "src" / "nano")
    calls = []

    def snapshot(repo_id, revision, local_dir, allow_patterns, token):
        calls.append((repo_id, revision, tuple(allow_patterns)))
        shutil.copytree(source, local_dir, dirs_exist_ok=True)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    monkeypatch.setattr(hnx, "_remote_config", lambda repo, rev: json.loads((source / "config.json").read_text()))
    for spelling in ("owner/nano", "hf:owner/nano", "https://huggingface.co/owner/nano"):
        folder = hnx.resolve(spelling)
        assert folder == hnx.models_dir() / "owner--nano"
    assert len(calls) == 1 and "model.safetensors" in calls[0][2] and "*.pt" not in calls[0][2]
    assert hnx.resolve("owner/nano@v2") == hnx.models_dir() / "owner--nano@v2"
    assert calls[-1][1] == "v2"


def test_a_refused_download_leaves_nothing_behind(home, monkeypatch):
    import huggingface_hub

    def weights_only(repo_id, revision, local_dir, allow_patterns, token):
        (Path(local_dir) / "model.safetensors").write_bytes(b"x" * 1024)  # no config.json

    monkeypatch.setattr(huggingface_hub, "snapshot_download", weights_only)
    monkeypatch.setattr(hnx, "_remote_config", lambda repo, rev: None)
    monkeypatch.setattr(hnx, "_config_from_checkpoint", lambda repo, rev, dest: (_ for _ in ()).throw(
        ValueError("has no config.json; HYPERNIX_TRUST_PICKLE")))
    with pytest.raises(ValueError, match="HYPERNIX_TRUST_PICKLE"):
        hnx.resolve("owner/beta")
    assert not (hnx.models_dir() / "owner--beta").exists()

    def empty(repo_id, revision, local_dir, allow_patterns, token):
        return None

    monkeypatch.setattr(huggingface_hub, "snapshot_download", empty)
    monkeypatch.setattr(hnx, "_config_from_checkpoint", lambda repo, rev, dest: None)
    with pytest.raises(ValueError, match="not a HyperNix model"):
        hnx.resolve("owner/empty")
    assert not (hnx.models_dir() / "owner--empty").exists()


def test_a_transformers_repo_is_refused_before_any_weights(home, monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda **_: pytest.fail("must not download a model Benchie cannot load"))
    monkeypatch.setattr(hnx, "_remote_config", lambda repo, rev: {"model_type": "qwen2"})
    with pytest.raises(hnx.NotNative) as caught:
        hnx.resolve("owner/a-qwen")
    assert caught.value.repo == "owner/a-qwen" and "qwen2" in caught.value.kind


def test_names_from_the_collection(home, monkeypatch):
    monkeypatch.setattr(hnx, "collection_models",
                        lambda *a, **k: [{"repo": "ray0rf1re/hyperNix.4-nano"}, {"repo": "x/other"}])
    assert hnx.hub_repo("hypernix.4-NANO") == ("ray0rf1re/hyperNix.4-nano", None)
    assert hnx.hub_repo("nothing-like-it") is None
    assert hnx.hub_repo("a/b@main") == ("a/b", "main")


def test_config_recovered_from_a_training_checkpoint(home, monkeypatch):
    dest = home / "dl"
    dest.mkdir()
    import huggingface_hub

    def fetch(repo, filename, revision=None, token=None, local_dir=None):
        path = Path(local_dir) / filename
        torch.save({"config": {"d_model": 8, "n_layers": 1}, "model_state_dict": {}}, path)
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    hnx._config_from_checkpoint("o/r", None, dest)
    assert json.loads((dest / "config.json").read_text()) == {"d_model": 8, "n_layers": 1}
    assert not (dest / "model.pt").exists()                   # the checkpoint is not kept

    def fetch_pickle(repo, filename, revision=None, token=None, local_dir=None):
        path = Path(local_dir) / filename
        torch.save({"config": _Opaque()}, path)
        return str(path)

    other = home / "dl2"
    other.mkdir()
    monkeypatch.delenv("HYPERNIX_TRUST_PICKLE", raising=False)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch_pickle)
    with pytest.raises(ValueError, match="HYPERNIX_TRUST_PICKLE"):
        hnx._config_from_checkpoint("o/r", None, other)
    assert not (other / "model.pt").exists() and not (other / "config.json").exists()


def test_collection_listing_says_what_runs_where(home, monkeypatch):
    import huggingface_hub

    class Item:
        def __init__(self, item_id):
            self.item_id, self.item_type = item_id, "model"

    class Api:
        def __init__(self, token=None):
            pass

        def get_collection(self, slug):
            return types.SimpleNamespace(items=[Item("o/v3"), Item("o/qwen"), Item("o/bare"), Item("o/empty")])

        def list_repo_files(self, repo):
            return {"o/bare": [".gitattributes", "model.safetensors"], "o/empty": [".gitattributes"]}[repo]

    configs = {"o/v3": {"arch": "hypernix0x-v3", "name": "v3"}, "o/qwen": {"model_type": "qwen2"}}
    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(hnx, "_remote_config", lambda repo, rev: configs.get(repo))
    found = {m["repo"]: m for m in hnx.collection_models()}
    assert found["o/v3"]["native"] and found["o/v3"]["runs"] == "benchie"
    assert found["o/qwen"]["runs"] == "lm-eval (transformers)"
    assert found["o/bare"]["kind"].startswith("weights only")
    assert found["o/empty"]["kind"] == "empty"


# -- running ------------------------------------------------------------------------------

@pytest.fixture
def runner(home):
    return hnx.HyperNixRunner(str(_brew(home / "m")), device="cpu")


def test_char_vocabulary_models_read_text(runner):
    ids = runner.encode("abc ZZ")                      # unknown characters are dropped, as llama.cpp does
    assert runner.decode(ids) == "abc "
    assert runner.eot_id == runner.encode("\n")[0]     # no EOS in a character vocabulary


def test_loglikelihood_is_the_models_own(runner):
    ctx, cont = runner.encode("the cat"), runner.encode(" sat.")
    value, greedy = runner.loglikelihood(ctx, cont)
    with torch.no_grad():
        logits = runner.oven.model(torch.tensor([ctx + cont]))["logits"][0]
    logp = torch.log_softmax(logits.float(), -1)
    expected = sum(float(logp[len(ctx) - 1 + i, t]) for i, t in enumerate(cont))
    assert value == pytest.approx(expected, abs=1e-5)
    assert isinstance(greedy, bool)
    assert runner.loglikelihood(ctx, []) == (0.0, True)


def test_rolling_loglikelihood_windows_add_up(home):
    r = hnx.HyperNixRunner(str(_brew(home / "w")), device="cpu", max_length=8)
    tokens = r.encode("abcdefghijklmnopqrst")          # 20 tokens, windows of 8
    with torch.no_grad():
        expected = 0.0
        for start in range(0, len(tokens), 8):
            piece = tokens[start:start + 8]
            context = ([r.eot_id] + tokens)[: start + 1][-(9 - len(piece)):]
            expected += r.loglikelihood(context, piece)[0]
    assert r.rolling_loglikelihood(tokens) == pytest.approx(expected)
    short = hnx.HyperNixRunner(str(_brew(home / "w2")), device="cpu")
    toks = short.encode("hello")
    assert short.rolling_loglikelihood(toks) == pytest.approx(short.loglikelihood([short.eot_id], toks)[0])


def test_generation_stops_and_v3_3_decodes_through_its_cache(home):
    r = hnx.HyperNixRunner(str(_brew(home / "g")), device="cpu")
    free = r.generate(r.encode("abc"), max_tokens=12)
    assert len(r.encode(free)) <= 12
    if free:
        stop = free[len(free) // 2]
        assert stop not in r.generate(r.encode("abc"), max_tokens=12, stop=[stop])
    v33 = hnx.HyperNixRunner(str(_brew(home / "v33", HyperNix0xV33Config, kv_bits=0)), device="cpu")
    assert callable(getattr(v33.inner, "new_cache", None))
    looped = hnx.HyperNixRunner(str(home / "v33"), device="cpu", loops=2)
    prompt = v33.encode("abc")
    # The cached decode (default loops) and the recomputing one (loops given) agree.
    assert v33.generate(prompt, max_tokens=6) == looped.generate(prompt, max_tokens=6)


def test_the_hypernix_backend(home):
    folder = _brew(home / "b")
    model = models.open_model({"backend": "hypernix", "source": str(folder), "max_tokens": 4, "device": "cpu"})
    reply = model.ask([{"role": "user", "content": "hi"}])
    assert not reply.error and reply.tokens is not None and reply.tokens <= 4
    assert model.describe()["backend"] == "hypernix" and model.describe()["runtime"] == "torch"
    model.close()                                       # nothing to stop in-process
    with pytest.raises(ValueError, match="needs a source"):
        models.open_model({"backend": "hypernix"})
    with pytest.raises(ValueError, match="torch or server"):
        models.HyperNixModel(str(folder), runtime="gpu")


def test_server_runtime_starts_and_stops_hyperlinks_runner(home, monkeypatch):
    folder = _brew(home / "s")
    events = []

    class FakeRunner:
        def __init__(self, port):
            events.append(("init", port))

        def load(self, path, model_id, backend):
            events.append(("load", Path(path), model_id, backend))
            placement = types.SimpleNamespace(to_dict=lambda: {"gpu_layers": 0})
            return types.SimpleNamespace(model_id=model_id, base_url="http://127.0.0.1:9/v1",
                                         path=str(path), placement=placement)

        def unload(self):
            events.append(("unload",))

    import hypernix.hyperlink.managed as managed

    monkeypatch.setattr(managed, "ManagedRunner", FakeRunner)
    model = models.HyperNixModel(str(folder), runtime="server", device="cpu")
    assert events[1][1] == folder.resolve() and events[1][2] == "s" and events[1][3] == "cpu"
    assert model.describe()["runtime"] == "server"
    model.close()
    model.close()
    assert events.count(("unload",)) == 1


def test_cli_run_with_hnx(home, capsys):
    folder = _brew(home / "c")
    bench = home / "qa.jsonl"
    bench.write_text("\n".join(json.dumps({"q": f"what is {i}?", "a": str(i)}) for i in range(3)) + "\n")
    assert main(["run", f"hf:{bench}", "--question", "q", "--answer", "a", "--hnx", str(folder),
                 "--device", "cpu", "--max-tokens", "4", "--limit", "2"]) == 0
    out = capsys.readouterr().out
    assert "on c:" in out and "(done)" in out


# -- lm-eval ------------------------------------------------------------------------------

@pytest.fixture
def fake_lm_eval(monkeypatch):
    """Enough of lm_eval's API for the adapter, when the real package is not installed."""
    registry: dict[str, type] = {}
    package = types.ModuleType("lm_eval")
    package.__version__ = "fake"
    api, api_model, api_registry = (types.ModuleType(n) for n in ("lm_eval.api", "lm_eval.api.model",
                                                                     "lm_eval.api.registry"))

    class LM:
        def __init__(self):
            pass

    def register_model(*names):
        def deco(cls):
            for n in names:
                registry[n] = cls
            return cls
        return deco

    api_model.LM = LM
    api_registry.register_model = register_model
    utils = types.ModuleType("lm_eval.utils")
    utils.simple_parse_args_string = lambda s: dict(p.split("=", 1) for p in s.split(",") if p)
    calls: list[dict] = []

    def simple_evaluate(model, **kwargs):
        calls.append({"model": model, **kwargs})
        return {"results": {"arc_easy": {"acc,none": 0.5, "acc_stderr,none": 0.1, "acc_norm,none": 0.25,
                                         "acc_norm_stderr,none": 0.05, "alias": "arc_easy"}},
                "n-samples": {"arc_easy": {"effective": 8}}, "configs": {"arc_easy": {}},
                "versions": {"arc_easy": 1.0}}

    package.simple_evaluate = simple_evaluate
    package.calls = calls
    package.registry = registry
    for name, module in {"lm_eval": package, "lm_eval.api": api, "lm_eval.api.model": api_model,
                         "lm_eval.api.registry": api_registry, "lm_eval.utils": utils,
                         "lm_eval.models": types.ModuleType("lm_eval.models")}.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(lmeval, "_LM_CLASS", None)
    return package


def test_the_lm_eval_adapter(home, fake_lm_eval):
    folder = _brew(home / "l")
    cls = lmeval.lm_class()
    assert fake_lm_eval.registry["hypernix"] is cls
    lm = cls.create_from_arg_string(f"pretrained={folder},max_gen_toks=5", {"device": "cpu", "batch_size": 4})
    req = types.SimpleNamespace
    ll = lm.loglikelihood([req(args=("the cat", " sat")), req(args=("", "abc")), req(args=("x  ", "y"))])
    assert len(ll) == 3 and all(isinstance(v, float) and isinstance(g, bool) for v, g in ll)
    context, cont = lm._pair("the cat ", "sat")          # trailing spaces move to the continuation
    assert lm.runner.decode(cont) == " sat" and lm.runner.decode(context) == "the cat"
    assert lm._pair("", "ab")[0] == [lm.runner.eot_id]
    rolled = lm.loglikelihood_rolling([req(args=("abc def",))])
    assert rolled[0] == pytest.approx(lm.runner.rolling_loglikelihood(lm.runner.encode("abc def")))
    gen = lm.generate_until([req(args=("abc", {"until": "\n", "max_gen_toks": 3}))])
    assert len(gen) == 1 and "\n" not in gen[0]


def test_lm_eval_runs_are_benchie_runs(home, fake_lm_eval, capsys):
    folder = _brew(home / "e")
    assert main(["lm-eval", str(folder), "--tasks", "arc_easy", "--limit", "8", "--device", "cpu"]) == 0
    out = capsys.readouterr().out
    assert "lm-eval:arc_easy on e: acc_norm,none = 0.2500" in out
    call = fake_lm_eval.calls[0]
    assert call["tasks"] == ["arc_easy"] and call["limit"] == 8
    from hypernix.benchie import runner

    runs = runner.list_runs()
    assert runs[0]["benchmark"] == "lm-eval:arc_easy" and runs[0]["summary"]["accuracy"] == 0.25
    assert runs[0]["summary"]["ci95"] == [round(0.25 - 1.96 * 0.05, 6), round(0.25 + 1.96 * 0.05, 6)]
    assert runner.local_leaderboard("lm-eval:arc_easy")[0]["model"] == "e"
    assert main(["leaderboard", "lm-eval:arc_easy"]) == 0
    assert (runner.runs_dir() / runs[0]["id"] / "lm_eval.json").is_file()


def test_lm_eval_hands_transformers_models_to_its_hf_model(home, fake_lm_eval, monkeypatch):
    def refuse(source, **_):
        raise hnx.NotNative("o/qwen", "main", "not native (qwen2)")

    monkeypatch.setattr(hnx, "resolve", refuse)
    records = lmeval.run("o/qwen", ["arc_easy"], device="cpu", root=home / "runs")
    call = fake_lm_eval.calls[0]
    assert call["model"] == "hf" and call["model_args"]["pretrained"] == "o/qwen"
    assert call["model_args"]["revision"] == "main"
    assert records[0]["model"]["backend"] == "lm-eval hf"


def test_primary_metric_preference():
    assert lmeval.primary_metric({"acc,none": 0.4, "acc_norm,none": 0.3, "acc_norm_stderr,none": 0.1}) == (
        "acc_norm,none", 0.3, 0.1)
    assert lmeval.primary_metric({"exact_match,strict-match": 0.2})[0] == "exact_match,strict-match"
    assert lmeval.primary_metric({"alias": "x"}) is None


def test_missing_lm_eval_is_a_clear_error(home, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "lm_eval", None)
    monkeypatch.setattr(lmeval, "_LM_CLASS", None)
    assert main(["lm-eval", "x", "--tasks", "arc_easy"]) == 2
    assert "pip install" in capsys.readouterr().err


def test_with_the_real_lm_eval(home):
    """The registry keeps lm-eval's own models once ``hypernix`` is added."""
    real = pytest.importorskip("lm_eval")
    from lm_eval.api.registry import get_model

    monkeypatch_cls = lmeval.lm_class()
    assert get_model("hypernix") is monkeypatch_cls
    assert get_model("hf").__name__ == "HFLM"
    assert real.simple_evaluate
