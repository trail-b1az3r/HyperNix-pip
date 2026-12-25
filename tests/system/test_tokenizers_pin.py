"""tokenizers 1.0 broke fresh installs, so HyperNix keeps it below 1.

tokenizers 1.0.0 rewrote its Python API: ``Tokenizer.encode``,
``decode`` and ``get_vocab_size``, the ``trainers`` module and
``pre_tokenizers.ByteLevel`` are gone. A fresh environment that picked
it up (``pip install hypernix tokenizers``, or anything that installs
tokenizers without the transformers cap) failed every vocab, Strife and
Brewer path with an AttributeError or ImportError. These tests hold
every place HyperNix names tokenizers to ``<1`` and check that a 1.x
install is reported in plain words instead.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from hypernix.system import deps, doctor

tomllib = pytest.importorskip("tomllib")

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "hypernix"


def _upper_bound_is_below_1(spec: str) -> bool:
    return re.search(r"<\s*1(\.0)*\s*($|[,;])", spec) is not None


def test_the_shared_spec_stays_below_1():
    assert deps.TOKENIZERS_SPEC.startswith("tokenizers")
    assert _upper_bound_is_below_1(deps.TOKENIZERS_SPEC)


@pytest.mark.parametrize("extra", ["train", "wrap"])
def test_the_extras_that_pull_transformers_cap_tokenizers(extra):
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    specs = [s for s in project["optional-dependencies"][extra] if s.startswith("tokenizers")]
    assert specs, f"the {extra} extra should name tokenizers so it stays below 1"
    assert all(_upper_bound_is_below_1(s) for s in specs)


def test_doctor_fix_installs_the_capped_spec():
    specs = [s for s in doctor._OPTIONAL_DEPS if s.startswith("tokenizers")]
    assert specs == [deps.TOKENIZERS_SPEC]


def test_no_source_file_asks_for_an_uncapped_tokenizers():
    """A literal like "tokenizers>=0.20" with no "<1" would install 1.x."""
    literal = re.compile(r"""["']tokenizers\s*(?:[<>=!~][^"']*)?["']""")
    offenders = []
    for path in SRC.rglob("*.py"):
        for m in literal.finditer(path.read_text(encoding="utf-8", errors="replace")):
            if not _upper_bound_is_below_1(m.group(0).strip("\"'")):
                offenders.append(f"{path.relative_to(ROOT)}: {m.group(0)}")
    # A bare "tokenizers" (a module name for reload or import) is fine.
    offenders = [o for o in offenders if not o.endswith(("\"tokenizers\"", "'tokenizers'"))]
    assert offenders == []


@pytest.mark.parametrize("version,broken", [
    ("0.20.0", False), ("0.23.3", False), ("1.0.0rc6", True), ("1.0.0", True), ("1.2.1", True),
])
def test_a_1x_install_is_reported_in_plain_words(monkeypatch, version, broken):
    monkeypatch.setattr(deps, "_pkg_version", lambda name: version)
    problem = deps.tokenizers_problem()
    if broken:
        assert problem is not None and version in problem and deps.TOKENIZERS_SPEC in problem
        with pytest.raises(ImportError, match="needs tokenizers 0.x"):
            deps.require_tokenizers()
        ok, message = doctor._check_tokenizers()
        assert not ok and deps.TOKENIZERS_SPEC in message
    else:
        assert problem is None
        deps.require_tokenizers()


def test_no_tokenizers_installed_is_not_a_problem(monkeypatch):
    def missing(name):
        raise deps.PackageNotFoundError(name)

    monkeypatch.setattr(deps, "_pkg_version", missing)
    assert deps.tokenizers_problem() is None
    deps.require_tokenizers()


def test_the_vocab_loader_refuses_tokenizers_1x_with_the_fix(monkeypatch):
    from hypernix import vocab

    monkeypatch.setattr(deps, "_pkg_version", lambda name: "1.0.0")
    with pytest.raises(ImportError, match=re.escape(deps.TOKENIZERS_SPEC)):
        vocab.load_hnx47847()
