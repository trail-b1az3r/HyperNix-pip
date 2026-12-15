"""The trainable .pte HyperLink's on-device ExecuTorch fine-tuning runs."""
from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("executorch.exir")
runtime = pytest.importorskip("executorch.runtime")

from hypernix.hyperlink.executorch_export import (  # noqa: E402
    FORMAT,
    ExportError,
    export_trainable,
    read_weights,
    sidecar,
    write_tokens,
)


class TinyLM(torch.nn.Module):
    def __init__(self, vocab: int = 48, dim: int = 24, tie: bool = True) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, dim)
        self.norm = torch.nn.LayerNorm(dim)
        self.head = torch.nn.Linear(dim, vocab, bias=False)
        if tie:
            self.head.weight = self.embed.weight

    def forward(self, ids):
        return (self.head(self.norm(torch.tanh(self.embed(ids)))),)


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    torch.manual_seed(0)
    model = TinyLM()
    out = tmp_path_factory.mktemp("et") / "tiny.pte"
    meta = export_trainable(model, out, seq_len=12)
    program = runtime.Runtime.get().load_program(str(out))
    return model, out, meta, program


def test_sidecar_describes_the_methods_and_the_weights(exported):
    model, out, meta, _ = exported
    assert json.loads(sidecar(out).read_text()) == meta
    assert meta["format"] == FORMAT
    assert meta["seq_len"] == 12 and meta["vocab_size"] == 48
    assert [p["name"] for p in meta["params"]] == ["embed.weight", "norm.weight", "norm.bias", "head.weight"]
    assert meta["untied"] == ["head.weight"]
    assert meta["num_params"] == 48 * 24 * 2 + 24 * 2


def test_forward_matches_pytorch(exported):
    model, _, _, program = exported
    params = list(program.load_method("init_params").execute([]))
    ids = torch.randint(0, 48, (1, 12), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        want = model(ids)[0]
    got = program.load_method("forward").execute([ids, *params])[0]
    assert (got - want).abs().max().item() < 1e-5


def test_train_step_lowers_the_loss_and_round_trips(exported, tmp_path):
    _, _, meta, program = exported
    params = list(program.load_method("init_params").execute([]))
    gen = torch.Generator().manual_seed(2)
    ids = torch.randint(0, 48, (1, 12), generator=gen)
    targets = torch.randint(0, 48, (1, 12), generator=gen)
    step = program.load_method("train_step")
    losses = []
    for _ in range(40):
        out = step.execute([ids, targets, torch.tensor(0.5), *params])
        losses.append(float(out[0]))
        params = list(out[1:])
    assert losses[-1] < losses[0] * 0.5

    # What the app saves: every parameter, flat, float32, in order.
    flat = np.concatenate([p.numpy().ravel() for p in params]).astype("<f4")
    weights = tmp_path / "tiny.weights"
    flat.tofile(weights)
    state = read_weights(meta, weights)
    assert set(state) == {"embed.weight", "norm.weight", "norm.bias"}
    tied = TinyLM()
    tied.load_state_dict(state, strict=False)
    assert torch.equal(tied.embed.weight, params[0])


def test_read_weights_refuses_the_wrong_size(exported, tmp_path):
    _, _, meta, _ = exported
    bad = tmp_path / "bad.weights"
    np.zeros(5, dtype="<f4").tofile(bad)
    with pytest.raises(ExportError):
        read_weights(meta, bad)


def test_write_tokens_is_little_endian_int32(tmp_path):
    out = tmp_path / "data.tokens"
    assert write_tokens([1, 2, 300000], out) == 3
    assert np.fromfile(out, dtype="<i4").tolist() == [1, 2, 300000]


def test_seq_len_must_hold_a_target(tmp_path):
    with pytest.raises(ExportError):
        export_trainable(TinyLM(), tmp_path / "x.pte", seq_len=1)
