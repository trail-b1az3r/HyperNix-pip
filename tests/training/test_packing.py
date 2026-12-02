"""Packed variable-length training batches."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from hypernix.training.packing import PackedBatch, pack_sequences  # noqa: E402


def test_pack_sequences_builds_boundaries_and_next_token_labels():
    packed = pack_sequences([[1, 2, 3], [4, 5], [6, 7, 8, 9]])

    assert isinstance(packed, PackedBatch)
    assert packed.input_ids.tolist() == [[1, 2, 3, 4, 5, 6, 7, 8, 9]]
    assert packed.cu_seqlens.tolist() == [0, 3, 5, 9]
    assert packed.max_seqlen == 4
    assert packed.n_sequences == 3
    assert packed.total_tokens == 9
    assert packed.position_ids.tolist() == [[0, 1, 2, 0, 1, 0, 1, 2, 3]]

    # Labels predict the next token *inside* a document; each document's
    # final position is -100 so no boundary is learned.
    assert packed.labels.tolist() == [[2, 3, -100, 5, -100, 7, 8, 9, -100]]


def test_pack_sequences_accepts_tensors_and_moves_to_device():
    packed = pack_sequences(
        [torch.tensor([10, 11, 12]), torch.tensor([20, 21])], device="cpu"
    )
    assert packed.input_ids.dtype == torch.long
    assert packed.labels.tolist() == [[11, 12, -100, 21, -100]]


def test_pack_sequences_rejects_short_and_empty_input():
    with pytest.raises(ValueError):
        pack_sequences([])
    with pytest.raises(ValueError):
        pack_sequences([[1]])
    with pytest.raises(ValueError):
        pack_sequences([torch.tensor([], dtype=torch.long)])


def test_as_model_kwargs_turns_off_the_global_shift():
    packed = pack_sequences([[1, 2], [3, 4]])
    kwargs = packed.as_model_kwargs()
    assert kwargs["shift_labels"] is False
    assert kwargs["cu_seqlens"] is packed.cu_seqlens
    assert kwargs["position_ids"] is packed.position_ids
    assert kwargs["max_seqlen"] == 2


def test_packed_batch_to_is_immutable_and_returns_a_new_batch():
    packed = pack_sequences([[1, 2], [3, 4]])
    moved = packed.to("cpu")
    assert moved is not packed
    assert moved.input_ids.tolist() == packed.input_ids.tolist()
