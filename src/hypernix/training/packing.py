"""Packed variable-length sequences for training.

A packed batch is one long token stream plus ``cu_seqlens``: the
cumulative lengths of the documents inside it.  Attention that knows
those boundaries (the legacy varlen kernel, or the block-diagonal SDPA
fallback) never lets one document attend to another, so packing does not
change what the model is allowed to see.

The labels are prepared here rather than by shifting the whole packed
tensor: a shift across a document boundary would train the model to
predict the first token of the next document from the last token of the
previous one.  Each document's final label is therefore ``-100``.

Usage::

    from hypernix.training.packing import pack_sequences

    packed = pack_sequences([tokens_a, tokens_b, tokens_c], device="cuda")
    out = model(packed.input_ids, labels=packed.labels,
                cu_seqlens=packed.cu_seqlens,
                max_seqlen=packed.max_seqlen,
                shift_labels=False)

``shift_labels=False`` is required: the labels here are already the
next-token targets for each position.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch

__all__ = ["PackedBatch", "pack_sequences"]


@dataclass(frozen=True)
class PackedBatch:
    """One packed training batch.

    ``input_ids`` and ``labels`` are ``(1, total_tokens)``.  ``labels`` is
    ``-100`` at the final position of each document.  ``position_ids``
    restart at zero for every document, which is what RoPE expects when
    several documents share one stream.
    """

    input_ids: torch.Tensor
    labels: torch.Tensor
    cu_seqlens: torch.Tensor
    max_seqlen: int
    n_sequences: int
    position_ids: torch.Tensor

    @property
    def total_tokens(self) -> int:
        return int(self.input_ids.numel())

    def to(self, device: torch.device | str) -> PackedBatch:
        return PackedBatch(
            input_ids=self.input_ids.to(device),
            labels=self.labels.to(device),
            cu_seqlens=self.cu_seqlens.to(device),
            max_seqlen=self.max_seqlen,
            n_sequences=self.n_sequences,
            position_ids=self.position_ids.to(device),
        )

    def as_model_kwargs(self) -> dict[str, object]:
        """The keyword arguments the native model's ``forward`` expects."""
        return {
            "input_ids": self.input_ids,
            "labels": self.labels,
            "cu_seqlens": self.cu_seqlens,
            "max_seqlen": self.max_seqlen,
            "position_ids": self.position_ids,
            "shift_labels": False,
        }


def _as_ids(sequence: Iterable[int] | torch.Tensor) -> torch.Tensor:
    if isinstance(sequence, torch.Tensor):
        ids = sequence.detach().reshape(-1).to(dtype=torch.long, device="cpu")
    else:
        ids = torch.as_tensor(list(sequence), dtype=torch.long)
    if ids.numel() == 0:
        raise ValueError("pack_sequences cannot pack an empty sequence")
    return ids


def pack_sequences(
    sequences: Iterable[Iterable[int] | torch.Tensor],
    *,
    device: torch.device | str | None = None,
) -> PackedBatch:
    """Pack token sequences into one batch with document boundaries.

    Every sequence must contain at least two tokens, because a one-token
    document has no next-token target to learn from.
    """
    ids = [_as_ids(seq) for seq in sequences]
    if not ids:
        raise ValueError("pack_sequences needs at least one sequence")
    for index, sequence in enumerate(ids):
        if sequence.numel() < 2:
            raise ValueError(
                f"sequence {index} has {sequence.numel()} token(s); packing needs at "
                "least two so there is a next-token label"
            )

    lengths = [int(sequence.numel()) for sequence in ids]
    cu = torch.zeros(len(lengths) + 1, dtype=torch.int32)
    cu[1:] = torch.tensor(lengths, dtype=torch.int32).cumsum(0)

    input_ids = torch.cat(ids, dim=0).unsqueeze(0)
    labels = torch.full_like(input_ids, -100)
    position_ids = torch.cat(
        [torch.arange(int(sequence.numel()), dtype=torch.long) for sequence in ids]
    ).unsqueeze(0)
    start = 0
    for sequence in ids:
        end = start + int(sequence.numel())
        # Position t predicts t+1 inside this document; the last position
        # has no in-document target.
        labels[0, start:end - 1] = input_ids[0, start + 1:end]
        start = end

    packed = PackedBatch(
        input_ids=input_ids,
        labels=labels,
        cu_seqlens=cu,
        max_seqlen=max(lengths),
        n_sequences=len(lengths),
        position_ids=position_ids,
    )
    return packed.to(device) if device is not None else packed
