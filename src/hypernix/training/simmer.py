"""hypernix.training.simmer — train slower, on less GPU, without running out of memory.

Turn the heat down: a run that leaves the card mostly free for something
else, or fits in less memory than it would take on its own, and pays for it
in time rather than with an out-of-memory error.

Two dials, usable together:

**GPU use** (``gpu_use=0.5``, ``--gpu-use 50%``). Each step is timed to the
moment the GPU finishes it, then the loop pauses so that the GPU is busy for
about that fraction of the wall-clock time: at 50% a 200 ms step is followed
by 200 ms of nothing. Utilisation (what ``nvidia-smi`` shows) and, with it,
power and heat come down; the run takes ``1 / gpu_use`` times as long.

**VRAM** (``vram_limit="6GiB"``, ``"60%"``, or ``0.6``). Two things together:

1. a hard cap on PyTorch's allocator for this process
   (``torch.cuda.set_per_process_memory_fraction``), so the run cannot take
   more than that whatever it does;
2. **splitting instead of failing**: a step that runs out of memory is
   caught, everything it allocated is released, and the *same* step is run
   again with the batch split into twice as many pieces, each piece's
   gradient accumulated before the optimizer steps. The pieces' losses are
   weighted by their share of the batch, so the gradient is the batch's own
   (exactly, for a loss that is a mean over rows of equal length; dropout's
   random draws differ). It keeps the split that worked for the rest of the
   run, so the cost of finding it is paid once.

A step can be split down to one row. If one row does not fit either,
splitting cannot help, and :class:`SimmerOOM` says what can: activation
checkpointing (``--gradient-checkpointing``), a shorter context, or a higher
limit.

What it does not do: change the card's clocks or power limit (that is
:mod:`hypernix.system.fusebox`, which needs privileges this does not), or
make anything faster. The summary at the end says what it cost.
"""
from __future__ import annotations

import gc
import os
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

__all__ = ["Simmer", "SimmerConfig", "SimmerOOM", "parse_gpu_use", "parse_vram_limit",
           "is_oom", "from_env"]

_UNITS = {"": 1, "b": 1, "k": 1024, "kb": 1000, "kib": 1024, "m": 1024**2, "mb": 1000**2,
          "mib": 1024**2, "g": 1024**3, "gb": 1000**3, "gib": 1024**3, "t": 1024**4,
          "tb": 1000**4, "tib": 1024**4}


class SimmerOOM(RuntimeError):
    """A step does not fit even one row at a time."""


def parse_gpu_use(value: str | float | None) -> float | None:
    """``"50%"``, ``"0.5"`` or ``0.5`` → 0.5; ``None``/``""``/``100%`` → None (off)."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    text = str(value).strip()
    fraction = float(text[:-1]) / 100 if text.endswith("%") else float(text)
    if fraction > 1 and not text.endswith("%"):
        fraction /= 100          # "50" means 50%
    if not 0 < fraction <= 1:
        raise ValueError(f"GPU use {value!r}: give a share between 1% and 100%")
    if fraction < 0.05:
        raise ValueError(f"GPU use {value!r}: below 5% a step would wait twenty times "
                         "longer than it computes; that is not training")
    return None if fraction >= 1 else fraction


def parse_vram_limit(value: str | float | int | None, total: int | None) -> int | None:
    """Bytes from ``"6GiB"``, ``"6G"``, ``"6144MiB"``, ``"60%"``, ``0.6`` (a fraction
    of *total*) or a plain byte count; ``None``/``""`` → None (off)."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, int | float) and not isinstance(value, bool):
        number, unit = float(value), ""
        percent = False
    else:
        match = re.fullmatch(r"\s*([\d.]+)\s*(%|[A-Za-z]*)\s*", str(value))
        if not match:
            raise ValueError(f"VRAM limit {value!r}: give a size (6GiB, 6144MiB) or a share (60%)")
        number, unit = float(match.group(1)), match.group(2).lower()
        percent = unit == "%"
    if percent or (unit == "" and 0 < number <= 1):
        if total is None:
            raise ValueError(f"VRAM limit {value!r} is a share of the card, and there is no card")
        share = number / 100 if percent else number
        if not 0 < share <= 1:
            raise ValueError(f"VRAM limit {value!r}: a share is between 0 and 100%")
        return int(total * share)
    if unit not in _UNITS:
        raise ValueError(f"VRAM limit {value!r}: unknown unit {unit!r}")
    size = int(number * _UNITS[unit])
    if size <= 0:
        raise ValueError(f"VRAM limit {value!r} is not a size")
    return size


def is_oom(exc: BaseException) -> bool:
    """Whether *exc* is running out of memory, on any device PyTorch reports it for."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if isinstance(exc, MemoryError):
        return True
    if isinstance(exc, RuntimeError):
        text = str(exc).lower()
        return ("out of memory" in text or "can't allocate memory" in text
                or "failed to allocate" in text)
    return False


@dataclass
class SimmerConfig:
    gpu_use: float | None = None          # fraction of wall time the GPU is busy
    vram_limit: int | None = None         # bytes
    max_splits: int | None = None         # None: down to one row
    start_splits: int = 1


@dataclass
class _Stats:
    steps: int = 0
    busy: float = 0.0
    slept: float = 0.0
    ooms: int = 0
    retried_rows: int = 0
    splits_history: list[tuple[int, int]] = field(default_factory=list)   # (step, splits)


class Simmer:
    """Run training steps under a GPU-use and a VRAM budget.

    ``simmer.step(rows, loss_fn, zero_grad)`` does a step's forward and
    backward passes: *rows* is a tensor (or a sequence of tensors) whose first
    dimension is the batch, *loss_fn(*pieces)* returns the mean loss of the
    rows it is given, and *zero_grad()* clears the gradients. It returns the
    batch's loss, a float. The optimizer step stays the caller's, after it;
    then ``simmer.pace()`` before the next one.
    """

    def __init__(self, config: SimmerConfig, device: torch.device | str | None = None) -> None:
        self.config = config
        self.device = torch.device(device) if device is not None else (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.splits = max(1, int(config.start_splits))
        self.stats = _Stats()
        self._step_started: float | None = None
        self.cap_fraction: float | None = None
        if config.vram_limit is not None and self.device.type == "cuda":
            total = torch.cuda.get_device_properties(self.device).total_memory
            self.cap_fraction = min(1.0, config.vram_limit / total)
            torch.cuda.set_per_process_memory_fraction(self.cap_fraction, self.device)

    @property
    def active(self) -> bool:
        return self.config.gpu_use is not None or self.config.vram_limit is not None

    # -- memory --------------------------------------------------------------------------

    def _release(self) -> None:
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def step(self, rows: torch.Tensor | Sequence[torch.Tensor],
             loss_fn: Callable[..., torch.Tensor], zero_grad: Callable[[], Any]) -> float:
        tensors = (rows,) if isinstance(rows, torch.Tensor) else tuple(rows)
        n = int(tensors[0].shape[0])
        limit = n if self.config.max_splits is None else min(n, self.config.max_splits)
        self._step_started = time.perf_counter() if self._step_started is None else self._step_started
        while True:
            splits = min(self.splits, n)
            failed = False
            try:
                return self._run(tensors, n, splits, loss_fn, zero_grad)
            except BaseException as exc:  # noqa: BLE001 - re-raised unless it is an OOM
                if not is_oom(exc):
                    raise
                failed = True
            # Outside the except block: the exception, its traceback and
            # the frames holding the attempt's activations are gone now.
            assert failed
            zero_grad()
            self._release()
            self.stats.ooms += 1
            self.stats.retried_rows += n
            if splits >= limit:
                raise SimmerOOM(
                    f"a step does not fit even split {splits} ways"
                    f"{' (one row at a time)' if splits >= n else ''}"
                    f"{self._limit_text()}. Splitting cannot go further: turn on "
                    "activation checkpointing (--gradient-checkpointing), shorten the "
                    "context, or raise the limit.")
            self.splits = min(limit, splits * 2)
            self.stats.splits_history.append((self.stats.steps, self.splits))

    def _limit_text(self) -> str:
        if self.config.vram_limit is None:
            return ""
        return f" within {self.config.vram_limit / 1024**3:.2f} GiB"

    def _run(self, tensors: tuple[torch.Tensor, ...], n: int, splits: int,
             loss_fn: Callable[..., torch.Tensor], zero_grad: Callable[[], Any]) -> float:
        zero_grad()
        total = 0.0
        bounds = [round(i * n / splits) for i in range(splits + 1)]
        for lo, hi in zip(bounds, bounds[1:], strict=False):
            if hi <= lo:
                continue
            piece = [t[lo:hi] for t in tensors]
            loss = loss_fn(*piece)
            weighted = loss * ((hi - lo) / n)
            weighted.backward()
            total += float(weighted.detach())
            del loss, weighted, piece
        return total

    # -- pacing --------------------------------------------------------------------------

    def pace(self, started: float | None = None) -> float:
        """After the optimizer step: wait so the GPU is busy ``gpu_use`` of the time.

        Returns the seconds slept. The step's time is measured to the moment
        the GPU finishes it (a synchronise), since the CPU is ahead of it,
        from the first :meth:`step` call, or from *started* (a
        ``time.perf_counter()`` value) for a loop that does its own steps.
        """
        started, self._step_started = (started if started is not None else self._step_started), None
        self.stats.steps += 1
        if started is None:
            return 0.0
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        busy = time.perf_counter() - started
        self.stats.busy += busy
        use = self.config.gpu_use
        if use is None:
            return 0.0
        wait = busy * (1.0 / use - 1.0)
        if wait > 0:
            time.sleep(wait)
            self.stats.slept += wait
        return wait

    def summary(self) -> str:
        s = self.stats
        parts = [f"simmer: {s.steps} steps"]
        if self.config.gpu_use is not None:
            total = s.busy + s.slept
            share = s.busy / total if total else 1.0
            parts.append(f"GPU busy {share:.0%} of the time (asked {self.config.gpu_use:.0%}), "
                         f"{s.slept:.1f}s spent waiting")
        if self.config.vram_limit is not None:
            parts.append(f"VRAM held to {self.config.vram_limit / 1024**3:.2f} GiB")
        if s.ooms:
            parts.append(f"{s.ooms} out-of-memory step(s) caught and re-run, "
                         f"now split {self.splits} ways")
        elif self.splits > 1:
            parts.append(f"split {self.splits} ways")
        if self.device.type == "cuda":
            parts.append(f"peak {torch.cuda.max_memory_allocated(self.device) / 1024**3:.2f} GiB")
        return "; ".join(parts)


def from_env(gpu_use: str | float | None = None, vram_limit: str | float | None = None,
             device: torch.device | str | None = None) -> Simmer | None:
    """A Simmer from arguments, else ``$HNX_GPU_USE`` / ``$HNX_VRAM_LIMIT``; None when both are off."""
    use = parse_gpu_use(gpu_use if gpu_use is not None else os.environ.get("HNX_GPU_USE"))
    dev = torch.device(device) if device is not None else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    total = torch.cuda.get_device_properties(dev).total_memory if dev.type == "cuda" else None
    raw = vram_limit if vram_limit is not None else os.environ.get("HNX_VRAM_LIMIT")
    if raw not in (None, "") and total is None:
        # No card to cap. Splitting on an OOM still works on a CPU, so a
        # size is kept; a share of a card that is not there is refused.
        limit = parse_vram_limit(raw, None)
    else:
        limit = parse_vram_limit(raw, total)
    if use is None and limit is None:
        return None
    return Simmer(SimmerConfig(gpu_use=use, vram_limit=limit), dev)
