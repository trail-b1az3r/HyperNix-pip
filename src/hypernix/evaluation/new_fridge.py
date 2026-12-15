"""new_fridge — graphing and analytics.

A thin wrapper around matplotlib that stays out of the import path
until actually called. matplotlib is not a hypernix dependency; the
first plotting call uses :func:`hypernix.deps.ensure` to pull it in
on demand (respecting ``HYPERNIX_AUTO_INSTALL=0``).

Three entry points cover 90% of the job:

* :func:`parse_training_log` — extract ``(step, loss)`` pairs from the
  stdout that :func:`hypernix.train.train` prints.
* :func:`plot_loss_curve` — save a PNG of the loss curve.
* :func:`plot_score_distribution` — histogram of judge scores.

Each plotting function accepts an ``out_path``; no GUI is ever opened.
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hypernix.system import deps

_LOG_LINE_RE = re.compile(
    r"step\s+(\d+)\s*/\s*\d+.*?\b(?:loss|train_loss)\s*[=:]\s*([-+0-9.eE]+)",
    re.IGNORECASE,
)


def parse_training_log(text: str) -> list[tuple[int, float]]:
    """Parse legacy console logs and full-trainer JSONL metrics."""
    pairs: list[tuple[int, float]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError:
            record = None
        if isinstance(record, dict) and "step" in record:
            value = record.get("train_loss", record.get("loss"))
            try:
                step, loss = int(record["step"]), float(value)
            except (TypeError, ValueError):
                pass
            else:
                if step >= 0 and math.isfinite(loss):
                    pairs.append((step, loss))
                continue
        for match in _LOG_LINE_RE.finditer(line):
            try:
                step, loss = int(match.group(1)), float(match.group(2))
            except ValueError:
                continue
            if step >= 0 and math.isfinite(loss):
                pairs.append((step, loss))
    return pairs


class _FilePlots:
    """Figures drawn straight to a file, with no pyplot.

    pyplot picks a GUI backend on first use -- Tk on Windows -- and a
    Python without a working Tk then cannot write a PNG at all. These
    plots only ever go to disk, so they never need one.
    """

    def __init__(self, figure_cls: Any) -> None:
        self._figure = figure_cls

    def subplots(self, figsize: tuple[float, float]) -> tuple[Any, Any]:
        fig = self._figure(figsize=figsize)
        return fig, fig.subplots()

    @staticmethod
    def close(fig: Any) -> None:
        """Nothing to release: the figure was never registered with pyplot."""


def _load_matplotlib() -> Any:
    """File-only plotting, installing matplotlib if needed."""
    try:
        from matplotlib.figure import Figure  # type: ignore
        return _FilePlots(Figure)
    except ModuleNotFoundError:
        deps.ensure(["matplotlib>=3.7"], reimport=["matplotlib", "matplotlib.pyplot"])
        from matplotlib.figure import Figure  # type: ignore
        return _FilePlots(Figure)


def plot_loss_curve(
    pairs: Sequence[tuple[int, float]],
    out_path: Path | str,
    *,
    title: str = "Training loss",
) -> Path:
    """Save a loss curve as a PNG. Returns the path written."""
    if not pairs:
        raise ValueError("pairs must contain at least one point")
    if any(step < 0 or not math.isfinite(float(loss)) for step, loss in pairs):
        raise ValueError("steps must be nonnegative and losses must be finite")
    plt = _load_matplotlib()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    steps = [s for s, _ in pairs]
    losses = [loss for _, loss in pairs]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(steps, losses, marker="o")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out


def plot_score_distribution(
    scores: Sequence[float],
    out_path: Path | str,
    *,
    title: str = "Judge score distribution",
    bins: int = 20,
) -> Path:
    """Histogram of judge scores (one pass through a dataset)."""
    values = [float(score) for score in scores]
    if bins < 1:
        raise ValueError("bins must be >= 1")
    if not values or any(not math.isfinite(score) for score in values):
        raise ValueError("scores must contain at least one finite value")
    plt = _load_matplotlib()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(values, bins=bins, edgecolor="black")
    ax.set_xlabel("score")
    ax.set_ylabel("count")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out


def plot_round_losses(
    rounds: Sequence[Sequence[tuple[int, float]]],
    out_path: Path | str,
    *,
    title: str = "Multi-round training loss",
    round_labels: Sequence[str] | None = None,
) -> Path:
    """Plot loss curves for multiple training rounds (e.g. from :mod:`tupperware`)."""
    plt = _load_matplotlib()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    for i, pairs in enumerate(rounds):
        if not pairs:
            continue
        label = round_labels[i] if round_labels and i < len(round_labels) else f"round {i + 1}"
        steps = [s for s, _ in pairs]
        losses = [loss for _, loss in pairs]
        ax.plot(steps, losses, marker="o", markersize=3, label=label)

    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out
