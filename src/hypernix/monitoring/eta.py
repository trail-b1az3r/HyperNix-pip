"""Time left in a training run, from how fast its steps actually go.

The dashboards used to divide the steps left by ``step / elapsed``, where
*elapsed* was how long the dashboard had been open, not how long the run
had been going. Opened at step 5,000, the run looked like 5,000 steps a
second, the ETA read a few seconds, and it then crept up for as long as
the dashboard stayed open (to 50 minutes after 10). A ``throughput=`` in
the log was taken as steps a second too, though most logs mean tokens or
samples.

:class:`EtaEstimator` measures instead. It keeps the times at which the
step went up, from the log's own timestamps where the lines carry them
(so it knows the rate as soon as it opens a log mid-run) and otherwise
from when the dashboard saw each new step. The rate is the steps over the
time across a recent window, pauses included (evaluation, checkpoints),
so the ETA is the time the run will really take at the pace it is going,
not the pace of its fastest stretch. Until it has two steps far enough
apart it says it is measuring rather than guess.
"""
from __future__ import annotations

import math
import re
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any

__all__ = ["EtaEstimate", "EtaEstimator", "apply_eta", "line_time", "steps_per_second_unit"]

# 2026-12-09 14:03:07(.123)(Z|+00:00), 2026-12-09T14:03:07, [14:03:07]
_DATE_TIME = re.compile(
    r"(?P<date>\d{4}-\d{2}-\d{2})[ T](?P<time>\d{2}:\d{2}:\d{2}(?:[.,]\d+)?)(?P<tz>Z|[+-]\d{2}:?\d{2})?")
_CLOCK = re.compile(r"(?:^|[\[\s(])(?P<time>\d{2}:\d{2}:\d{2})(?:[.,]\d+)?(?:[\]\s)]|$)")
_UNIX = re.compile(r"\b(?:ts|time|timestamp)\s*[:=]\s*(?P<ts>1[5-9]\d{8}(?:\.\d+)?)\b", re.IGNORECASE)


def line_time(line: str, *, today: datetime | None = None) -> float | None:
    """The wall-clock time a log line carries, as a Unix time, or None.

    A full date and time is used as written (local time unless it names a
    zone); a bare ``HH:MM:SS`` is taken as today, or yesterday when that
    would be in the future (a run that crossed midnight); ``ts=<unix>``
    as it is.
    """
    m = _UNIX.search(line)
    if m:
        return float(m.group("ts"))
    m = _DATE_TIME.search(line)
    if m:
        text = f"{m.group('date')}T{m.group('time').replace(',', '.')}"
        tz = m.group("tz")
        if tz:
            text += "+00:00" if tz == "Z" else (tz if ":" in tz else f"{tz[:3]}:{tz[3:]}")
        try:
            return datetime.fromisoformat(text).timestamp()
        except ValueError:
            return None
    m = _CLOCK.search(line)
    if m:
        now = today or datetime.now()
        try:
            h, mi, s = (int(x) for x in m.group("time").split(":"))
            t = now.replace(hour=h, minute=mi, second=s, microsecond=0).timestamp()
        except ValueError:
            return None
        return t - 86400 if t > now.timestamp() + 60 else t
    return None


def steps_per_second_unit(unit: str) -> bool:
    """Whether a throughput's unit is steps (iterations) a second, the unit an ETA needs."""
    return unit.strip().lower() in {"it/s", "its/s", "step/s", "steps/s", "s/it", "iter/s"}


@dataclass
class EtaEstimate:
    seconds: float | None              # time left; None while measuring or stalled
    state: str                         # "measuring", "running", "stalled", "done", "unknown"
    steps_per_second: float | None     # the measured rate
    margin_seconds: float | None       # how far the ETA may be off (the pace's spread over the window)
    finishes_at: float | None          # Unix time the run should end


class EtaEstimator:
    """Feed it the step as it changes; ask it for the time left.

    *window* is how far back the rate looks (seconds). A rate from the last
    ten minutes follows a run that speeds up or slows down without being
    thrown by a single slow step.
    """

    def __init__(self, *, window: float = 600.0, min_span: float = 5.0, min_steps: int = 2) -> None:
        self.window = window
        self.min_span = min_span
        self.min_steps = min_steps
        self._events: deque[tuple[float, int]] = deque(maxlen=4096)   # (time, step) at each step increase
        self._last_seen: float | None = None

    def reset(self) -> None:
        self._events.clear()
        self._last_seen = None

    def observe(self, step: int | None, at: float | None = None) -> None:
        """The run is at *step* at time *at* (now by default)."""
        if step is None:
            return
        at = time.time() if at is None else float(at)
        self._last_seen = max(self._last_seen or at, at)
        if self._events:
            last_t, last_step = self._events[-1]
            if step < last_step:
                self.reset()                       # a new run in the same log
                self._last_seen = at
            elif step == last_step:
                return
            elif at < last_t:
                return                             # out of order: an older line
        self._events.append((at, int(step)))

    def estimate(self, total: int | None, *, now: float | None = None) -> EtaEstimate:
        now = time.time() if now is None else now
        if not self._events:
            return EtaEstimate(None, "unknown", None, None, None)
        t_last, step = self._events[-1]
        if total and step >= total:
            return EtaEstimate(0.0, "done", None, 0.0, t_last)
        recent = [e for e in self._events if e[0] >= t_last - self.window]
        if len(recent) < self.min_steps:
            recent = list(self._events)[-self.min_steps:]
        t0, s0 = recent[0]
        span, done = t_last - t0, step - s0
        if done <= 0 or span < self.min_span:
            return EtaEstimate(None, "measuring" if total else "unknown", None, None, None)
        sps = done / span
        # Time since the last step counts: a run that has not moved for a
        # while is slower than its last window said.
        since = max(0.0, now - t_last)
        per_step = 1.0 / sps
        if since > max(10 * per_step, 120.0):
            return EtaEstimate(None, "stalled", sps, None, None)
        if since > per_step:
            sps = (done + 1) / (span + since)      # at best the next step is about to land
            per_step = 1.0 / sps
        if not total:
            return EtaEstimate(None, "running", sps, None, None)
        left = (total - step) * per_step - min(since, per_step)
        left = max(0.0, left)
        margin = self._margin(recent, total - step)
        return EtaEstimate(left, "running", sps, margin, now + left)

    @staticmethod
    def _margin(recent: list[tuple[float, int]], steps_left: int) -> float | None:
        """How much the pace has varied across the window, scaled to the steps left."""
        rates = []
        for (ta, sa), (tb, sb) in zip(recent, recent[1:], strict=False):
            if tb > ta:
                rates.append((tb - ta) / (sb - sa))        # seconds per step, per interval
        if len(rates) < 3:
            return None
        mean = sum(rates) / len(rates)
        var = sum((r - mean) ** 2 for r in rates) / (len(rates) - 1)
        # The spread of the mean of many steps narrows as the run goes on.
        return math.sqrt(var / len(rates)) * steps_left


def apply_eta(frame: Any, tail: Any, *, now: float | None = None) -> None:
    """Fill a dashboard frame's ETA from a LogTail's step times.

    The log's own throughput is used for the ETA only when it says it is
    in steps (``it/s``, ``steps/s``) and the steps' times do not give a
    rate yet; a bare ``throughput=`` is shown as the log wrote it but
    never divided into the steps left.
    """
    if tail is None or not getattr(frame, "has_training_data", False):
        return
    frame.throughput_unit = getattr(tail, "throughput_unit", "") or ""
    est = EtaEstimator()
    for at, step in getattr(tail, "step_events", ()):
        est.observe(step, at)
    e = est.estimate(frame.total_steps, now=now)
    frame.steps_per_second = e.steps_per_second
    if (e.state == "measuring" and frame.total_steps and frame.throughput
            and steps_per_second_unit(frame.throughput_unit) and frame.throughput > 0):
        sps = frame.throughput
        left = max(0.0, (frame.total_steps - frame.step) / sps)
        e = EtaEstimate(left, "running", sps, None, (time.time() if now is None else now) + left)
        frame.steps_per_second = sps
    frame.eta_seconds = e.seconds
    frame.eta_state = e.state
    frame.eta_margin_seconds = e.margin_seconds
    frame.finishes_at = e.finishes_at
    if frame.throughput is None and e.steps_per_second:
        frame.throughput = e.steps_per_second
        frame.throughput_unit = "it/s"
