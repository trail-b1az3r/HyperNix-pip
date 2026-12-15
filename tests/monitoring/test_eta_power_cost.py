"""tvtop-max's ETA, power and cost.

The ETA used to divide the steps left by ``step / (time the dashboard was
open)``: opened at step 5,000 it read seconds, then crept up for as long as
it stayed open. These tests open a log mid-run, with and without
timestamps, and check that the ETA is the run's real time left from the
first frame (or says it is measuring), and stays there.
"""
from __future__ import annotations

import sys
import time
from datetime import datetime, timedelta

import pytest

from hypernix.monitoring import energy_price, power
from hypernix.monitoring.eta import EtaEstimator, apply_eta, line_time
from hypernix.monitoring.tv import Frame, LogTail
from hypernix.monitoring.tvtop_plus_plus import TVTopPlusPlus


def _frame_from(tail: LogTail, now: float) -> Frame:
    f = Frame(has_training_data=True, step=tail.step or 0, total_steps=tail.total_steps, throughput=tail.throughput)
    apply_eta(f, tail, now=now)
    return f


def test_a_log_opened_mid_run_gives_the_real_time_left_at_once(tmp_path):
    """2 s a step, at step 5,000 of 10,000: 10,000 s left, from the log's own timestamps."""
    start = datetime.now() - timedelta(seconds=10_000)
    log = tmp_path / "train.log"
    with log.open("w", encoding="utf-8") as fh:
        for step in range(1, 5001, 10):
            at = start + timedelta(seconds=2 * step)
            fh.write(f"{at:%Y-%m-%d %H:%M:%S} [neo_oven.train] step {step}/10000  loss=2.5  ppl=12.1\n")
    tail = LogTail(log)
    tail.poll()
    last = (start + timedelta(seconds=2 * 4991)).timestamp()
    f = _frame_from(tail, now=last + 1)
    assert f.eta_state == "running"
    assert f.steps_per_second == pytest.approx(0.5, rel=0.01)
    assert f.eta_seconds == pytest.approx((10000 - 4991) * 2 - 1, rel=0.01)


def test_without_timestamps_it_measures_then_holds_steady(tmp_path):
    """The old bug: at step 5,000 the first frames read ~0 s, later ~50 min. Now: measuring, then right."""
    log = tmp_path / "train.log"
    log.write_text("".join(f"step {s}/10000 loss=2.0\n" for s in range(1, 5001)), encoding="utf-8")
    tail = LogTail(log)
    tail.poll()
    now = time.time()
    f = _frame_from(tail, now=now)
    assert f.eta_state == "measuring" and f.eta_seconds is None          # never a made-up number
    etas = []
    with log.open("a") as fh:
        for i in range(1, 31):                     # 30 more steps, one every 2 s (simulated clock)
            fh.write(f"step {5000 + i}/10000 loss=2.0\n")
            fh.flush()
            tail.poll()
            tail.step_events[-1] = (now + 2 * i, tail.step_events[-1][1])  # when the line was read
            etas.append(_frame_from(tail, now=now + 2 * i).eta_seconds)
    true_left = (10000 - 5030) * 2
    settled = [e for e in etas if e is not None]
    assert settled, "it should have a rate after a few steps"
    assert all(abs(e - true_left) / true_left < 0.05 for e in settled[2:])
    assert max(settled[2:]) - min(settled[2:]) < 0.05 * true_left       # no drift from 0 s to 50 min


def test_a_bare_throughput_is_not_taken_as_steps_a_second(tmp_path):
    """``throughput=8000`` (tokens) once made the ETA read under a second."""
    log = tmp_path / "train.log"
    log.write_text("step 100/1000 loss=2.0 lr=1e-4 throughput=8000\n", encoding="utf-8")
    tail = LogTail(log)
    tail.poll()
    f = _frame_from(tail, now=time.time())
    assert f.throughput == 8000 and f.throughput_unit == ""
    assert f.eta_seconds is None and f.eta_state == "measuring"


def test_tqdm_iterations_a_second_are_used_until_steps_are_timed(tmp_path):
    log = tmp_path / "train.log"
    log.write_text(" 40%|████      | 400/1000 [01:40<02:30,  4.00it/s]\n", encoding="utf-8")
    tail = LogTail(log)
    tail.poll()
    f = _frame_from(tail, now=time.time())
    assert tail.throughput_unit == "it/s" and f.eta_seconds == pytest.approx(150, rel=0.01)


def test_a_percentage_that_is_not_progress_does_not_move_the_step(tmp_path):
    log = tmp_path / "train.log"
    log.write_text("step 700/1000 loss=2.0\nGPU util 99% mem 40%\nwarmup 10% done\n", encoding="utf-8")
    tail = LogTail(log)
    tail.poll()
    assert tail.step == 700


def test_a_stalled_run_says_so_and_a_new_run_starts_over():
    est = EtaEstimator()
    for i in range(10):
        est.observe(100 + i, 1000.0 + 5 * i)
    assert est.estimate(200, now=1046).state == "running"
    assert est.estimate(200, now=1046 + 600).state == "stalled"
    est.observe(3, 2000.0)                         # the step went back: another run
    assert est.estimate(200, now=2001).state == "measuring"


def test_line_time_reads_the_usual_stamps():
    assert line_time("2026-12-09T14:03:07Z step 3") == datetime.fromisoformat("2026-12-09T14:03:07+00:00").timestamp()
    assert line_time("ts=1796848984.5 step 3") == 1796848984.5
    assert line_time("[12:00:00] step 4") is not None
    assert line_time("step 4/10 loss=1") is None


def test_the_price_comes_from_the_time_zone_or_what_you_set(monkeypatch, tmp_path):
    monkeypatch.setenv("TVTOP_PRICE_FILE", str(tmp_path / "none.json"))
    monkeypatch.delenv("TVTOP_PRICE_PER_KWH", raising=False)
    monkeypatch.delenv("TVTOP_REGION", raising=False)
    monkeypatch.setattr(energy_price, "local_timezone", lambda: "Europe/Berlin")
    p = energy_price.current_price()
    assert p.currency == "EUR" and p.source == "time zone" and p.per_kwh == energy_price.PRICES["DE"][0]
    monkeypatch.setattr(energy_price, "local_timezone", lambda: "America/Los_Angeles")
    assert energy_price.current_price().region == "US-PACIFIC"
    assert energy_price.current_price(region="US-HI").per_kwh == energy_price.PRICES["US-HI"][0]
    monkeypatch.setenv("TVTOP_PRICE_PER_KWH", "0.31")
    monkeypatch.setenv("TVTOP_CURRENCY", "gbp")
    p = energy_price.current_price()
    assert (p.per_kwh, p.currency, p.source) == (0.31, "GBP", "set")
    monkeypatch.delenv("TVTOP_PRICE_PER_KWH")
    monkeypatch.setattr(energy_price, "local_timezone", lambda: "Etc/UTC")
    assert energy_price.current_price().per_kwh is None


# Linux powercap names its zones "intel-rapl:0", and Windows cannot make a
# folder with a colon in its name.
@pytest.mark.skipif(sys.platform == "win32", reason="powercap is Linux sysfs; its names have colons")
def test_cpu_power_from_energy_counters(monkeypatch, tmp_path):
    zone = tmp_path / "intel-rapl:0"
    zone.mkdir()
    (zone / "energy_uj").write_text("1000000", encoding="utf-8")
    (zone / "max_energy_range_uj").write_text("262143328850", encoding="utf-8")
    (tmp_path / "intel-rapl:0:0").mkdir()          # a sub-zone: not counted twice
    monkeypatch.setattr(power, "POWERCAP", tmp_path)
    monkeypatch.setattr(power, "DRM", tmp_path / "none")
    monkeypatch.setattr(power.PowerMeter, "_cards_query", staticmethod(lambda: (None, "", False)))
    for name in ("TVTOP_CPU_WATTS", "TVTOP_BASE_WATTS"):
        monkeypatch.delenv(name, raising=False)
    meter = power.PowerMeter()
    assert meter.read(now=0.0).cpu_w is None       # a rate needs two readings
    (zone / "energy_uj").write_text(str(1000000 + 45_000_000))     # 45 J in 1 s
    r = meter.read(now=1.0)
    assert r.cpu_source == "rapl" and r.cpu_w == pytest.approx(45.0) and r.total_w == pytest.approx(45.0)


def test_cpu_power_is_estimated_and_labelled_when_counters_are_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(power, "POWERCAP", tmp_path / "no-rapl")
    monkeypatch.setattr(power, "HWMON", tmp_path / "no-hwmon")
    monkeypatch.setattr(power, "DRM", tmp_path / "none")
    monkeypatch.setattr(power.PowerMeter, "_cards_query", staticmethod(lambda: (120.0, "nvidia", False)))
    monkeypatch.setenv("TVTOP_CPU_TDP", "100")
    monkeypatch.setenv("TVTOP_BASE_WATTS", "30")
    monkeypatch.delenv("TVTOP_CPU_WATTS", raising=False)
    r = power.PowerMeter().read(cpu_percent=50.0)
    assert r.cpu_source == "estimate" and r.cpu_w == pytest.approx(15 + 85 * 0.5)
    assert r.gpu_w == 120.0 and r.total_w == pytest.approx(r.cpu_w + 120 + 30)


def test_the_dashboard_costs_the_run(monkeypatch, tmp_path):
    monkeypatch.setattr(power.PowerMeter, "_cards_query", staticmethod(lambda: (None, "", False)))
    monkeypatch.setenv("TVTOP_CPU_WATTS", "200")
    monkeypatch.delenv("TVTOP_BASE_WATTS", raising=False)
    monkeypatch.setattr(power, "DRM", tmp_path / "none")
    t = TVTopPlusPlus(price_per_kwh=0.25, currency="EUR")
    t.latest_frame()
    time.sleep(0.3)
    f = t.latest_frame()
    assert f.power_w == pytest.approx(200.0)
    assert f.cost_per_hour == pytest.approx(0.05)                     # 0.2 kW × €0.25
    assert f.currency == "EUR" and f.energy_kwh > 0 and f.cost_so_far > 0


def test_neo_ovens_lines_give_their_learning_rate(tmp_path):
    log = tmp_path / "train.log"
    log.write_text("[neo_oven.train] arch=hnx step 5/10  loss=2.5000  ppl=12.18  lr=3.00e-04  ctx=512\n", encoding="utf-8")
    tail = LogTail(log)
    tail.poll()
    assert tail.lr == pytest.approx(3e-4) and tail.step == 5 and tail.loss == 2.5


def test_powermetrics_is_sampled_once_per_couple_of_seconds(monkeypatch):
    """Each sample blocks for about 0.4 s, and the dashboard reads every
    frame: on a Mac with passwordless sudo, ten frames took four seconds."""
    import subprocess as _subprocess
    import sys as _sys
    from types import SimpleNamespace

    from hypernix.monitoring import power

    calls = []

    def fake_run(argv, **_k):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout="CPU Power: 4200 mW\nGPU Power: 900 mW\n")

    monkeypatch.setattr(_sys, "platform", "darwin")
    monkeypatch.setattr(power.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(power.subprocess, "run", fake_run)
    assert power.subprocess is _subprocess

    meter = power.PowerMeter()
    for _ in range(10):
        assert meter._apple() == (4.2, 0.9)
    assert len(calls) == 1
