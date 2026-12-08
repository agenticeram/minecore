"""Slope monitoring: displacement, velocity, inverse velocity, TARP."""

from __future__ import annotations

import io
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from minecore.cli import main
from minecore.geotech import monitoring as mon

T0 = datetime(2026, 11, 1, tzinfo=UTC)
TF = 20.0  # failure, days after T0
A = 0.05  # Fukuzono constant, day/mm per day


def _write(path: Path) -> None:
    rows = ["point,time,east,north,elevation"]
    for h in range(0, 24 * 10 + 1):
        t = T0 + timedelta(hours=h)
        rows.append(f"P1,{t.isoformat()},{500 + 0.002 * h / 24:.6f},1000,300")
    for k in range(0, int((TF - 1) * 12) + 1):
        days = k / 12
        d_mm = (1 / A) * math.log(TF / (TF - days))
        ts = (T0 + timedelta(days=days)).isoformat()
        rows.append(f"P2,{ts},600,{1000 + d_mm / 1000:.6f},{300 - 0.5 * d_mm / 1000:.6f}")
    path.write_text("\n".join(rows), encoding="utf-8")


def test_constant_velocity_and_levels(tmp_path: Path) -> None:
    f = tmp_path / "r.csv"
    _write(f)
    s = mon.read_csv(f)
    m = mon.movement(s["P1"], window_days=1.0)
    assert np.isnan(m.velocity[0])
    assert m.velocity[-1] == pytest.approx(2.0, abs=1e-3)
    assert m.total[-1] == pytest.approx(20.0, abs=1e-3)
    assert m.azimuth == pytest.approx(90.0)
    levels = mon.parse_levels("Red:20,Green:0,Yellow:1.5")
    assert mon.level(m.velocity[-1], levels) == "Yellow"


def test_inverse_velocity_failure_time(tmp_path: Path) -> None:
    f = tmp_path / "r.csv"
    _write(f)
    m = mon.movement(mon.read_csv(f)["P2"], window_days=0.25)
    assert m.plunge == pytest.approx(math.degrees(math.atan(0.5)), abs=0.01)
    onset = T0.timestamp() / mon.DAY + 5
    fit = mon.inverse_velocity(m, onset)
    assert fit.failure is not None
    predicted = fit.failure - T0.timestamp() / mon.DAY
    assert predicted == pytest.approx(TF, abs=0.3)
    assert fit.r2 > 0.99


def test_cli(tmp_path: Path) -> None:
    f = tmp_path / "r.csv"
    _write(f)
    out = io.StringIO()
    main(["slope-monitor", str(f), "--window", "6", "--levels", "Green:0,Yellow:5,Red:15",
          "--inverse-velocity", "--onset", "2026-11-06", "--csv", str(tmp_path / "o.csv"),
          "--png", str(tmp_path / "o.png")], out=out)  # fmt: skip
    text = out.getvalue()
    assert "P2: inverse velocity reaches zero at 2026-11-2" in text
    assert "P1: inverse velocity is not falling" in text
    assert (tmp_path / "o.png").stat().st_size > 1000
    assert "Red" in (tmp_path / "o.csv").read_text()
