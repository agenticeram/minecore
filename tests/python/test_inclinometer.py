"""Inclinometer: a known shear at 10 m is recovered."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

from minecore.cli import main
from minecore.geotech import inclinometer as inc

K = 25000.0
L = 0.5


def _write(path: Path) -> None:
    rng = np.random.default_rng(3)
    depths = np.arange(0.5, 20.01, 0.5)
    base = rng.normal(0, 400, (len(depths), 2))
    rows = ["date,depth,a0,a180,b0,b180"]
    for date, shift in (("2026-10-01", 0.0), ("2026-11-01", 1.0)):
        for i, d in enumerate(depths):
            # 6 mm toward A0 and 8 mm toward B0 over the interval at 10 m
            extra = shift * (d == 10.0)
            ra = base[i, 0] + extra * 0.006 * 2 * K / L / 2
            rb = base[i, 1] + extra * 0.008 * 2 * K / L / 2
            rows.append(f"{date},{d},{ra + 20},{-ra + 20},{rb - 5},{-rb - 5}")
    path.write_text("\n".join(rows), encoding="utf-8")


def test_shear_recovered(tmp_path: Path) -> None:
    f = tmp_path / "i.csv"
    _write(f)
    s = inc.read_csv(f)
    p = inc.reduce(s[1], s[0], interval=L, constant=K, a0_azimuth=90)
    top = p.depth < 10
    assert p.a[top] == pytest.approx(6.0)
    assert p.b[top] == pytest.approx(8.0)
    assert p.resultant[0] == pytest.approx(10.0)
    assert p.azimuth[0] == pytest.approx((90 + np.degrees(np.arctan2(8, 6))) % 360)
    assert np.allclose(p.resultant[p.depth > 10], 0.0)
    assert p.checksum_a == pytest.approx(0.0, abs=1e-6)
    zones = inc.shear_zones(p, 5.0)
    assert len(zones) == 1
    assert zones[0] == pytest.approx((10.0, 10.0))


def test_cli(tmp_path: Path) -> None:
    f = tmp_path / "i.csv"
    _write(f)
    out = io.StringIO()
    main(["inclinometer", str(f), "--interval", "0.5", "--constant", "25000", "--a0-azimuth",
          "90", "--shear", "5", "--png", str(tmp_path / "p.png")], out=out)  # fmt: skip
    assert "resultant 10.00 mm" in out.getvalue()
    assert "read at 10 m" in out.getvalue()
