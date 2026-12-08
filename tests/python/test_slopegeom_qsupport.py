"""Bench/berm/overall angles and Q-system support quantities."""

from __future__ import annotations

import io
import math
from pathlib import Path

import pytest

from minecore.cli import main
from minecore.geotech import qsupport, slopegeom


def test_inter_ramp_and_overall() -> None:
    # 15 m benches, 70 deg faces, 8 m berms; one 30 m ramp in 6 benches
    d = slopegeom.design(bench_height=15, face_angle=70, berm=8, benches=6, ramps=[30])
    run = 15 / math.tan(math.radians(70))
    assert d.inter_ramp == pytest.approx(math.degrees(math.atan(15 / (run + 8))))
    horiz = 6 * run + 5 * 8 + 22
    assert d.overall == pytest.approx(math.degrees(math.atan(90 / horiz)))
    prof = d.profile()
    assert prof[-1] == pytest.approx((horiz, 90.0))
    assert len(prof) == 12
    # inverse problems give back the forward answer
    assert slopegeom.berm_for(d.inter_ramp, 15, 70) == pytest.approx(8)
    assert slopegeom.face_for(d.inter_ramp, 15, 8) == pytest.approx(70)
    assert d.ritchie_berm == pytest.approx(7.5)
    with pytest.raises(slopegeom.SlopeGeometryError):
        slopegeom.design(bench_height=15, face_angle=70, berm=6, benches=3, min_berm=7)


def test_q_support() -> None:
    s = qsupport.design(q=4.0, esr=1.6, span=10.0, jr=1.5, wall_height=6.0)
    assert s.de == pytest.approx(6.25)
    assert s.max_unsupported == pytest.approx(2 * 1.6 * 4**0.4)
    assert s.roof_bolt == pytest.approx(2 + 0.15 * 10 / 1.6)
    assert s.wall_q == 10.0
    assert s.roof_pressure_mpa == pytest.approx(2 / 1.5 * 4 ** (-1 / 3) * 0.0980665)
    assert qsupport.wall_q(20) == 100
    assert qsupport.wall_q(0.05) == 0.05


def test_cli(tmp_path: Path) -> None:
    out = io.StringIO()
    args = ["geotech", "slope-geometry", "--bench-height", "15", "--face", "70",
            "--target-ira", "50", "--benches", "4", "--csv", str(tmp_path / "p.csv")]  # fmt: skip
    main(args, out=out)
    assert "berm for IRA 50 deg" in out.getvalue()
    assert "inter-ramp angle 50.00 deg" in out.getvalue()
    out = io.StringIO()
    main(["geotech", "q-support", "--q", "4", "--esr", "1.6", "--span", "10", "--jr", "1.5"],
         out=out)  # fmt: skip
    assert "maximum unsupported span" in out.getvalue()
