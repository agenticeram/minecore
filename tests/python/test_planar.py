"""Plane failure FS checked against an independent vector force sum."""

from __future__ import annotations

import io
import math

import numpy as np
import pytest

from minecore.cli import main
from minecore.geotech import planar


def _polygon_area(pts: list[tuple[float, float]]) -> float:
    x, y = np.array(pts).T
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _fs_vectors(*v: float) -> float:
    """Independent: polygon area, forces as 2-D vectors (x out of slope, y up)."""
    h, f, p, z, zw, gam, c, phi, k, t, th = v
    fr, pr = math.radians(f), math.radians(p)
    xc = (h - z) / math.tan(pr)
    pts = [(0.0, 0.0), (h / math.tan(fr), h), (xc, h), (xc, h - z)]
    w = _polygon_area(pts) * gam
    s = np.array([math.cos(pr), -math.sin(pr)])  # down-dip, out of the slope
    n = np.array([-math.sin(pr), -math.cos(pr)])  # into the plane
    a = (h - z) / math.sin(pr)
    forces = [np.array([k * w, -w]), np.array([0.5 * 9.81 * zw**2, 0.0])]
    forces.append(t * np.array([-math.cos(math.radians(th)), -math.sin(math.radians(th))]))
    total = sum(forces)
    normal = float(total @ n) - 0.5 * 9.81 * zw * a
    return (c * a + normal * math.tan(math.radians(phi))) / float(total @ s)


def test_dry_cohesionless_is_tan_ratio() -> None:
    g = planar.geometry(30, 60, 35, 0.0)
    r = planar.analyse(g, unit_weight=26, cohesion=0, friction=40)
    assert r.fs == pytest.approx(math.tan(math.radians(40)) / math.tan(math.radians(35)))


@pytest.mark.parametrize("zw_frac", [0.0, 0.5, 1.0])
def test_matches_vector_sum(zw_frac: float) -> None:
    z = 0.8 * planar.critical_crack(30, 60, 35)
    g = planar.geometry(30, 60, 35, z)
    kw = {"unit_weight": 26.0, "cohesion": 25.0, "friction": 37.0, "seismic": 0.08}
    r = planar.analyse(g, water_depth=zw_frac * z, bolt=150, bolt_plunge=15, **kw)
    ref = _fs_vectors(30, 60, 35, z, zw_frac * z, 26, 25, 37, 0.08, 150, 15)
    assert r.fs == pytest.approx(ref, rel=1e-9)
    assert g.area == pytest.approx(
        _polygon_area(
            [
                (0, 0),
                (30 / math.tan(math.radians(60)), 30),
                (g.crack_distance + 30 / math.tan(math.radians(60)), 30),
                ((30 - z) / math.tan(math.radians(35)), 30 - z),
            ]
        )
    )


def test_bolt_for_target() -> None:
    g = planar.geometry(30, 60, 35, 6.0)
    kw = {"unit_weight": 26.0, "cohesion": 10.0, "friction": 30.0, "water_depth": 6.0}
    t = planar.bolt_for(1.5, g, 20, **kw)
    assert t > 0
    assert planar.analyse(g, bolt=t, bolt_plunge=20, **kw).fs == pytest.approx(1.5)


def test_cli_planar() -> None:
    out = io.StringIO()
    main(["geotech", "planar", "--height", "30", "--face", "60", "--plane", "35",
          "--crack-depth", "critical", "--unit-weight", "26", "--cohesion", "10",
          "--friction", "30", "--water-fill", "50", "--target-fs", "1.5",
          "--bolt-plunge", "20"], out=out)  # fmt: skip
    text = out.getvalue()
    assert "factor of safety FS" in text
    assert "bolt force for FS 1.5" in text
    assert "water fill" in text
