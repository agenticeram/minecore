"""Discontinuities, stereonet, sets and kinematics: known answers (JT01-JT05)."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pytest

from minecore.cli import main
from minecore.geotech import discontinuities as dc


def _d(dip: list[float], dd: list[float]) -> dc.Discontinuities:
    return dc.Discontinuities(np.array(dip, float), np.array(dd, float), np.ones(len(dip)),
                              [""] * len(dip))  # fmt: skip


def test_pole_and_strike_round_trip() -> None:
    p = dc.poles(np.array([30.0]), np.array([120.0]))[0]
    t, pl = dc.trend_plunge(p)
    assert (t[0], pl[0]) == pytest.approx((300.0, 60.0))
    dip, dd = dc.planes_from_poles(p[None, :])
    assert (dip[0], dd[0]) == pytest.approx((30.0, 120.0))
    dip, dd = dc.from_strike(np.array([30.0]), np.array([50.0]))
    assert dd[0] == pytest.approx(120.0)


def test_alpha_beta() -> None:
    # Hole to the north plunging 45: a plane square to the core dips 45 to the south.
    dip, dd = dc.from_alpha_beta(np.array([90.0]), np.array([0.0]), np.array([0.0]),
                                 np.array([45.0]))  # fmt: skip
    assert (dip[0], dd[0]) == pytest.approx((45.0, 180.0))
    # alpha 45 with the ellipse bottom at the core bottom: vertical E-W plane.
    dip, _ = dc.from_alpha_beta(np.array([45.0]), np.array([180.0]), np.array([0.0]),
                                np.array([45.0]))  # fmt: skip
    assert dip[0] == pytest.approx(90.0)
    # Angle between the core axis and the plane is alpha for any beta.
    rng = np.random.default_rng(1)
    al, be = rng.uniform(5, 85, 50), rng.uniform(0, 360, 50)
    tr, pl = rng.uniform(0, 360, 50), rng.uniform(10, 80, 50)
    dip, dd = dc.from_alpha_beta(al, be, tr, pl)
    n = dc.poles(dip, dd)
    a = dc._dir(tr, pl)
    ang = 90 - np.degrees(np.arccos(np.abs((n * a).sum(axis=1))))
    np.testing.assert_allclose(ang, al, atol=1e-9)


def test_projection_radii() -> None:
    v = dc._dir(np.array([90.0]), np.array([0.0]))  # horizontal east: on the rim
    assert dc.project(v, "equal-angle")[0] == pytest.approx([1.0, 0.0])
    assert dc.project(v, "equal-area")[0] == pytest.approx([1.0, 0.0])
    v = dc._dir(np.array([0.0]), np.array([90.0]))
    assert dc.project(v)[0] == pytest.approx([0.0, 0.0], abs=1e-12)
    v = dc._dir(np.array([0.0]), np.array([30.0]))  # 60 deg from vertical
    assert dc.project(v, "equal-angle")[0, 1] == pytest.approx(math.tan(math.radians(30)))
    assert dc.project(v, "equal-area")[0, 1] == pytest.approx(
        math.sqrt(2) * math.sin(math.radians(30))
    )


def test_sets_fisher_and_density() -> None:
    rng = np.random.default_rng(7)

    def fisher_sample(dip: float, dd: float, k: float, n: int) -> np.ndarray:
        mean = dc.poles(np.array([dip]), np.array([dd]))[0]
        w = 1 + np.log(rng.uniform(np.exp(-2 * k), 1, n)) / k
        phi = rng.uniform(0, 2 * np.pi, n)
        e1 = np.cross(mean, [0, 0, 1.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(mean, e1)
        s = np.sqrt(1 - w**2)
        return np.asarray(
            w[:, None] * mean + s[:, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
        )

    p = np.vstack([fisher_sample(70, 120, 80, 150), fisher_sample(40, 300, 80, 100)])
    dip, dd = dc.planes_from_poles(p)
    d = _d(list(dip), list(dd))
    sets = sorted(dc.find_sets(d, 2), key=lambda s: -s.n)
    assert [s.n for s in sets] == [150, 100]
    assert sets[0].dip == pytest.approx(70, abs=2)
    assert sets[0].dipdir == pytest.approx(120, abs=2)
    assert sets[1].dipdir == pytest.approx(300, abs=3)
    assert sets[0].fisher_k == pytest.approx(80, rel=0.3)
    assert sets[0].cone95 < 2.0
    dens = dc.density(d.poles, d.poles)
    assert dens.max() > 10


def test_kinematics_markland() -> None:
    # Slope 60/090, friction 30, lateral 20.
    d = _d([45, 45, 20, 70, 45, 80], [90, 130, 90, 90, 80, 270])
    k = dc.kinematic(d, slope_dip=60, slope_dipdir=90, friction=30, lateral_limit=20)
    # Planar: 45/090 and 45/080 (45/130 outside lateral limit, 20 < phi, 70 > slope).
    assert k.planar == 2
    # Toppling: dip >= 90 - 60 + 30 = 60 toward 270: 80/270.
    assert k.toppling == 1
    w = _d([50, 50], [60, 120])  # intersection plunges toward 090
    kw = dc.kinematic(w, slope_dip=60, slope_dipdir=90, friction=30, lateral_limit=20)
    assert kw.wedge == 1
    t, pl = dc.trend_plunge(np.cross(w.poles[0], w.poles[1]))
    assert t[0] == pytest.approx(90.0)
    assert 30 < pl[0] < 60


def test_terzaghi() -> None:
    d = _d([90, 0], [90, 0])
    w = dc.terzaghi(d, 90.0, 0.0, 10)  # horizontal scanline to the east
    assert w[0] == pytest.approx(1.0)  # plane square to the line
    assert w[1] == pytest.approx(10.0)  # plane parallel: capped


def test_cli_geotech(tmp_path: Path) -> None:
    f = tmp_path / "j.csv"
    rows = ["dip,dipdir"] + [f"{45 + k % 3},{90 + k % 5}" for k in range(20)]
    rows += [f"{80 + k % 3},{270 + k % 4}" for k in range(10)]
    f.write_text("\n".join(rows) + "\n", encoding="utf-8")
    out = io.StringIO()
    rc = main(["geotech", "stereonet", str(f), "--png", str(tmp_path / "n.png"), "--count", "2",
               "--slope", "60/090", "--friction", "30"], out=out)  # fmt: skip
    assert rc == 0, out.getvalue()
    assert (tmp_path / "n.png").read_bytes()[:4] == b"\x89PNG"
    assert ",20," in out.getvalue()
    out = io.StringIO()
    main(["geotech", "kinematic", str(f), "--slope-dip", "60", "--slope-dipdir", "90",
          "--friction", "30", "--lateral", "20"], out=out)  # fmt: skip
    assert "planar sliding : 20 of 30" in out.getvalue()
    assert "flex. toppling : 10 of 30" in out.getvalue()
