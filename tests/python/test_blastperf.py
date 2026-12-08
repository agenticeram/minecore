"""Blast prediction: published formulas by hand (DP06-DP09)."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pytest

from minecore import blastperf as bp
from minecore.cli import main


def test_kuzram_by_hand() -> None:
    # 7 * 0.5^-0.8 * 250^(1/6) * 1.15^0.95 = 34.93 cm
    assert bp.x50_kuzram(7, 0.5, 250) == pytest.approx(34.934, rel=1e-4)
    assert bp.rock_factor(50, 30, 25, 10) == pytest.approx(6.9)
    n = bp.uniformity(3, 3.6, 102, 0.3, 2, 5, 10)
    assert n == pytest.approx(1.1086, rel=1e-3)
    assert bp.size_at(0.5, 30, n) == pytest.approx(30)
    assert bp.rosin_rammler(np.array([30.0]), 30, n)[0] == pytest.approx(0.5)


def test_swebrec_matches_rosin_rammler_slope_at_x50() -> None:
    x50, xmax, n = 30.0, 150.0, 1.3
    b = bp.swebrec_b(x50, xmax, n)
    h = 1e-5
    x = np.array([x50 * math.exp(-h), x50 * math.exp(h)])
    s_rr = np.diff(bp.rosin_rammler(x, x50, n))[0] / (2 * h)
    s_sw = np.diff(bp.swebrec(x, x50, xmax, b))[0] / (2 * h)
    assert s_sw == pytest.approx(s_rr, rel=1e-6)
    assert bp.swebrec(np.array([x50, xmax]), x50, xmax, b) == pytest.approx([0.5, 1.0])


def test_site_law_fit_and_inverse() -> None:
    rng = np.random.default_rng(3)
    d = rng.uniform(50, 1000, 40)
    w = rng.uniform(20, 300, 40)
    v = bp.ppv(d, w, 1140, 1.6, 0.5)
    law = bp.fit_site_law(d, w, v, beta=0.5, confidence=0.95)
    assert law.k == pytest.approx(1140, rel=1e-9)
    assert law.alpha == pytest.approx(1.6, rel=1e-9)
    assert law.r2 == pytest.approx(1.0)
    noisy = v * 10 ** rng.normal(0, 0.1, 40)
    law = bp.fit_site_law(d, w, noisy, beta=0.5, confidence=0.95)
    assert law.sigma == pytest.approx(0.1, rel=0.3)
    assert law.k_upper == pytest.approx(law.k * 10 ** (law.t * law.sigma))
    assert law.t == pytest.approx(1.686, rel=1e-3)  # t(0.95, 38)
    w_max = bp.max_charge(400, 5, 1140, 1.6, 0.5)
    assert bp.ppv(np.array([400.0]), np.array([w_max]), 1140, 1.6, 0.5)[0] == pytest.approx(5)


def test_airblast_and_flyrock_by_hand() -> None:
    assert bp.to_db(np.array([20.0]))[0] == pytest.approx(120.0)
    f = bp.flyrock(k=13.5, charge_per_m=10, burden=3, stemming=2.5, hole_angle_deg=90,
                   safety_factor=2)  # fmt: skip
    assert f.face_burst == pytest.approx(21.31, rel=1e-3)
    assert f.cratering == pytest.approx(34.23, rel=1e-3)
    assert f.rifling == pytest.approx(0.0, abs=1e-9)
    assert f.clearance == pytest.approx(2 * f.cratering)
    assert bp.charge_per_metre(115, 0.85) == pytest.approx(8.829, rel=1e-3)


def test_cli(tmp_path: Path) -> None:
    out = io.StringIO()
    rc = main(
        ["blast-predict", "frag", "--rock-factor", "7", "--powder-factor", "0.5", "--charge",
         "250", "--burden", "3", "--spacing", "3.6", "--diameter", "102", "--deviation", "0.3",
         "--bottom", "2", "--column", "5", "--bench", "10", "--xmax", "150"],
        out=out,
    )  # fmt: skip
    assert rc == 0
    assert "X50                : 34.9 cm" in out.getvalue()
    rec = tmp_path / "r.csv"
    d = np.array([100.0, 200, 400, 800])
    w = np.array([50.0, 100, 100, 200])
    v = bp.ppv(d, w, 1000, 1.5, 0.5)
    rec.write_text("distance,charge,ppv\n" + "".join(f"{a},{b},{c}\n" for a, b, c in
                                                     zip(d, w, v, strict=True)))  # fmt: skip
    out = io.StringIO()
    rc = main(["blast-predict", "vibration-fit", str(rec), "--beta", "0.5", "--confidence",
               "0.95", "--limit", "10", "--distance", "300,500"], out=out)  # fmt: skip
    assert rc == 0
    assert "PPV = 1000.0 * SD^-1.500" in out.getvalue()
    out = io.StringIO()
    rc = main(["blast-predict", "flyrock", "--k", "13.5", "--charge-per-m", "10", "--burden",
               "3", "--stemming", "2.5", "--angle", "90", "--safety", "2"], out=out)  # fmt: skip
    assert "clearance distance : 68 m" in out.getvalue()
