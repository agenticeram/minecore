"""Rock mass classification and Hoek-Brown: hand values and an independent fit."""

from __future__ import annotations

import io
import math

import numpy as np
import pytest

from minecore.cli import main
from minecore.geotech import rockmass as rm


def test_rmr89_by_hand() -> None:
    cond = rm.rating_condition(2, 0.5, "rough", "none", "slightly")
    assert cond == 24  # 4 + 4 + 5 + 6 + 5
    r = rm.rmr89(ucs_mpa=80, rqd=70, spacing_m=0.4, condition=cond, groundwater="damp")
    assert (r.ucs, r.rqd, r.spacing, r.groundwater) == (7, 13, 10, 10)
    assert r.basic == 64
    assert r.rock_class.startswith("II")
    with pytest.raises(rm.RockMassError):
        rm.rmr89(ucs_mpa=80, rqd=70, spacing_m=0.4, condition=24, groundwater="damp",
                 adjustment=5)  # fmt: skip


def test_q_and_gsi() -> None:
    q = rm.q_value(70, 9, 1.5, 1, 1, 1)
    assert q == pytest.approx(70 / 9 * 1.5)
    assert rm.q_class(q) == "good"
    assert rm.q_value(5, 9, 1, 1, 1, 1) == pytest.approx(10 / 9)  # RQD floor 10
    assert rm.gsi_from_q(70, 9, 1.5, 1) == pytest.approx(9 * math.log(70 / 9 * 1.5) + 44)
    assert rm.gsi_from_rmr(64) == 59
    assert rm.gsi_from_jcond(20, 70) == pytest.approx(65)


def test_smr_romana() -> None:
    s = rm.smr(rmr_basic=60, joint_dip=50, joint_dipdir=100, slope_dip=60, slope_dipdir=90,
               mode="planar", method="normal")  # fmt: skip
    assert s.f1 == pytest.approx((1 - math.sin(math.radians(10))) ** 2)
    assert s.f2 == 1.0
    assert s.f3 == -50
    assert s.value == pytest.approx(60 - 50 * s.f1)
    assert s.rock_class.startswith("IV")
    t = rm.smr(rmr_basic=60, joint_dip=70, joint_dipdir=270, slope_dip=60, slope_dipdir=90,
               mode="toppling", method="presplit")  # fmt: skip
    assert t.f1 == 1.0
    assert t.f3 == -25  # 70 + 60 > 120
    assert t.value == pytest.approx(60 - 25 + 10)


def test_hoek_brown_parameters_and_mc_fit() -> None:
    hb = rm.hoek_brown(sigma_ci=50, gsi=50, mi=10, d=0, sigma3_max=5, ei=20000)
    assert hb.mb == pytest.approx(10 * math.exp(-50 / 28))
    assert hb.s == pytest.approx(math.exp(-50 / 9))
    assert hb.a == pytest.approx(0.5 + (math.exp(-50 / 15) - math.exp(-20 / 3)) / 6)
    assert hb.sigma_c == pytest.approx(50 * hb.s**hb.a)
    assert hb.modulus == pytest.approx(20000 * (0.02 + 1 / (1 + math.exp(10 / 11))))
    # Independent check: least-squares line through the HB envelope over
    # sigma_t < sigma_3 < sigma3_max gives the same c' and phi'.
    s3 = np.linspace(hb.sigma_t, hb.sigma3_max, 20001)
    s1 = s3 + hb.sigma_ci * (hb.mb * s3 / hb.sigma_ci + hb.s) ** hb.a
    k, b = np.polyfit(s3, s1, 1)
    phi = math.degrees(math.asin((k - 1) / (k + 1)))
    coh = b * (1 - math.sin(math.radians(phi))) / (2 * math.cos(math.radians(phi)))
    assert hb.friction == pytest.approx(phi, rel=0.01)
    assert hb.cohesion == pytest.approx(coh, rel=0.03)


def test_sigma3max_slope() -> None:
    hb = rm.hoek_brown(sigma_ci=50, gsi=50, mi=10, d=0.7, application="slope",
                       unit_weight=0.027, depth=100)  # fmt: skip
    ratio = hb.sigma_cm / (0.027 * 100)
    assert hb.sigma3_max == pytest.approx(0.72 * ratio**-0.91 * hb.sigma_cm)


def test_cli_rockmass() -> None:
    out = io.StringIO()
    main(["geotech", "rmr", "--ucs", "80", "--rqd", "70", "--spacing", "0.4", "--persistence",
          "2", "--aperture", "0.5", "--roughness", "rough", "--infilling", "none",
          "--weathering", "slightly", "--groundwater", "damp"], out=out)  # fmt: skip
    assert "RMR89 basic 64, adjusted 64: class II good" in out.getvalue()
    assert "GSI = RMR89' - 5 = 64" in out.getvalue()
    out = io.StringIO()
    main(["geotech", "hoek-brown", "--sigma-ci", "50", "--gsi", "50", "--mi", "10", "--d", "0",
          "--sigma3-max", "5", "--ei", "20000"], out=out)  # fmt: skip
    assert "mb 1.676" in out.getvalue()
    assert "rock mass modulus" in out.getvalue()
