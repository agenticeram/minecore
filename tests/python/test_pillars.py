"""Pillar load, strength formulas and FS by hand."""

from __future__ import annotations

import io
import math

import pytest

from minecore.cli import main
from minecore.geotech import pillars as pl


def test_square_pillar_hedley_grant() -> None:
    lay = pl.Layout(10, 10, 6, 6, 5)
    st = pl.Strength("power", 133, 0.5, 0.75)
    r = pl.analyse(lay, st, unit_weight=0.027, depth=500)
    assert r.vertical == pytest.approx(13.5)
    assert r.load == pytest.approx(13.5 * 2.56)
    assert r.extraction == pytest.approx(1 - 1 / 2.56)
    assert r.strength == pytest.approx(133 * 10**0.5 / 5**0.75)
    assert r.fs == pytest.approx(r.strength / r.load)
    w = pl.width_for(1.6, lay, st, unit_weight=0.027, depth=500)
    lay2 = pl.Layout(w, w, 6, 6, 5)
    assert pl.analyse(lay2, st, unit_weight=0.027, depth=500).fs == pytest.approx(1.6, rel=1e-6)


def test_rib_and_rectangular() -> None:
    rib = pl.Layout(8, None, 6, 0, 4)
    assert rib.area_ratio() == pytest.approx(14 / 8)
    rect = pl.Layout(6, 12, 5, 5, 4)
    assert rect.effective_width() == pytest.approx(8.0)
    st = pl.Strength("linear", 60, 0.778, 0.222)
    assert st.value(8, 4) == pytest.approx(60 * (0.778 + 0.444))


def test_lunder_pakalnis() -> None:
    st = pl.Strength("lunder-pakalnis", 100, 0.68, 0.52, size=0.44)
    r = 1.0
    cpav = 0.46 * math.log10(1.75) ** 1.4
    kappa = math.tan(math.acos((1 - cpav) / (1 + cpav)))
    assert st.value(5, 5 / r) == pytest.approx(0.44 * 100 * (0.68 + 0.52 * kappa))


def test_cli() -> None:
    out = io.StringIO()
    main(["geotech", "pillar", "--width", "10", "--length", "10", "--room", "6",
          "--crosscut", "6", "--height", "5", "--depth", "500", "--unit-weight", "0.027",
          "--method", "power", "--k", "133", "--a", "0.5", "--b", "0.75",
          "--target-fs", "1.6"], out=out)  # fmt: skip
    assert "extraction ratio 60.9%" in out.getvalue()
    assert "pillar width for FS 1.6" in out.getvalue()
