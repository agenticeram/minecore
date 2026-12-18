"""Indicator variograms (JK28)."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pytest

from minecore import cli
from minecore.estimation import indicator_vg as ivg
from minecore.estimation import vgmeasures as vm


def test_by_hand_on_a_line() -> None:
    xyz = np.column_stack([np.arange(6.0), np.zeros(6), np.zeros(6)])
    v = np.array([1.0, 5.0, 2.0, 2.0, 7.0, 3.0])
    res = ivg.indicator_variograms(xyz, v, [2.0, 4.0], 1.0, 2)
    # cutoff 2: I = 1 0 1 1 0 0; lag 1 changes: 1-2, 2-3, 4-5 -> 3 of 5 pairs
    assert res.proportions[0] == pytest.approx(0.5)
    assert res.gamma[0, 0] == pytest.approx(0.5 * 3 / 5)
    # lag 2 pairs: (1,2) (5,2) (2,7) (2,3) -> I 1-1, 0-1, 1-0, 1-0 -> 3 changes of 4
    assert res.gamma[0, 1] == pytest.approx(0.5 * 3 / 4)
    assert res.sills[0] == pytest.approx(0.25)
    assert res.standardised[0, 0] == pytest.approx(0.3 / 0.25)
    # same as the semivariogram of the indicator itself
    ind = (v <= 4.0).astype(float)
    ref = vm.measured(xyz, ind, 1.0, 2)
    assert res.gamma[1] == pytest.approx(ref.value)


def test_median_indicator_of_a_gaussian_field() -> None:
    # bi-Gaussian: gamma_I(median) = 1/4 - arcsin(rho) / (2 pi)
    rng = np.random.default_rng(7)
    nh, m, rho = 20000, 5, 0.6
    y = np.empty((nh, m))
    y[:, 0] = rng.standard_normal(nh)
    for k in range(1, m):
        y[:, k] = rho * y[:, k - 1] + math.sqrt(1 - rho**2) * rng.standard_normal(nh)
    holes = np.repeat(np.arange(nh), m)
    z = -np.tile(np.arange(m, dtype=float), nh)
    xyz = np.column_stack([np.repeat(np.arange(nh) * 1000.0, m), np.zeros(nh * m), z])
    res = ivg.indicator_variograms(xyz, y.ravel(), [0.0], 1.0, 2, holes=holes)
    assert res.gamma[0, 0] == pytest.approx(0.25 - math.asin(rho) / (2 * math.pi), abs=0.004)
    assert res.gamma[0, 1] == pytest.approx(0.25 - math.asin(rho**2) / (2 * math.pi), abs=0.004)
    assert res.pairs[0] == nh * (m - 1)


def test_quantile_cutoffs() -> None:
    v = np.array([4.0, 1.0, 3.0, 2.0])  # Hazen positions 0.125 .. 0.875
    assert ivg.quantile_cutoffs(v, [0.5]) == pytest.approx([2.5])
    assert ivg.quantile_cutoffs(v, [0.125, 0.875]) == pytest.approx([1.0, 4.0])
    with pytest.raises(Exception, match="between 0 and 1"):
        ivg.quantile_cutoffs(v, [1.0])


def test_cli_variogram_indicator(tmp_path: Path) -> None:
    rows = [f"H{i // 10};{i % 10 * 5};0;{-2.0 * (i % 10)};{(i * 37) % 11 + 1}" for i in range(60)]
    f = tmp_path / "c.csv"
    f.write_text("\n".join(["bhid;x;y;z;au", *rows]), encoding="utf-8")
    out = io.StringIO()
    code = cli.main(["variogram-indicator", str(f), "--grade", "au", "--hole", "bhid",
                     "--downhole", "--quantiles", "0.25,0.5,0.75", "--lag", "2", "--nlags", "4",
                     "--table", str(tmp_path / "i.csv"), "--png", str(tmp_path / "i.png")],
                    out=out)  # fmt: skip
    assert code == 0
    text = out.getvalue()
    assert "standardised gamma" in text
    lines = (tmp_path / "i.csv").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 + 3 * 4
    assert (tmp_path / "i.png").stat().st_size > 1000
