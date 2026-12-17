"""Experimental variogram measures (JK28)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

from minecore import cli
from minecore.estimation import variogram as vg
from minecore.estimation import vgmeasures as vm


def _line(v: list[float]) -> tuple[np.ndarray, np.ndarray]:
    xyz = np.column_stack([np.arange(len(v), dtype=float), np.zeros(len(v)), np.zeros(len(v))])
    return xyz, np.array(v)


def test_measures_by_hand_on_a_line() -> None:
    xyz, v = _line([1.0, 3.0, 2.0, 6.0])
    # lag 1 pairs: (1,3) (3,2) (2,6)
    semi = vm.measured(xyz, v, 1.0, 1)
    assert semi.value[0] == pytest.approx(0.5 * (4 + 1 + 16) / 3)
    mad = vm.measured(xyz, v, 1.0, 1, measure="madogram")
    assert mad.value[0] == pytest.approx(0.5 * (2 + 1 + 4) / 3)
    pw = vm.measured(xyz, v, 1.0, 1, measure="pairwise")
    want = np.mean([0.5 * ((a - b) / ((a + b) / 2)) ** 2 for a, b in [(1, 3), (3, 2), (2, 6)]])
    assert pw.value[0] == pytest.approx(want)
    cor = vm.measured(xyz, v, 1.0, 1, measure="correlogram")
    x = np.array([1, 3, 2, 3, 2, 6.0])
    y = np.array([3, 2, 6, 1, 3, 2.0])
    assert cor.value[0] == pytest.approx(1 - np.corrcoef(x, y)[0, 1])


def test_semivariogram_matches_existing_function() -> None:
    rng = np.random.default_rng(1)
    xyz = rng.uniform(0, 100, (300, 3))
    v = rng.lognormal(0, 1, 300)
    ours = vm.measured(xyz, v, 10.0, 8, azimuth=30, dip=10, tolerance_deg=20)
    ref = vg.experimental(xyz, v, 10.0, 8, azimuth=30, dip=10, tolerance_deg=20)
    assert ours.pairs == pytest.approx(ref.pairs)
    assert np.nan_to_num(ours.value) == pytest.approx(np.nan_to_num(ref.gamma))


def test_bandwidth_and_downhole() -> None:
    xyz = np.array([[0, 0, 0], [10, 0, 0], [10, 5, 0], [0, 0, -2], [0, 0, -4.0]])
    v = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    # east-west, 45 deg tolerance: (0,1) d=10 off 0; (0,2) d=11.2 off 5
    wide = vm.measured(xyz, v, 10.0, 1, azimuth=90, tolerance_deg=45)
    narrow = vm.measured(xyz, v, 10.0, 1, azimuth=90, tolerance_deg=45, bandwidth=2)
    assert wide.pairs[0] > narrow.pairs[0]
    holes = np.array([0, 1, 2, 0, 0])
    dh = vm.measured(xyz, v, 2.0, 2, holes=holes)
    assert list(dh.pairs) == [2, 1]  # 0-3, 3-4 at 2 m; 0-4 at 4 m


def test_proportional_effect_is_removed_by_pairwise() -> None:
    rng = np.random.default_rng(2)
    xyz = np.column_stack([np.arange(400.0), np.zeros(400), np.zeros(400)])
    base = rng.lognormal(0, 0.3, 400)
    lo = vm.measured(xyz, base, 1, 3, measure="pairwise")
    hi = vm.measured(xyz, 10 * base, 1, 3, measure="pairwise")
    assert hi.value == pytest.approx(lo.value)  # scale-free
    assert vm.measured(xyz, 10 * base, 1, 3).value == pytest.approx(
        100 * vm.measured(xyz, base, 1, 3).value
    )


def test_cli_variogram(tmp_path: Path) -> None:
    rows = [f"H{i // 10};{i % 10 * 5};0;{-2.0 * (i % 10)};{(i * 37) % 11 + 1}" for i in range(60)]
    f = tmp_path / "c.csv"
    f.write_text("\n".join(["bhid;x;y;z;au", *rows]), encoding="utf-8")
    out = io.StringIO()
    code = cli.main(["variogram", str(f), "--grade", "au", "--hole", "bhid", "--downhole",
                     "--measure", "correlogram", "--lag", "2", "--nlags", "4",
                     "--table", str(tmp_path / "v.csv"), "--png", str(tmp_path / "v.png")],
                    out=out)  # fmt: skip
    assert code == 0
    assert "correlogram omnidirectional, downhole" in out.getvalue()
    assert (tmp_path / "v.csv").read_text().splitlines()[0] == "lag,pairs,mean_distance,correlogram"
    assert (tmp_path / "v.png").stat().st_size > 1000
