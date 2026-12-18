"""Direct and cross variograms (JK28)."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pytest

from minecore import cli
from minecore.estimation import crossvg
from minecore.estimation import vgmeasures as vm


def _line(n: int) -> np.ndarray:
    return np.column_stack([np.arange(n, dtype=float), np.zeros(n), np.zeros(n)])


def test_by_hand_on_a_line() -> None:
    xyz = _line(4)
    a = np.array([1.0, 3.0, 2.0, 6.0])
    b = np.array([2.0, 1.0, 4.0, 4.0])
    res = crossvg.cross_variograms(xyz, np.column_stack([a, b]), ["a", "b"], 1.0, 1)
    # lag 1 increments: a +2 -1 +4, b -1 +3 0
    assert res.gamma[0, 1, 0] == pytest.approx(0.5 * (-2 - 3 + 0) / 3)
    assert res.gamma[1, 0, 0] == res.gamma[0, 1, 0]
    assert res.gamma[0, 0, 0] == pytest.approx(0.5 * (4 + 1 + 16) / 3)
    assert res.gamma[1, 1, 0] == pytest.approx(0.5 * (1 + 9 + 0) / 3)
    assert res.covariance[0, 1] == pytest.approx(np.cov(a, b, bias=True)[0, 1])


def test_linear_relations_and_direct_variograms() -> None:
    rng = np.random.default_rng(3)
    xyz = rng.uniform(0, 100, (250, 3))
    a = rng.lognormal(0, 0.8, 250)
    v = np.column_stack([a, 2.0 * a + 5.0, -a])
    res = crossvg.cross_variograms(xyz, v, ["a", "b", "c"], 10.0, 6, azimuth=30,
                                   tolerance_deg=30)  # fmt: skip
    ok = res.pairs > 0
    assert res.gamma[0, 1, ok] == pytest.approx(2 * res.gamma[0, 0, ok])
    assert res.gamma[1, 1, ok] == pytest.approx(4 * res.gamma[0, 0, ok])
    assert res.codispersion(0, 1)[ok] == pytest.approx(1.0)
    assert res.codispersion(0, 2)[ok] == pytest.approx(-1.0)
    ref = vm.measured(xyz, a, 10.0, 6, azimuth=30, tolerance_deg=30)
    assert res.gamma[0, 0, ok] == pytest.approx(ref.value[ok])
    assert list(res.pairs) == list(ref.pairs)


def test_shared_component_gives_its_variogram() -> None:
    # a = y1, b = y1 + y2 with y1, y2 independent white noise: gamma_ab -> var(y1)
    rng = np.random.default_rng(5)
    n = 3000
    y1, y2 = rng.normal(0, 2.0, n), rng.normal(0, 1.0, n)
    xyz = _line(n)
    res = crossvg.cross_variograms(xyz, np.column_stack([y1, y1 + y2]), ["a", "b"], 1.0, 3)
    assert res.gamma[0, 1] == pytest.approx([4.0] * 3, rel=0.06)
    assert res.codispersion(0, 1) == pytest.approx([2 / math.sqrt(5)] * 3, rel=0.03)


def test_heterotopic_samples_are_left_out() -> None:
    xyz = _line(5)
    v = np.array([[1, 2], [2, np.nan], [3, 1], [np.nan, 5], [5, 6.0]])
    res = crossvg.cross_variograms(xyz, v, ["a", "b"], 2.0, 1)
    assert (res.used, res.dropped) == (3, 2)
    assert res.pairs[0] == 2  # 0-2, 2-4 at 2 m


def test_cli_variogram_cross(tmp_path: Path) -> None:
    rows = [f"{i};0;0;{(i * 37) % 11 + 1};{(i * 13) % 7 + 0.5}" for i in range(40)]
    f = tmp_path / "c.csv"
    f.write_text("\n".join(["x;y;z;au;cu", *rows]), encoding="utf-8")
    out = io.StringIO()
    code = cli.main(["variogram-cross", str(f), "--grades", "au,cu", "--lag", "1",
                     "--nlags", "5", "--table", str(tmp_path / "c_out.csv"),
                     "--png", str(tmp_path / "c.png")], out=out)  # fmt: skip
    assert code == 0
    assert "codispersion" in out.getvalue()
    lines = (tmp_path / "c_out.csv").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 + 3 * 5
    assert (tmp_path / "c.png").stat().st_size > 1000
