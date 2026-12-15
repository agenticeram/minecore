"""Exploration geochemistry (JK16)."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pytest

from minecore import cli
from minecore import geochem as gc


def _csv(tmp_path: Path, lines: list[str], name: str = "g.csv") -> Path:
    f = tmp_path / name
    f.write_text("\n".join(lines), encoding="utf-8")
    return f


def test_parse_cells() -> None:
    assert gc.parse_cell("<0,005") == (0.005, True)
    assert gc.parse_cell("< 2") == (2.0, True)
    assert gc.parse_cell("-0.01", negative_bdl=True) == (0.01, True)
    assert gc.parse_cell("-0.01") == (-0.01, False)
    v, c = gc.parse_cell("NS")
    assert math.isnan(v)
    assert c is False


def test_log_sd_threshold_known_values() -> None:
    # logs -2..2: mean 0, sample SD sqrt(2.5)
    x = np.exp(np.arange(-2.0, 3.0))
    e = gc.element_thresholds("X", x, np.zeros(5, bool), gc.ThresholdOptions(sd_k=2.0))
    assert e.log_mean == pytest.approx(0.0, abs=1e-12)
    assert e.log_sd == pytest.approx(math.sqrt(2.5))
    assert e.thresholds["mean+2SD"] == pytest.approx(math.exp(2 * math.sqrt(2.5)))
    assert e.above["mean+2SD"] == 0


def test_tukey_and_mad_resist_an_outlier() -> None:
    # 19 background values exp(0..18 / 18) and one strong anomaly
    x = np.append(np.exp(np.arange(19) / 18), 1e4)
    opt = gc.ThresholdOptions(sd_k=2.0, tukey_k=1.5, mad_k=3.0, percentiles=[95.0])
    e = gc.element_thresholds("X", x, np.zeros(20, bool), opt)
    lv = np.log(x)
    q = np.interp([0.25, 0.75], (np.arange(1, 21) - 0.5) / 20, np.sort(lv))
    assert e.thresholds["Q3+1.5IQR"] == pytest.approx(math.exp(q[1] + 1.5 * (q[1] - q[0])))
    med = np.median(lv)
    mad = 1.4826 * np.median(np.abs(lv - med))
    assert e.thresholds["med+3MAD"] == pytest.approx(math.exp(med + 3 * mad), rel=1e-4)
    assert e.above["Q3+1.5IQR"] == 1
    assert e.above["med+3MAD"] == 1
    assert e.thresholds["P95"] == pytest.approx(np.interp(0.95, (np.arange(1, 21) - 0.5) / 20,
                                                          np.sort(x)))  # fmt: skip


def test_detection_limit_substitution(tmp_path: Path) -> None:
    f = _csv(tmp_path, ["id;au;cu", "1;<0,01;10", "2;0,05;-5", "3;0,2;20", "4;1;40", "5;;80"])
    t = gc.read_geochem(f, ["au", "cu"], negative_bdl=True)
    x = gc.substituted(t, 0.5)
    assert x[0, 0] == pytest.approx(0.005)
    assert x[1, 1] == pytest.approx(2.5)
    assert math.isnan(x[4, 0])
    res = gc.thresholds(t, gc.ThresholdOptions(sd_k=1.0, dl_fraction=0.5))
    assert res[0].n == 4
    assert res[0].censored == 1
    assert res[1].censored == 1


def test_cli_threshold_and_flags(tmp_path: Path) -> None:
    rows = [f"S{i},{math.exp(i / 30):.6f}" for i in range(30)] + ["S30,500"]
    f = _csv(tmp_path, ["sample,cu_ppm", *rows])
    out = io.StringIO()
    code = cli.main(["geochem-threshold", str(f), "--elements", "cu_ppm", "--mad-k", "3",
                     "--percentiles", "90", "--flags", str(tmp_path / "fl.csv"),
                     "--table", str(tmp_path / "t.csv"), "--png", str(tmp_path / "t.png")],
                    out=out)  # fmt: skip
    assert code == 0
    assert "anomalous in at least one element: 1" in out.getvalue()
    last = (tmp_path / "fl.csv").read_text().splitlines()[-1]
    assert last == "S30,500,med+3MAD P90,1"
    assert (tmp_path / "t.png").stat().st_size > 1000


def _table(x: np.ndarray, names: list[str]) -> gc.GeoTable:
    rows = [[f"{v:g}" for v in r] for r in x]
    return gc.GeoTable(names, x, np.zeros(x.shape, bool), names, rows)


def test_clr_sums_to_zero_and_ignores_closure() -> None:
    rng = np.random.default_rng(1)
    x = rng.lognormal(0, 1, (50, 4))
    a = gc.log_ratio(_table(x, ["a", "b", "c", "d"]), 0.5)
    b = gc.log_ratio(_table(x * rng.uniform(1, 100, (50, 1)), ["a", "b", "c", "d"]), 0.5)
    assert a.values.sum(axis=1) == pytest.approx(np.zeros(50), abs=1e-12)
    assert a.values == pytest.approx(b.values)  # scaling a sample changes nothing
    # total variance = trace of the clr covariance
    assert a.total_variance == pytest.approx(np.trace(np.cov(a.values.T)))


def test_variation_of_proportional_parts_and_alr() -> None:
    rng = np.random.default_rng(2)
    cu = rng.lognormal(3, 1, 40)
    x = np.column_stack([cu, 0.1 * cu, rng.lognormal(2, 0.5, 40)])
    res = gc.log_ratio(_table(x, ["cu", "ag", "zn"]), 0.5, "alr", "ZN")
    assert res.variation[0, 1] == pytest.approx(0.0, abs=1e-20)
    assert res.variation[0, 2] == pytest.approx(np.var(np.log(x[:, 0] / x[:, 2]), ddof=1))
    assert res.names == ["alr_cu_zn", "alr_ag_zn"]
    assert res.values[:, 0] - res.values[:, 1] == pytest.approx(np.full(40, math.log(10)))


def test_incomplete_rows_left_out(tmp_path: Path) -> None:
    f = _csv(tmp_path, ["id;a;b", "1;1;2", "2;;3", "3;2;0", "4;3;1", "5;<1;4", "6;5;5"])
    out = io.StringIO()
    png = str(tmp_path / "v.png")
    code = cli.main(["geochem-logratio", str(f), "--elements", "a b", "--out",
                     str(tmp_path / "c.csv"), "--png", png], out=out)  # fmt: skip
    assert code == 0
    assert "complete (every element > 0): 4" in out.getvalue()
    lines = (tmp_path / "c.csv").read_text().splitlines()
    assert lines[0] == "id,a,b,clr_a,clr_b"
    assert lines[2] == "2,,3,,"
    assert lines[5].startswith("5,<1,4,")  # <1 -> 0.5, kept
    assert float(lines[1].split(",")[3]) == pytest.approx(-0.5 * math.log(2), rel=1e-5)


def test_pca_matches_covariance_eigen_decomposition() -> None:
    rng = np.random.default_rng(4)
    z = rng.normal(size=(300, 3)) @ np.array([[2.0, 0.5, 0.0], [0.0, 1.0, 0.3], [0.0, 0.0, 0.4]])
    x = np.exp(z)
    res = gc.pca(_table(x, ["a", "b", "c"]), 0.5, "log")
    ev, vec = np.linalg.eigh(np.cov(z.T))
    order = np.argsort(ev)[::-1]
    assert res.eigenvalues == pytest.approx(ev[order])
    for k in range(3):  # same axes up to sign
        assert abs(float(res.loadings[:, k] @ vec[:, order[k]])) == pytest.approx(1.0)
    assert res.explained.sum() == pytest.approx(1.0)
    # scores are the centred data projected on the loadings
    assert res.scores == pytest.approx((z - z.mean(axis=0)) @ res.loadings)


def test_clr_pca_total_variance_and_null_component() -> None:
    rng = np.random.default_rng(6)
    x = rng.lognormal(0, 1, (80, 4))
    t = _table(x, ["a", "b", "c", "d"])
    res = gc.pca(t, 0.5)
    assert res.eigenvalues.sum() == pytest.approx(gc.log_ratio(t, 0.5).total_variance)
    assert res.eigenvalues[-1] == pytest.approx(0.0, abs=1e-12)


def test_correlation_pca_of_two_identical_elements() -> None:
    rng = np.random.default_rng(8)
    a = rng.lognormal(0, 1, 50)
    res = gc.pca(_table(np.column_stack([a, a**3]), ["a", "b"]), 0.5, "logstd")
    assert res.eigenvalues == pytest.approx([2.0, 0.0], abs=1e-12)
    assert res.loadings[:, 0] == pytest.approx([math.sqrt(0.5)] * 2)


def test_cli_pca(tmp_path: Path) -> None:
    rng = np.random.default_rng(9)
    x = rng.lognormal(0, 1, (30, 3))
    rows = [f"S{i};" + ";".join(f"{v:.5f}".replace(".", ",") for v in r) for i, r in enumerate(x)]
    f = _csv(tmp_path, ["id;cu;zn;pb", *rows])
    out = io.StringIO()
    code = cli.main(["geochem-pca", str(f), "--elements", "cu zn pb", "--components", "2",
                     "--out", str(tmp_path / "s.csv"), "--table", str(tmp_path / "l.csv"),
                     "--png", str(tmp_path / "b.png")], out=out)  # fmt: skip
    assert code == 0
    assert "loadings" in out.getvalue()
    assert (tmp_path / "s.csv").read_text().splitlines()[0] == "id,cu,zn,pb,PC1,PC2"
    assert (tmp_path / "b.png").stat().st_size > 1000
