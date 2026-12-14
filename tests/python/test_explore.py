"""Exploratory statistics by domain (JK15)."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from minecore import cli
from minecore import explore as ex


def _csv(tmp_path: Path, lines: list[str]) -> Path:
    f = tmp_path / "s.csv"
    f.write_text("\n".join(lines), encoding="utf-8")
    return f


def test_hazen_quantiles_equal_weights() -> None:
    v = np.arange(1.0, 101.0)
    q = ex.weighted_quantiles(v, np.ones(100), (0.25, 0.5, 0.75))
    # (i - 0.5)/n: p = 0.25 at i = 25.5
    assert q == pytest.approx([25.5, 50.5, 75.5])


def test_length_weighted_quantiles() -> None:
    # weights 1, 3, 1: sample centres at F = 0.1, 0.5, 0.9
    q = ex.weighted_quantiles(np.array([1.0, 5.0, 9.0]), np.array([1.0, 3.0, 1.0]), (0.1, 0.3, 0.5))
    assert q == pytest.approx([1.0, 3.0, 5.0])


def test_boxes_by_domain_known_values(tmp_path: Path) -> None:
    lines = ["hole;from;to;dom;au"]
    for i in range(1, 21):  # A: 1..20, 1 m each
        lines.append(f"H1;{i - 1};{i};A;{i}")
    for i in range(1, 11):  # B: 2 m samples, grade 30 except one 300 (an outlier)
        lines.append(f"H2;{2 * (i - 1)};{2 * i};B;{300 if i == 10 else 30}")
    lines.append("H3;5;5;A;99")  # zero length: skipped
    lines.append("H3;5;6;A;-")  # missing grade
    t = ex.read_table(_csv(tmp_path, lines), ["au"], domain_col="dom")
    assert t.weighted
    assert t.bad_length == 1
    res = ex.domain_boxes(t, "au", k=1.5, cv_limit=0.5)
    a, b = res.boxes
    assert a.domain == "A"
    assert a.n == 20
    assert a.length == pytest.approx(20)
    assert a.mean == pytest.approx(10.5)
    assert a.sd == pytest.approx(math.sqrt((20**2 - 1) / 12))  # population SD of 1..20
    assert (a.q1, a.median, a.q3) == pytest.approx((5.5, 10.5, 15.5))
    assert a.outliers.size == 0
    assert (a.whisker_lo, a.whisker_hi) == (1.0, 20.0)
    assert a.flagged is True  # CV 0.549 > 0.5
    assert b.length == pytest.approx(20)
    assert b.mean == pytest.approx(57.0)
    assert b.q1 == b.q3 == 30.0
    assert list(b.outliers) == [300.0]
    assert res.missing == 1
    assert res.kruskal_p < 0.05


def test_log_box_counts_nonpositive() -> None:
    t = ex.Table(["g"], {"g": np.array([0.0, 1, 10, 100, 1000])}, np.ones(5),
                 np.array([""] * 5, dtype=object), False, 5, 0)  # fmt: skip
    res = ex.domain_boxes(t, "g", log=True)
    b = res.boxes[0]
    assert b.nonpositive == 1
    # log grades 0..3*ln10, Hazen quartiles of 4 points at 0.5 and 2.5 steps
    assert b.q1 == pytest.approx(5.5)
    assert b.q3 == pytest.approx(550.0)
    assert b.outliers.size == 0


def test_cli_stats_domain(tmp_path: Path) -> None:
    lines = ["hole,from,to,dom,au"] + [
        f"H,{i},{i + 1},{'A' if i % 2 else 'B'},{i}" for i in range(40)
    ]
    f = _csv(tmp_path, lines)
    out = io.StringIO()
    code = cli.main(["stats-domain", str(f), "--grade", "au", "--domain", "dom", "--domains",
                     "B A", "--table", str(tmp_path / "b.csv"), "--png", str(tmp_path / "b.png")],
                    out=out)  # fmt: skip
    assert code == 0
    text = out.getvalue()
    assert "Kruskal-Wallis" in text
    assert text.index(" B ") < text.index(" A ")
    assert (tmp_path / "b.png").stat().st_size > 1000
    assert (tmp_path / "b.csv").read_text().count("\n") == 3


def _table(cols: dict[str, list[float]], w: list[float] | None = None) -> ex.Table:
    n = len(next(iter(cols.values())))
    return ex.Table(list(cols), {k: np.array(v, dtype=float) for k, v in cols.items()},
                    np.array(w or [1.0] * n), np.array([""] * n, dtype=object), w is not None,
                    n, 0)  # fmt: skip


def test_exact_line_ols_equals_rma() -> None:
    x = np.arange(10.0)
    f = ex.weighted_fit(x, 2 * x + 1, np.ones(10))
    assert f.slope == pytest.approx(2.0)
    assert f.intercept == pytest.approx(1.0)
    assert f.rma_slope == pytest.approx(2.0)
    assert f.r2 == pytest.approx(1.0)
    assert f.slope_se == pytest.approx(0.0, abs=1e-12)


def test_ols_against_scipy_and_rma_formula() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(5, 2, 200)
    y = 0.7 * x + rng.normal(0, 1, 200)
    f = ex.weighted_fit(x, y, np.ones(200))
    ref = stats.linregress(x, y)
    assert f.slope == pytest.approx(ref.slope)
    assert f.intercept == pytest.approx(ref.intercept)
    assert f.slope_se == pytest.approx(ref.stderr)
    assert f.r == pytest.approx(ref.rvalue)
    assert f.rma_slope == pytest.approx(np.std(y) / np.std(x))
    assert f.rma_slope == pytest.approx(f.slope / f.r)  # RMA = OLS / r


def test_weights_equal_repeated_rows() -> None:
    a = ex.correlation(_table({"x": [1, 2, 3, 4], "y": [2, 1, 4, 3]}, [1, 2, 1, 3]))
    b = ex.correlation(_table({"x": [1, 2, 2, 3, 4, 4, 4], "y": [2, 1, 1, 4, 3, 3, 3]}))
    assert a.pearson[0, 1] == pytest.approx(b.pearson[0, 1])
    assert a.fit is not None
    assert b.fit is not None
    assert a.fit.slope == pytest.approx(b.fit.slope)


def test_spearman_of_monotone_curve() -> None:
    x = list(np.arange(1.0, 21.0))
    res = ex.correlation(_table({"x": x, "y": list(np.exp(np.array(x) / 3))}))
    assert res.spearman[0, 1] == pytest.approx(1.0)
    assert res.pearson[0, 1] < 0.95


def test_log_power_law_and_dropped_rows() -> None:
    x = np.arange(1.0, 21.0)
    res = ex.correlation(_table({"x": list(x), "y": list(3 * x**2), "z": [0.0, *x[1:]]}),
                         log=True)  # fmt: skip
    assert res.spearman[0, 1] == pytest.approx(1.0)
    assert res.pearson[0, 1] == pytest.approx(1.0)
    assert res.nonpositive == 1
    assert res.pairs[0, 2] == 19
    assert res.fit is not None
    # power law y = 3 x^2 is the line ln y = ln 3 + 2 ln x
    assert res.fit.slope == pytest.approx(2.0)
    assert res.fit.intercept == pytest.approx(math.log(3.0))


def test_cli_stats_correl(tmp_path: Path) -> None:
    rows = [f"H;{i};{i + 1};{'A' if i < 20 else 'B'};{i + 1};{2 * i + 3}" for i in range(40)]
    f = _csv(tmp_path, ["hole;from;to;dom;au;cu", *rows])
    out = io.StringIO()
    code = cli.main(["stats-correl", str(f), "--columns", "au cu", "--domain", "dom", "--only",
                     "B", "--table", str(tmp_path / "r.csv"), "--png", str(tmp_path / "r.png")],
                    out=out)  # fmt: skip
    assert code == 0
    assert "cu = 1 + 2 x au" in out.getvalue()
    assert "(20 pairs)" in out.getvalue()
    assert (tmp_path / "r.png").stat().st_size > 1000


def test_qq_scaled_copy_and_identical() -> None:
    rng = np.random.default_rng(5)
    a = rng.lognormal(0, 1, 500)
    w = np.ones(500)
    same = ex.qq_pp(a, w, a.copy(), w)
    assert same.ks_d == 0.0
    assert same.qb == pytest.approx(same.qa)
    double = ex.qq_pp(a, w, 2 * a, w, probs=[0.1, 0.5, 0.9])
    assert double.qb == pytest.approx(2 * double.qa)  # QQ points on y = 2x


def test_pp_ks_distance_of_shifted_sets() -> None:
    a = np.arange(1.0, 11.0)
    res = ex.qq_pp(a, np.ones(10), a + 5, np.ones(10))
    # at 5: F_A = 0.5, F_B = 0
    assert res.ks_d == pytest.approx(0.5)
    assert res.ks_p == pytest.approx(stats.ks_2samp(a, a + 5).pvalue)


def test_weighted_ecdf() -> None:
    f = ex.weighted_ecdf(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 1.0]),
                         np.array([0.5, 1.0, 2.5, 3.0]))  # fmt: skip
    assert f == pytest.approx([0.0, 0.25, 0.75, 1.0])


def test_cli_stats_qq_domains_and_files(tmp_path: Path) -> None:
    rows = [f"H;{i};{i + 1};{'A' if i < 20 else 'B'};{(i % 20) + 1}" for i in range(40)]
    f = _csv(tmp_path, ["hole;from;to;dom;au", *rows])
    out = io.StringIO()
    code = cli.main(["stats-qq", str(f), "--grade", "au", "--domain", "dom", "--a", "A",
                     "--b", "B", "--png", str(tmp_path / "q.png")], out=out)  # fmt: skip
    assert code == 0
    assert "D = 0.0000" in out.getvalue()
    g = tmp_path / "g.csv"
    g.write_text("au_ppm\n" + "\n".join(str(2 * (i + 1)) for i in range(20)), encoding="utf-8")
    out = io.StringIO()
    code = cli.main(["stats-qq", str(f), "--grade", "au", "--domain", "dom", "--a", "A",
                     "--file-b", str(g), "--grade-b", "au_ppm", "--probs", "50",
                     "--table", str(tmp_path / "q.csv")], out=out)  # fmt: skip
    assert code == 0
    assert "mean B/A 2" in out.getvalue()
    assert (tmp_path / "q.csv").read_text().splitlines()[1] == "0.5,10.5,21"
