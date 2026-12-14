"""Exploratory statistics by domain (JK15)."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pytest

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
