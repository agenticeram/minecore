"""Duplicate precision and umpire bias (JK12, JK13): known-answer checks."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from minecore import cli_qaqc, qaqc_pairs
from minecore.cli import build_parser
from minecore.qaqc_pairs import Options, Pair, analyse


def test_hard_and_rma_exact() -> None:
    # (1, 3): HARD = 50 %; (2, 2): 0 %; b = 2a + 1 on a line -> RMA exact
    g = analyse([Pair("1", "x", 1, 3), Pair("2", "x", 2, 5), Pair("3", "x", 4, 9)],
                Options(hard_limit=40, pass_pct=50))[0]  # fmt: skip
    assert g.hard[0] == pytest.approx(50.0)
    assert g.hard[1] == pytest.approx(300 / 7)
    assert g.pct_within == pytest.approx(100 / 3)
    assert g.passed is False
    assert g.rma is not None
    assert g.rma.slope == pytest.approx(2.0)
    assert g.rma.intercept == pytest.approx(1.0)
    assert g.rma.se_slope == pytest.approx(0.0, abs=1e-9)


def test_thompson_howarth_recovers_sigma() -> None:
    rng = np.random.default_rng(7)
    sigma0, k = 0.02, 0.05
    c = rng.uniform(0.1, 10.0, 20000)
    s = sigma0 + k * c
    pairs = [Pair(str(i), "g", float(ci + rng.normal(0, si)), float(ci + rng.normal(0, si)))
             for i, (ci, si) in enumerate(zip(c, s, strict=True))]  # fmt: skip
    g = analyse(pairs, Options(th_group=101, precision_at=(1.0,)))[0]
    assert g.th is not None
    assert g.th.k == pytest.approx(k, rel=0.06)
    assert g.th.sigma0 == pytest.approx(sigma0, abs=0.01)
    assert g.th.precision_pct(1.0) == pytest.approx(200 * (sigma0 + k), rel=0.1)
    # E[CV_i^2] = 2 E[d^2] / (2c)^2 = (sigma_c / c)^2 for small errors
    assert g.cv_rms_pct == pytest.approx(100 * math.sqrt(np.mean((s / c) ** 2)), rel=0.05)


def test_umpire_bias_matches_paired_t() -> None:
    rng = np.random.default_rng(3)
    a = rng.lognormal(0, 0.8, 60)
    b = a * 1.05 + rng.normal(0, 0.02, 60)
    g = analyse([Pair(str(i), "u", float(x), float(y)) for i, (x, y) in
                 enumerate(zip(a, b, strict=True))], Options(confidence=0.9))[0]  # fmt: skip
    ref = stats.ttest_rel(b, a)
    assert g.t_stat == pytest.approx(ref.statistic)
    assert g.p_value == pytest.approx(ref.pvalue)
    assert g.rel_bias_pct == pytest.approx((b.mean() / a.mean() - 1) * 100)
    half = stats.t.ppf(0.95, 59) * (b - a).std(ddof=1) / math.sqrt(60)
    assert g.diff_ci[1] - g.diff_ci[0] == pytest.approx(2 * half)
    assert g.rma is not None
    assert not g.rma.slope_ci[0] <= 1 <= g.rma.slope_ci[1]


def test_cli(tmp_path: Path) -> None:
    f = tmp_path / "p.csv"
    rows = ["sample;type;au;au_d"] + [f"S{i};{'PULP' if i % 2 else 'FIELD'};{1 + i % 7};"
                                      f"{(1 + i % 7) * 1.1:.3f}" for i in range(40)]  # fmt: skip
    f.write_text("\n".join(rows).replace(".", ","), encoding="utf-8")
    p = build_parser()
    out = io.StringIO()
    args = p.parse_args(["qaqc-dup", str(f), "--a", "AU", "--b", "au_d", "--group", "type",
                         "--hard-limit", "10", "--pass-pct", "90", "--th-group", "5",
                         "--precision-at", "2", "--png", str(tmp_path / "d.png"),
                         "--csv", str(tmp_path / "d.csv")])  # fmt: skip
    assert cli_qaqc.dup_command(args, out) == 0
    text = out.getvalue()
    assert "[FIELD] 20 pairs" in text
    assert "[all] 40 pairs" in text
    assert "HARD <= 10 %: 100.0 % (required 90 %) PASS" in text
    assert (tmp_path / "d.png").stat().st_size > 0
    out = io.StringIO()
    args = p.parse_args(["qaqc-umpire", str(f), "--a", "au", "--b", "au_d"])
    cli_qaqc.umpire_command(args, out)
    assert "mean bias significant" in out.getvalue()
    assert "proportional bias" in out.getvalue()
    assert qaqc_pairs.read_pairs(f, "au", "au_d")[0].b == pytest.approx(1.1)
