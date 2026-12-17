"""Normal score transform and back-transform (JK28)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

from minecore import cli
from minecore.estimation import nscore as ns


def test_equal_weights_hazen_scores() -> None:
    v = np.array([5.0, 1.0, 3.0, 2.0, 4.0])
    t = ns.fit(v)
    assert t.values == pytest.approx([1, 2, 3, 4, 5])
    assert t.scores == pytest.approx(norm.ppf((np.arange(1, 6) - 0.5) / 5))
    assert t.forward(np.array([3.0]))[0] == pytest.approx(0.0, abs=1e-12)


def test_weights_and_ties() -> None:
    # weight 2 on value 1 is the same as two samples of 1: tie shares one score
    a = ns.fit(np.array([1.0, 2.0, 3.0]), np.array([2.0, 1.0, 1.0]))
    b = ns.fit(np.array([1.0, 1.0, 2.0, 3.0]))
    assert a.scores == pytest.approx(b.scores)
    assert a.cdf[0] == pytest.approx(0.25)  # mean of 1/8 and 3/8


def test_lognormal_scores_are_standard_normal() -> None:
    rng = np.random.default_rng(3)
    v = rng.lognormal(0, 1.5, 5000)
    t = ns.fit(v)
    y = t.forward(v)
    assert y.mean() == pytest.approx(0.0, abs=1e-3)
    assert y.std() == pytest.approx(1.0, abs=0.01)
    # a lognormal value's score is its standardised log
    assert np.corrcoef(y, np.log(v))[0, 1] > 0.999


def test_back_transform_round_trip_and_tails() -> None:
    t = ns.fit(np.array([1.0, 2.0, 4.0, 8.0]))
    assert t.back(t.scores) == pytest.approx(t.values)
    # without limits: clamped to the table ends
    assert t.back(np.array([-5.0, 5.0])) == pytest.approx([1.0, 8.0])
    # linear tails in probability: halfway in p between 0 and p0 -> halfway to zmin
    p0 = t.cdf[0]
    y = norm.ppf(p0 / 2)
    assert t.back(np.array([y]), zmin=0.0)[0] == pytest.approx(0.5)
    p1 = t.cdf[-1]
    y = norm.ppf((1 + p1) / 2)
    assert t.back(np.array([y]), zmax=20.0)[0] == pytest.approx(14.0)


def test_cli_round_trip(tmp_path: Path) -> None:
    rows = [f"S{i};{v}".replace(".", ",") for i, v in enumerate([0.5, 1.2, 3.3, 0.8, 9.9, 2.1])]
    f = tmp_path / "a.csv"
    f.write_text("\n".join(["id;au", *rows, "S9;-"]), encoding="utf-8")
    out = io.StringIO()
    assert cli.main(["nscore", str(f), "--grade", "au", "--out", str(tmp_path / "n.csv"),
                     "--table", str(tmp_path / "t.csv")], out=out) == 0  # fmt: skip
    assert "transformed 6" in out.getvalue()
    lines = (tmp_path / "n.csv").read_text().splitlines()
    assert lines[0] == "id;au;au_ns"
    assert lines[-1] == "S9;-;"
    assert cli.main(["backtr", str(tmp_path / "n.csv"), "--score", "au_ns", "--table",
                     str(tmp_path / "t.csv"), "--out", str(tmp_path / "b.csv")],
                    out=io.StringIO()) == 0  # fmt: skip
    back = [r.split(";")[-1] for r in (tmp_path / "b.csv").read_text().splitlines()[1:7]]
    assert [float(x.replace(",", ".")) for x in back] == pytest.approx(
        [0.5, 1.2, 3.3, 0.8, 9.9, 2.1], rel=1e-5
    )
