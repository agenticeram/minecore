"""Contact analysis (JK17) and top cut selection (JK18)."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

from minecore import cli
from minecore import contact as ct
from minecore import topcut as tc


def _holes(tmp_path: Path, grade_b: object) -> Path:
    """20 holes, 1 m samples, domain A 0-20 m above B 20-40 m."""
    rng = np.random.default_rng(7)
    lines = ["hole;from;to;dom;au"]
    for h in range(20):
        for i in range(40):
            dom = "A" if i < 20 else "B"
            d = (i + 0.5) - 20.0  # distance into B
            g = 1.0 if dom == "A" else grade_b(d)  # type: ignore[operator]
            g += rng.normal(0, 0.05)
            lines.append(f"H{h};{i};{i + 1};{dom};{str(round(g, 4)).replace('.', ',')}")
    f = tmp_path / "s.csv"
    f.write_text("\n".join(lines), encoding="utf-8")
    return f


def _run(f: Path) -> ct.PairResult:
    rows = ct.read_intervals(f, ct.Columns("au", domain="dom"))
    opt = ct.Options("A", "B", 1.0, 18.0, alpha=0.05, tolerance=0.1)
    return ct.analyse(rows, opt)[0]


def test_hard_contact(tmp_path: Path) -> None:
    p = _run(_holes(tmp_path, lambda d: 3.0))
    assert len(p.contacts) == 20
    assert p.near_a == pytest.approx(1.0, abs=0.03)
    assert p.near_b == pytest.approx(3.0, abs=0.03)
    assert p.decision == "hard"


def test_soft_contact_sharing_distance(tmp_path: Path) -> None:
    # B grades rise linearly from 1 at the contact to 3 at 6 m: bins out to
    # 5 m differ from 3 by more than 10 %, the 5-6 m bin (2.83) does not
    p = _run(_holes(tmp_path, lambda d: min(3.0, 1.0 + 2.0 * d / 6.0)))
    assert p.decision == "soft"
    assert p.trans_a == 0.0
    assert p.sharing == pytest.approx(5.0)


def test_deciles_match_hand_values() -> None:
    v = np.arange(1.0, 101.0)
    data = tc.Data(v, np.ones(100), False, 100, 0)
    opt = tc.Options(percentiles=[], caps=[90.0], decile_share=0.15)
    res = tc.analyse(data, opt)
    assert res.deciles[9].metal_share == pytest.approx(955 / 5050)
    assert res.percentiles[9].metal_share == pytest.approx(100 / 5050)
    assert all(g.n == 10 for g in res.deciles)
    user = next(c for c in res.caps if c.label == "user")
    assert user.capped == 10
    assert user.metal_removed == pytest.approx(55 / 5050)
    assert res.flags
    assert "top decile" in res.flags[0]


def test_log_break_two_populations() -> None:
    n = 400
    z = norm.ppf((np.arange(1, n + 1) - 0.5) / n)
    y = np.where(z < 1.0, z, 1.0 + 3.0 * (z - 1.0))  # slope 1 then 3 above z = 1
    brk = tc.log_break(np.exp(y))
    assert brk == pytest.approx(math.e, rel=0.1)


def test_cli_contact_and_topcut(tmp_path: Path) -> None:
    f = _holes(tmp_path, lambda d: 3.0)
    out = io.StringIO()
    code = cli.main(["contact", str(f), "--grade", "au", "--domain", "dom", "--bin", "2",
                     "--max-distance", "10", "--alpha", "0.05", "--tolerance", "0.1",
                     "--png", str(tmp_path / "k.png")], out)  # fmt: skip
    assert code == 0
    assert "contact A | B: 20 contacts" in out.getvalue()
    assert "indication: hard" in out.getvalue()
    out = io.StringIO()
    capped = tmp_path / "c.csv"
    code = cli.main(["topcut", str(f), "--grade", "au", "--domain", "dom", "--only", "B",
                     "--apply", "3", "--csv", str(capped), "--png", str(tmp_path / "t.png")],
                    out)  # fmt: skip
    assert code == 0
    assert "samples: 400" in out.getvalue()
    assert capped.read_text(encoding="utf-8").splitlines()[0].endswith(";au_cap")
