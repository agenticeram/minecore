"""Assay QA/QC (JK10, JK11): Westgard rules, bias, failed batches and blank
carry-over on a hand-built sequence with known answers."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

from minecore import qaqc
from minecore.cli import main


def test_westgard_rules() -> None:
    z = np.array([0.5, 3.5, 2.1, 2.2, -2.5, 1.1, 1.2, 1.3, 1.4, -0.1])
    f = qaqc.westgard(z, qaqc.parse_rules("1-2s,1-3s,2-2s,R-4s,4-1s,3x"))
    hits = {rule: [i for i, x in enumerate(f) if rule in x] for rule in qaqc.parse_rules(
        "1-3s,2-2s,R-4s,4-1s,3x")}  # fmt: skip
    assert hits["1-3S"] == [1]
    assert hits["2-2S"] == [1, 2, 3]
    assert hits["R-4S"] == [3, 4]
    assert hits["4-1S"] == [5, 6, 7, 8]
    # runs of 3 on one side: rows 0-3 (+) and 5-8 (+)
    assert hits["3X"] == [0, 1, 2, 3, 5, 6, 7, 8]
    assert f[0] == ["3X"]


def _files(tmp: Path) -> tuple[Path, Path]:
    lines = ["SAMPLE;TYPE;BATCH;STANDARD;AU"]
    # batch B1: CRM A 1.00 and 1.02 (expected 1.0, sd 0.05) pass; blank after 12 g/t fails
    # batch B2: CRM A 1.20 (z = +4) fails
    rows = [
        ("S1", "", "B1", "", "0,50"), ("C1", "CRM", "B1", "A", "1,00"),
        ("S2", "", "B1", "", "12,0"), ("K1", "BLANK", "B1", "", "0,030"),
        ("C2", "CRM", "B1", "A", "1,02"), ("S3", "", "B2", "", "0,20"),
        ("K2", "BLANK", "B2", "", "<0,005"), ("C3", "CRM", "B2", "A", "1,20"),
        ("C4", "CRM", "B2", "ZZ", "5"),
    ]  # fmt: skip
    lines += [";".join(r) for r in rows]
    samples = tmp / "a.csv"
    samples.write_text("\n".join(lines), encoding="utf-8")
    lib = tmp / "crm.csv"
    lib.write_text("standard,expected,sd\nA,1.0,0.05\n", encoding="utf-8")
    return samples, lib


def test_crm_and_blank(tmp_path: Path) -> None:
    samples, lib = _files(tmp_path)
    rows = qaqc.read_samples(samples, "au")
    res = qaqc.evaluate(rows, qaqc.read_certificates(lib), ["1-3S"], 0.005 * 5)
    (a,) = res.crm
    assert a.n == 3
    assert a.mean == pytest.approx(3.22 / 3)
    assert a.bias_pct == pytest.approx((3.22 / 3 - 1) * 100)
    assert a.n_fail == 1
    assert res.failed_batches == ["B2"]
    assert res.unknown_standards == ["ZZ"]
    assert res.blank is not None
    assert res.blank.n_fail == 1
    k1 = next(r for r in rows if r.sample == "K1")
    assert (k1.status, k1.prev_sample, k1.prev_grade) == ("FAIL", "S2", 12.0)
    k2 = next(r for r in rows if r.sample == "K2")
    assert (k2.value, k2.status, k2.prev_sample) == (0.005, "PASS", "S3")


def test_cli(tmp_path: Path) -> None:
    samples, lib = _files(tmp_path)
    out = io.StringIO()
    argv = ["qaqc", str(samples), "--grade", "AU", "--crm-library", str(lib),
            "--rules", "1-3s,2-2s", "--detection-limit", "0.005", "--dl-factor", "5",
            "--csv", str(tmp_path / "q.csv"), "--png", str(tmp_path / "q.png")]  # fmt: skip
    code = main(argv, out=out)
    assert code == 0
    text = out.getvalue()
    assert "failed batches (re-assay): B2" in text
    assert "FAIL blank K1" in text
    assert (tmp_path / "q.png").stat().st_size > 0
