"""Check point accuracy (OC12) against hand-computed statistics."""

from __future__ import annotations

import argparse
import io
import math
from pathlib import Path

import numpy as np
import pytest

from minecore import cli_survey, surfaces
from minecore.project import Project
from minecore.survey import accuracy as acc
from minecore.survey.fieldcodes import FieldPoint

REF = [
    FieldPoint("K1", 500000.0, 4400000.0, 100.0),
    FieldPoint("K2", 500100.0, 4400000.0, 101.0),
    FieldPoint("K3", 500100.0, 4400100.0, 102.0),
    FieldPoint("K4", 500000.0, 4400100.0, 103.0),
]
# Errors (dY, dX, dZ): +-0.03 in Y and X, Z +0.02 / +0.06 (bias 0.04).
ERR = {"K1": (0.03, 0.03, 0.02), "K2": (-0.03, 0.03, 0.06)}
ERR |= {"K3": (0.03, -0.03, 0.02), "K4": (-0.03, -0.03, 0.06)}


def _measured() -> list[FieldPoint]:
    out = []
    for p in REF:
        e = ERR[p.name]
        out.append(FieldPoint(p.name, p.y + e[0], p.x + e[1], p.z + e[2]))
    return out


def test_point_statistics_by_hand() -> None:
    rep = acc.check(REF, measured=[*_measured(), FieldPoint("X9", 0.0, 0.0, 0.0)])
    assert rep.n == 4
    assert rep.extra == ["X9"]
    assert rep.y is not None
    assert rep.x is not None
    assert rep.y.mean == pytest.approx(0.0, abs=1e-9)
    assert rep.y.rmse == pytest.approx(0.03)
    assert rep.x.rmse == pytest.approx(0.03)
    # Z: mean 0.04, RMSE sqrt((2*0.02^2 + 2*0.06^2)/4) = sqrt(0.002), std (n-1).
    assert rep.z.mean == pytest.approx(0.04)
    assert rep.z.rmse == pytest.approx(math.sqrt(0.002))
    assert rep.z.std == pytest.approx(math.sqrt(4 * 0.02**2 / 3))
    assert rep.rmse_r == pytest.approx(math.sqrt(2) * 0.03)
    assert rep.rmse_3d == pytest.approx(math.sqrt(2 * 0.03**2 + 0.002))
    assert rep.nssda_h == pytest.approx(1.7308 * math.sqrt(2) * 0.03)
    assert rep.nssda_v == pytest.approx(1.96 * math.sqrt(0.002))
    assert not any(r.blunder for r in rep.rows)
    text = "\n".join(acc.report_lines(rep, h_limit=0.05, v_limit=0.04))
    assert "RMSE_r 0.0424 <= 0.05 m: PASS" in text
    assert "RMSE_z 0.0447 <= 0.04 m: FAIL" in text


def test_unequal_axes_nssda_rules() -> None:
    value, _ = acc._nssda_h(0.03, 0.04)
    assert value == pytest.approx(2.4477 * 0.035)
    value, note = acc._nssda_h(0.01, 0.04)
    assert math.isnan(value)
    assert "0.25 < 0.6" in note


def test_blunder_found() -> None:
    rng = np.random.default_rng(3)
    ref = [FieldPoint(f"P{i}", 10.0 * i, 5.0 * i, 50.0) for i in range(20)]
    mea = [FieldPoint(p.name, p.y, p.x, p.z + float(rng.normal(0, 0.01))) for p in ref]
    mea[7] = FieldPoint("P7", ref[7].y, ref[7].x, ref[7].z + 0.5)
    rep = acc.check(ref, measured=mea)
    assert [r.name for r in rep.rows if r.blunder] == ["P7"]


def test_surface_mode_vertical_only() -> None:
    gx, gy = np.meshgrid(np.arange(0.0, 101.0, 10.0), np.arange(0.0, 101.0, 10.0))
    dsm = surfaces.Surface(np.column_stack([gx.ravel(), gy.ravel(), 100.0 + 0.01 * gx.ravel()]))
    ref = [
        FieldPoint("A", 15.0, 25.0, 100.15 - 0.05),
        FieldPoint("B", 55.0, 75.0, 100.55 + 0.05),
        FieldPoint("C", 85.0, 5.0, 100.85 - 0.05),
        FieldPoint("OUT", 500.0, 5.0, 100.0),
    ]
    rep = acc.check(ref, surface=dsm)
    assert rep.mode == "surface"
    assert rep.missing == ["OUT"]
    assert rep.n == 3
    assert rep.z.rmse == pytest.approx(0.05)
    assert rep.z.mean == pytest.approx(0.05 / 3)
    assert math.isnan(rep.rows[0].dy)


def test_invalid() -> None:
    with pytest.raises(acc.AccuracyError, match="either"):
        acc.check(REF)
    with pytest.raises(acc.AccuracyError, match="twice"):
        acc.check([*REF, REF[0]], measured=_measured())
    with pytest.raises(acc.AccuracyError, match="at least two"):
        acc.check(REF, measured=_measured()[:1])


def test_cli_accuracy(tmp_path: Path) -> None:
    ref = tmp_path / "kontrol.csv"
    ref.write_text("\n".join(f"{p.name};{p.y};{p.x};{p.z}" for p in REF) + "\n", encoding="utf-8")
    mea = tmp_path / "model.csv"
    mea.write_text(
        "\n".join(f"{p.name};{p.y};{p.x};{p.z}" for p in _measured()) + "\n", encoding="utf-8"
    )
    table = tmp_path / "d.csv"
    Project.create(tmp_path / "p.mcproj", "p").close()
    args = argparse.Namespace(
        sv_command="accuracy",
        project=str(tmp_path / "p.mcproj"),
        reference=str(ref),
        measured=str(mea),
        surface=None,
        columns="name,y,x,z",
        h_limit=None,
        v_limit=0.05,
        csv=str(table),
    )
    out = io.StringIO()
    assert cli_survey.survey_command(args, out) == 0
    assert "4 check points (points)" in out.getvalue()
    assert "RMSE_z 0.0447 <= 0.05 m: PASS" in out.getvalue()
    lines = table.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5
    assert lines[1].startswith("K1,500000.000,4400000.000,100.000,0.0300,0.0300,0.0200")
