"""Survey logbook, control check and monthly report (OC20)."""

from __future__ import annotations

import io
import math
from pathlib import Path

import pytest

from minecore.cli import main
from minecore.project import Project
from minecore.survey import logbook as lb
from minecore.survey import stockpiles as sp
from minecore.survey.fieldcodes import FieldPoint


def test_control_check_by_hand() -> None:
    known = [FieldPoint("K1", 1000, 2000, 100), FieldPoint("K2", 1100, 2000, 101),
             FieldPoint("K3", 1200, 2050, 99)]  # fmt: skip
    meas = [FieldPoint("K1", 1000.012, 1999.991, 100.004), FieldPoint("K2", 1100.03, 2000.04, 101),
            FieldPoint("X9", 0, 0, 0)]  # fmt: skip
    c = lb.control_check(known, meas, plan_tolerance=0.02, z_tolerance=0.01)
    assert c.rows[0].plan == pytest.approx(0.015)
    assert c.rows[0].ok
    assert c.rows[1].plan == pytest.approx(0.05)
    assert not c.rows[1].ok
    assert not c.ok
    assert c.not_known == ["X9"]
    assert c.not_measured == ["K3"]
    with pytest.raises(lb.LogError):
        lb.control_check(known, meas, plan_tolerance=0, z_tolerance=0.01)


def test_cli_log_and_monthly_report(tmp_path: Path) -> None:
    proj = tmp_path / "l.mcproj"
    with Project.create(proj, "l") as project:
        for date, vol in (("2026-10-28", 1000.0), ("2026-11-27", 1250.0)):
            sp.save_survey(project, sp.StockpileResult(
                "ROM-1", "cevher", date, "plane", "triangle", vol, 0.0, 400.0, 400.0,
                math.nan, 2.0, "2026-10-01", "kum konisi"))  # fmt: skip
    known, meas = tmp_path / "k.csv", tmp_path / "m.csv"
    known.write_text("K1,1000,2000,100\nK2,1100,2000,101\n", encoding="utf-8")
    meas.write_text("K1,1000.012,1999.991,100.004\nK2,1100.005,2000.0,101.003\n", encoding="utf-8")
    out = io.StringIO()
    rc = main(
        ["survey", "log", str(proj), "--date", "2026-11-27", "--kind", "stockpile",
         "--surveyor", "A. Yilmaz", "--instrument", "GNSS RTK", "--known", str(known),
         "--measured", str(meas), "--plan-tol", "0.02", "--z-tol", "0.02"],
        out=out,
    )  # fmt: skip
    assert rc == 0, out.getvalue()
    assert "control check: PASS" in out.getvalue()
    main(["survey", "log", str(proj), "--date", "2026-10-03", "--kind", "topo",
          "--surveyor", "B"], out=io.StringIO())  # fmt: skip
    table = tmp_path / "ay_sonu.csv"
    table.write_text("material;m3;t\ncevher;12000;30000\n", encoding="utf-8")
    out = io.StringIO()
    pdf = tmp_path / "r.pdf"
    rc = main(
        ["survey", "report", str(proj), "--month", "2026-11", "--title", "Test Ocagi",
         "--table", "Ay sonu kazi", str(table), "--pdf", str(pdf)],
        out=out,
    )  # fmt: skip
    text = out.getvalue()
    assert rc == 0, text
    assert "1. Survey logbook (1 entries)" in text
    assert "250.0" in text  # ROM-1 change since 2026-10-28
    assert "500" in text  # tonnes change at 2 t/m3
    assert "4. Ay sonu kazi" in text
    assert pdf.read_bytes().startswith(b"%PDF")
    out = io.StringIO()
    main(["survey", "log-list", str(proj)], out=out)
    assert "2 entries" in out.getvalue()
