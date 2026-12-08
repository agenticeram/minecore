"""Field survey and stake-out dialog (offscreen Qt)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget

from minecore import strings
from minecore.gui.fieldsurvey import FieldSurveyDialog
from minecore.project import Project


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_field_then_stake_check(qapp: QApplication, tmp_path: Path) -> None:
    codes = tmp_path / "c.csv"
    codes.write_text("SEV;SEV;line;breakline\n", encoding="utf-8")
    pts = tmp_path / "p.csv"
    pts.write_text("1;0;0;100;SEV\n2;10;0;101;SEV\n3;20;0;102;SEV\n", encoding="utf-8")
    meas = tmp_path / "m.csv"
    meas.write_text("o1;5;0.01;100.5\n", encoding="utf-8")
    parent = QWidget()
    with Project.create(tmp_path / "d.mcproj", "d") as project:
        d = FieldSurveyDialog(project, parent, "field")
        d.f_file.setText(str(pts))
        d.f_codes.setText(str(codes))
        d.f_set.setText("sev")
        d.import_field()
        assert len(strings.load_strings(project, "sev")) == 1
        assert d.s_strings.currentText() == "sev"
        d.c_file.setText(str(meas))
        d.c_plan.setValue(0.05)
        d.c_z.setValue(0.05)
        d.stake_check()
        assert "1 points checked, 0 outside tolerance" in d.out.toPlainText()
        d.s_interval.setValue(5.0)
        d.stakeout()
        assert d.out.toPlainText().count("\n") == 6  # header + chainage 0, 5, 10, 15, 20
