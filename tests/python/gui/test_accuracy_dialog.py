"""Check point accuracy dialog (offscreen Qt)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget

from minecore.gui.accuracy import AccuracyDialog
from minecore.project import Project


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_points_mode(qapp: QApplication, tmp_path: Path) -> None:
    ref = tmp_path / "k.csv"
    ref.write_text("A;0;0;10\nB;10;0;10\nC;10;10;10\n", encoding="utf-8")
    mea = tmp_path / "m.csv"
    mea.write_text("A;0.02;0;10.03\nB;10;0.02;9.97\nC;10.02;10;10.03\n", encoding="utf-8")
    parent = QWidget()
    with Project.create(tmp_path / "a.mcproj", "a") as project:
        d = AccuracyDialog(project, parent)
        d.reference.setText(str(ref))
        d.measured.setText(str(mea))
        d.v_limit.setValue(0.05)
        d.compute()
        text = d.out.toPlainText()
        assert "3 check points (points)" in text
        assert "RMSE_z 0.0300 <= 0.05 m: PASS" in text
