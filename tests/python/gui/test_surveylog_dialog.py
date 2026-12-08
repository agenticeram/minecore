"""Survey logbook dialog (offscreen Qt)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QDate
from PySide6.QtWidgets import QApplication, QWidget

from minecore.gui.surveylog import SurveyLogDialog
from minecore.project import Project


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_add_entry_and_report(qapp: QApplication, tmp_path: Path) -> None:
    parent = QWidget()
    with Project.create(tmp_path / "s.mcproj", "s") as project:
        d = SurveyLogDialog(project, parent)
        d.date.setDate(QDate(2026, 11, 5))
        d.surveyor.setText("Ali")
        d.add()
        assert d.list.count() == 1
        d.month.setDate(QDate(2026, 11, 1))
        d.pdf.setText(str(tmp_path / "r.pdf"))
        d.report()
        assert "1. Survey logbook (1 entries)" in d.out.toPlainText()
        assert (tmp_path / "r.pdf").exists()
