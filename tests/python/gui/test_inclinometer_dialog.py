"""Inclinometer dialog (offscreen Qt)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget

from minecore.gui.inclinometer import InclinometerDialog


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_run(qapp: QApplication, tmp_path: Path) -> None:
    f = tmp_path / "i.csv"
    rows = ["date,depth,a0,a180,b0,b180"]
    for date, add in (("2026-10-01", 0), ("2026-11-01", 300)):
        rows += [f"{date},{d},{100 + add},{-100 - add},50,-50" for d in (0.5, 1.0, 1.5)]
    f.write_text("\n".join(rows), encoding="utf-8")
    parent = QWidget()
    d = InclinometerDialog(parent)
    d.file.setText(str(f))
    d.interval.setValue(0.5)
    d.constant.setValue(25000)
    d.run()
    # 3 intervals x 0.5 m x 600 / 50000 = 18 mm
    assert "top displacement A 18.00 mm" in d.out.toPlainText()
