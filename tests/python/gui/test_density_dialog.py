"""Density dialog (offscreen Qt)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget

from minecore.gui.density import DensityDialog


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_run(qapp: QApplication, tmp_path: Path) -> None:
    f = tmp_path / "m.csv"
    f.write_text("sample,lito,fe,mass_air,mass_water\nA,OX,10,265,165\nB,OX,20,270,170\n"
                 "C,OX,30,290,180\nD,SUL,5,300,190\n", encoding="utf-8")  # fmt: skip
    parent = QWidget()
    d = DensityDialog(parent, None)
    d.file.setText(str(f))
    d.domain.addItem("lito")
    d.domain.setCurrentText("lito")
    d.grades.setText("fe")
    d.run(None)
    text = d.out.toPlainText()
    assert "measurements: 4, used 4" in text
    assert "OX" in text
    assert "regression on fe" in text
