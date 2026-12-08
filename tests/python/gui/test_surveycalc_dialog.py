"""Network tab of the survey computations dialog (offscreen Qt)."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget

from minecore.gui.surveycalc import SurveyCalcDialog


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_adjust_in_dialog(qapp: QApplication) -> None:
    parent = QWidget()
    d = SurveyCalcDialog(parent, "adjust")
    d.n_text.setPlainText(
        "KNOWN K1 1000 1000\nKNOWN K2 1100 1100\nDIST K1 P 100 10\nDIST K2 P 100 10\n"
        "APPROX P 1000.3 1099.8\n"
    )
    d.run_adjust()
    text = d.n_out.toPlainText()
    assert "1000.0000" in text
    assert "1100.0000" in text
