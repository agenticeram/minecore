"""Rock mass classification dialog (offscreen Qt)."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget

from minecore.gui.rockmass import RockMassDialog


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_q_and_hoek_brown(qapp: QApplication) -> None:
    parent = QWidget()
    d = RockMassDialog(parent)
    for box, v in ((d.q_rqd, 80), (d.q_jn, 9), (d.q_jr, 3), (d.q_ja, 1), (d.q_jw, 1),
                   (d.q_srf, 1)):  # fmt: skip
        box.setValue(v)
    d.q()
    assert "Q = 26.7: good" in d.out.toPlainText()
    d.h_sci.setValue(50)
    d.h_gsi.setValue(50)
    d.h_mi.setValue(10)
    d.h_s3.setValue(5)
    d.hoek_brown()
    assert "phi'" in d.out.toPlainText()
    d.s_rmr.setValue(60)
    d.s_joint.setText("40/100")
    d.s_slope.setText("60/110")
    d.s_method.setCurrentText("presplit")
    d.smr()
    assert "SMR = 41.2" in d.out.toPlainText()
