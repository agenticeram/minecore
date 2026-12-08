"""Blast prediction dialog (offscreen Qt)."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget

from minecore.gui.blastpredict import BlastPredictDialog


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_flyrock_and_vibration(qapp: QApplication) -> None:
    parent = QWidget()
    d = BlastPredictDialog(parent)
    d.l_k.setValue(13.5)
    d.l_d.setValue(115)
    d.l_rho.setValue(0.85)
    d.l_b.setValue(3.5)
    d.l_sh.setValue(3)
    d.l_sf.setValue(2)
    d.flyrock()
    assert "clearance distance" in d.out.toPlainText()
    d.v_k.setValue(1140)
    d.v_alpha.setValue(1.6)
    d.v_charge.setValue(100)
    d.v_limit.setValue(10)
    d.vibration()
    assert "max charge per delay" in d.out.toPlainText()
