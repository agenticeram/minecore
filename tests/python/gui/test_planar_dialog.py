"""Plane failure dialog (offscreen Qt)."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget

from minecore.gui.planar import PlanarDialog


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_planar_fs(qapp: QApplication) -> None:
    parent = QWidget()
    d = PlanarDialog(parent)
    d.h.setValue(30)
    d.face.setValue(60)
    d.plane.setValue(35)
    d.gamma.setValue(26)
    d.c.setValue(10)
    d.phi.setValue(30)
    d.fill.setValue(50)
    d.run()
    assert "factor of safety FS = 0.752" in d.out.toPlainText()
