"""Discontinuities dialog (offscreen Qt)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget

from minecore.gui.geotech import GeotechDialog


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_stereonet_and_kinematics(qapp: QApplication, tmp_path: Path) -> None:
    f = tmp_path / "j.csv"
    f.write_text("\n".join(f"{45 + k % 4},{88 + k % 6}" for k in range(15)) + "\n")
    parent = QWidget()
    d = GeotechDialog(parent)
    d.file.setText(str(f))
    d.count.setValue(1)
    d.slope_dip.setValue(60)
    d.slope_dd.setValue(90)
    d.friction.setValue(30)
    d.stereonet()
    assert "J1" in d.out.toPlainText()
    assert d.image.pixmap() is not None
    d.kinematic()
    assert "planar sliding : 15 of 15" in d.out.toPlainText()
