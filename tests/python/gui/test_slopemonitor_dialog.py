"""Slope monitoring dialog (offscreen Qt)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget

from minecore.gui.slopemonitor import SlopeMonitorDialog


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_run(qapp: QApplication, tmp_path: Path) -> None:
    f = tmp_path / "r.csv"
    rows = ["point,time,east,north,elevation"]
    rows += [f"A,2026-11-01T{h:02d}:00,{500 + 0.001 * h:.4f},1000,300" for h in range(24)]
    f.write_text("\n".join(rows), encoding="utf-8")
    parent = QWidget()
    d = SlopeMonitorDialog(parent)
    d.file.setText(str(f))
    d.hours.setValue(4)
    d.levels.setText("Yeşil:0,Kırmızı:100")
    d.run()
    text = d.out.toPlainText()
    assert "1 points, velocity window 4 h" in text
    assert "Yeşil" in text
