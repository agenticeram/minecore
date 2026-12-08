"""Bench crest/toe dialog (offscreen Qt)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget

from minecore import strings, surfaces
from minecore.gui.benchlines import BenchLinesDialog
from minecore.project import Project
from minecore.strings import String


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def _wall() -> surfaces.Surface:
    xs = np.array([0.0, 5.0, 10.0, 11.0, 12.0, 13.0, 18.0, 23.0])
    bz = np.interp(xs, [0.0, 10.0, 13.0, 23.0], [0.0, 0.0, 10.0, 10.0])
    gx, gy = np.meshgrid(xs, np.arange(0.0, 11.0))
    gz = np.interp(gx, xs, bz)
    return surfaces.Surface(np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]))


def test_extract_and_check(qapp: QApplication, tmp_path: Path) -> None:
    parent = QWidget()
    with Project.create(tmp_path / "b.mcproj", "b") as project:
        surfaces.save_surface(project, "TARAMA", _wall())
        design = [String(np.array([[13.2, 0.0, 10.0], [13.2, 10.0, 10.0]]), False, "TEPE")]
        strings.save_strings(project, "tasarim", design)
        d = BenchLinesDialog(project, parent)
        d.face.setValue(45.0)
        d.min_len.setValue(1.0)
        d.design.setCurrentText("tasarim")
        d.crest_layers.setText("TEPE")
        d.tol.setValue(0.3)
        d.extract()
        text = d.out.toPlainText()
        assert "1 crest and 1 toe lines" in text
        assert "100.0%" in text  # crest 0.2 m from the design, within 0.3 m
        assert d.changed
        assert len(strings.load_strings(project, "basamak_kenarlari")) == 2
