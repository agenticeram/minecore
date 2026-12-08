"""Bench check dialog (offscreen Qt)."""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget

from minecore import surfaces
from minecore.gui.benchcheck import BenchCheckDialog
from minecore.project import Project
from minecore.surfaces import Surface


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_bench_check_in_dialog(qapp: QApplication, tmp_path: Path) -> None:
    run = 10 / math.tan(math.radians(60))
    xs = [-20.0, 0.0, run, run + 10, 2 * run + 10, 2 * run + 30]
    zs = [100.0, 100.0, 90.0, 90.0, 80.0, 80.0]
    pts = [[x, y, z] for x, z in zip(xs, zs, strict=True) for y in np.arange(0, 40.01, 2.0)]
    parent = QWidget()
    with Project.create(tmp_path / "b.mcproj", "b") as project:
        surfaces.save_surface(project, "asbuilt", Surface(np.array(pts)))
        d = BenchCheckDialog(project, parent)
        d.spacing.setValue(10)
        d.reach.setValue(30)
        d.min_length.setValue(10)
        d.check.setChecked(True)
        d.d_angle.setValue(60)
        d.d_angle_tol.setValue(2)
        d.d_height.setValue(10)
        d.d_height_tol.setValue(0.5)
        d.d_berm.setValue(9)
        d.run()
        text = d.out.toPlainText()
        assert "crest lines       : 2" in text, text
        assert "face angle, deg" in text
