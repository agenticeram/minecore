"""Underground scan conformance dialog (offscreen Qt)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget

from minecore import pointcloud, strings
from minecore.gui.scanconform import ScanConformDialog
from minecore.project import Project
from minecore.strings import String


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_drive_scan_in_dialog(qapp: QApplication, tmp_path: Path) -> None:
    t = np.linspace(0, 2 * np.pi, 181)[:-1]
    ring = np.column_stack([2.5 * np.cos(t), 2 + 2.5 * np.sin(t)])
    scan = np.vstack([np.column_stack([np.full(len(ring), x), ring[:, 0], 100 + ring[:, 1]])
                      for x in np.arange(0, 20.01, 0.5)])  # fmt: skip
    parent = QWidget()
    with Project.create(tmp_path / "s.mcproj", "s") as project:
        pointcloud.save_cloud(project, "tarama", pointcloud.PointCloud(scan))
        line = np.array([[0.0, 0.0, 100.0], [20.0, 0.0, 100.0]])
        strings.save_strings(project, "eksen", [String(line, False, "EKSEN")])
        d = ScanConformDialog(project, parent, "drive")
        d.d_width.setValue(4.0)
        d.d_wall.setValue(3.0)
        d.d_rise.setValue(1.0)
        d.d_interval.setValue(5.0)
        d.d_slice.setValue(1.0)
        d.d_search.setValue(2.0)
        d.drive()
        text = d.out.toPlainText()
        assert "sections: 5; floor left out" in text, text
        assert len(strings.load_strings(project, "tarama_profilleri")) == 5
