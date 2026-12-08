"""Point cloud dialog and 3D drawing (offscreen Qt)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from minecore import pointcloud as pc
from minecore.gui.app import MainWindow
from minecore.gui.pointcloud import PointCloudDialog
from minecore.project import Project
from minecore.surfaces import Surface, save_surface


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_point_cloud_dialog(qapp: QApplication, tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    xyz = np.column_stack([rng.uniform(0, 50, 5000), rng.uniform(0, 50, 5000), np.zeros(5000)])
    xyz[:50, 2] += 3.0  # a vehicle-like cluster is not needed: scattered high points
    las = tmp_path / "a.las"
    pc.write_las(las, pc.PointCloud(xyz))
    window = MainWindow()
    project = Project.create(tmp_path / "p.mcproj", "p")
    window._set_project(project)
    save_surface(project, "duz", Surface(np.array([[0, 0, -1], [60, 0, -1], [0, 60, -1],
                                                  [60, 60, -1]], float)))  # fmt: skip
    d = PointCloudDialog(project, window)
    d.import_file(str(las), "A")
    assert pc.cloud_names(project) == ["A"]
    d.k_cloud.setCurrentText("A")
    d.k_out.setText("T")
    d.thin()
    d.g_cloud.setCurrentText("A")
    d.g_out.setText("G")
    d.ground()
    assert "Zemin" in d.g_result.text()
    d.y_cloud.setCurrentText("G")
    d.y_out.setText("Y")
    d.make_surface()
    d.d_cloud.setCurrentText("G")
    d.d_surface.setCurrentText("duz")
    d.d_out.setText("S")
    dev = d.compare()
    assert dev.p50 == pytest.approx(1.0)
    d.export_asc(str(tmp_path / "s.asc"))
    d.e_cloud.setCurrentText("S")
    d.export_file(str(tmp_path / "s.laz"))
    assert (tmp_path / "s.laz").stat().st_size > 0
    window.refresh()  # draws the clouds (dz colours, elevation colours)
    window.run_command("YARDIM")
