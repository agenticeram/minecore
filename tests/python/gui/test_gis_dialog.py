"""Licence tab of the GIS dialog (offscreen Qt)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget

from minecore.coords import CrsDefinition, ProjectedSystem
from minecore.gui.gis import GisDialog
from minecore.project import Project
from minecore.strings import String, save_strings


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_licence_check_in_dialog(qapp: QApplication, tmp_path: Path) -> None:
    p = Project.create(tmp_path / "g.mcproj", "g")
    p.set_coordinate_system(ProjectedSystem(CrsDefinition.from_user_input("EPSG:5254")))
    save_strings(p, "yol", [String(np.array([[5e5, 4.4e6, 0], [5e5 + 300, 4.4e6, 0.0]]), False)])
    corners = tmp_path / "kose.txt"
    corners.write_text("1 499900 4399900\n2 500100 4399900\n3 500100 4400100\n4 499900 4400100\n")
    parent = QWidget()
    d = GisDialog(p, parent, "licence")
    d.r_file.setText(str(corners))
    d.r_crs.setCurrentText("EPSG:5254")
    d.r_name.setText("R")
    d.import_licence()
    assert "4.0000 ha" in d.k_summary.text()
    d.k_safety.setValue(10.0)
    d.run_check()
    assert d.k_table.rowCount() == 1
    item = d.k_table.item(0, 2)
    assert item is not None
    assert item.text() == "DIŞARIDA"
    p.close()
