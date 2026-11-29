"""Drawing sheet dialog (offscreen Qt): plan, section and series on synthetic data."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget

from minecore.blockmodel import BlockModel, Grid
from minecore.gui.sheets import SheetDialog
from minecore.project import Project
from minecore.strings import String, save_strings
from minecore.surfaces import Surface, save_surface


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_sheet_dialog(qapp: QApplication, tmp_path: Path) -> None:
    with Project.create(tmp_path / "s.mcproj", "s") as project:
        grid = Grid((0.0, 0.0, 0.0), (10.0, 10.0, 10.0), (10, 10, 4))
        BlockModel.create(project, "BM", grid).set_attributes(
            {"au": grid.centroids()[:, 0] / 50.0}, {}, "au"
        )
        xx, yy = np.meshgrid(np.linspace(0, 100, 6), np.linspace(0, 100, 6))
        save_surface(project, "topo", Surface(np.column_stack([xx.ravel(), yy.ravel(),
                                                              40 + 0 * xx.ravel()])))  # fmt: skip
        line = np.array([[0.0, 50.0, 0.0], [100.0, 50.0, 0.0]])
        save_strings(project, "hat", [String(line, False)])
        parent = QWidget()
        d = SheetDialog(project, parent)
        d.model.setCurrentText("BM")
        assert d.attribute.currentText() == "au"
        d.classes.setText("0.5, 1 1.5")
        d.surfaces.item(0).setSelected(True)
        d.use_z.setChecked(True)
        d.z.setValue(15.0)
        d.scale.setCurrentText("500")
        d.t_title.setText("Plan 15")
        d.write(str(tmp_path / "plan.pdf"))
        assert d.sheet_result is not None
        assert d.sheet_result.pages[0].scale == 500
        assert d.sheet_result.pages[0].counts["blocks"] == 100
        d.view.setCurrentIndex(2)  # series with an index page
        d.line_set.setCurrentText("hat")
        d.spacing.setValue(20.0)
        d.count.setValue(2)
        d.scale.setCurrentText("Otomatik")
        d.write(str(tmp_path / "seri.pdf"))
        assert len(d.sheet_result.pages) == 3
        assert d.sheet_result.pages[1].counts["blocks"] == 40
        assert "3 sayfa" in d.summary.text()
