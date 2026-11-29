"""3D view tools in the workbench (offscreen Qt): clipping box, identify, labels, hiding."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from minecore.blockmodel import BlockModel, Grid
from minecore.gui.app import MainWindow
from minecore.gui.view3d import LabelDialog
from minecore.project import Project
from minecore.solids import save_solid
from minecore.viewtools import ClipBox, LabelOptions

SAMPLE = Path(__file__).resolve().parents[3] / "python" / "minecore" / "gui" / "sample"


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_clip_identify_labels(qapp: QApplication, tmp_path: Path) -> None:
    window = MainWindow()
    project = Project.create(tmp_path / "p.mcproj", "p")
    window._set_project(project)
    window.run_command(f'drillholes import "{SAMPLE}"')
    assert window.project is not None
    assert window.db is not None
    geo = window.scene().holes
    hole, g = next(iter(geo.items()))
    collar = np.asarray(g.collar)
    grid = Grid(tuple(collar - 50.0), (10.0, 10.0, 10.0), (10, 10, 10))  # type: ignore[arg-type]
    BlockModel.create(window.project, "BM", grid).set_attributes(
        {"au": grid.centroids()[:, 2] * 0 + 1.5}, {}, "au"
    )
    save_solid(window.project, "kutu", ClipBox(tuple(collar), (20.0, 20.0, 20.0)).solid())  # type: ignore[arg-type]
    window.refresh()
    window.block_by.setCurrentText("BM / au")

    window.fit_clip_box()
    assert window.clip_bar.enabled.isChecked()
    box = window.clip_box()
    assert box is not None
    assert box.contains(collar[None, :])[0]

    window.clip_bar.set_box(ClipBox(tuple(collar - [0, 0, 20]), (40.0, 40.0, 40.0)))  # type: ignore[arg-type]
    report = window.clip_report(density=2.5, ask=False)
    assert report is not None
    assert report.blocks == 4 * 4 * 4
    assert report.block_tonnes == pytest.approx(64 * 1000 * 2.5)
    assert report.solids["kutu"][0] == pytest.approx(20 * 20 * 10)  # the upper 10 m of the cube
    assert report.holes >= 1
    assert "blocks 64" in window.box_report_dialog.text.toPlainText()
    assert window.box_report_dialog.write_dxf(str(tmp_path / "k.dxf")) > 0

    on_hole = g.at(np.array([5.0]))[0]
    hits = window.identify_point(on_hole)
    kinds = {h.kind for h in hits}
    assert {"block", "hole", "solid"} <= kinds
    assert window.selection.tree.topLevelItemCount() == len(hits)
    window.hide_object("solid", "kutu")
    assert ("solid", "kutu") in window.hidden
    assert "kutu" not in window.scene().solids
    window.show_all_objects()
    assert "kutu" in window.scene().solids

    dialog = LabelDialog(["assay / AU_PPM"], ["au"], None)
    dialog.interval.setCurrentText("assay / AU_PPM")
    dialog.hole_depth.setChecked(True)
    opts = dialog.options()
    assert opts.interval == ("assay", "AU_PPM")
    window.label_options = opts
    window.redraw()
    n = window.write_labels(opts, tmp_path / "e.csv")
    rows = (tmp_path / "e.csv").read_text(encoding="utf-8").splitlines()
    assert len(rows) == n + 1
    assert any(r.split(",")[3] == hole for r in rows[1:])
    window.clip_bar.enabled.setChecked(False)
    assert window.write_labels(LabelOptions(), tmp_path / "all.dxf") == len(geo)
    window.close()
