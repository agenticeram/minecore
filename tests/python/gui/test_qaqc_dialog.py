"""QA/QC dialog (offscreen Qt)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget

from minecore.gui.qaqc import QaqcDialog


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_run(qapp: QApplication, tmp_path: Path) -> None:
    f = tmp_path / "a.csv"
    f.write_text("sample,type,batch,standard,au\nS1,,B1,,4\nK1,BLANK,B1,,0.2\n"
                 "C1,CRM,B1,A,1.0\nC2,CRM,B2,A,1.2\n", encoding="utf-8")  # fmt: skip
    lib = tmp_path / "crm.csv"
    lib.write_text("standard,expected,sd\nA,1.0,0.05\n", encoding="utf-8")
    parent = QWidget()
    d = QaqcDialog(parent)
    d.file.setText(str(f))
    d.grade.addItem("au")
    d.library.setText(str(lib))
    d.rules["1-3s"].setChecked(True)
    d.blank_limit.setValue(0.05)
    d.run(None)
    text = d.out.toPlainText()
    assert "failed batches (re-assay): B2" in text
    assert "FAIL blank K1" in text
