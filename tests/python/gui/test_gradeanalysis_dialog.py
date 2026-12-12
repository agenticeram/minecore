"""Contact / top cut dialog (offscreen Qt)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget

from minecore.gui.gradeanalysis import GradeAnalysisDialog


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_run(qapp: QApplication, tmp_path: Path) -> None:
    lines = ["hole,from,to,dom,au"]
    for h in range(3):
        lines += [f"H{h},{i},{i + 1},{'A' if i < 10 else 'B'},{1 + (i >= 10) * 2 + 0.01 * (i % 3)}"
                  for i in range(20)]  # fmt: skip
    f = tmp_path / "s.csv"
    f.write_text("\n".join(lines), encoding="utf-8")
    parent = QWidget()
    d = GradeAnalysisDialog(parent, "contact")
    d.file.setText(str(f))
    d.grade.setEditText("au")
    d.domain_col.setEditText("dom")
    d.maxd.setValue(8.0)
    d.run()
    assert "contact A | B: 3 contacts" in d.out.toPlainText()
    d.mode.setCurrentIndex(1)
    d.run()
    assert "decile analysis" in d.out.toPlainText()
