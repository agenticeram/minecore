"""Duplicate / umpire dialog (offscreen Qt)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget

from minecore.gui.qaqcpairs import QaqcPairsDialog


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_run(qapp: QApplication, tmp_path: Path) -> None:
    f = tmp_path / "p.csv"
    f.write_text("sample,au,au_d\n" + "\n".join(
        f"S{i},{1 + i % 5},{(1 + i % 5) * 1.02 + 0.01 * (i % 3):.4f}" for i in range(30)),
        encoding="utf-8")  # fmt: skip
    parent = QWidget()
    for mode, expect in (("duplicate", "median HARD"), ("umpire", "mean difference")):
        d = QaqcPairsDialog(parent, mode)
        d.file.setText(str(f))
        d.col_a.addItem("au")
        d.col_b.addItem("au_d")
        d.hard_limit.setValue(5)
        d.th_group.setValue(5)
        d.run(None)
        assert expect in d.out.toPlainText()
