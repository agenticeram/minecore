"""Discontinuities dialog (JT01-JT05): stereonet, joint sets, kinematics.

Runs ``minecore geotech stereonet|kinematic``; the stereonet image is shown
in the dialog. Friction angle, lateral limit and slope are user inputs.
"""

from __future__ import annotations

import argparse
import io
import tempfile
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QFontDatabase, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from minecore import cli_geotech
from minecore.gui.layout import fit_to_screen
from minecore.gui.resource import _spin

FORMATS = {
    "Eğim / eğim yönü": "dip-dipdir",
    "Doğrultu / eğim (sağ el kuralı)": "strike-dip",
    "Yönlü karot alfa / beta": "alpha-beta",
}


class GeotechDialog(QDialog):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Süreksizlikler: stereonet, eklem takımları, kinematik analiz")
        fit_to_screen(self, 1150, 760)
        top = QHBoxLayout(self)
        left = QVBoxLayout()
        top.addLayout(left, 1)
        form = QFormLayout()
        left.addLayout(form)
        self.file = QLineEdit()
        pick = QPushButton("Süreksizlik dosyası (CSV)...")
        pick.clicked.connect(self._pick)
        self.fmt = QComboBox()
        self.fmt.addItems(list(FORMATS))
        self.method = QComboBox()
        self.method.addItems(["Eş alan (Schmidt)", "Eş açı (Wulff)"])
        self.count = QSpinBox(minimum=0, maximum=10, value=0)
        self.terzaghi = QLineEdit()
        self.terzaghi.setPlaceholderText("örn. 90/0 (boş: düzeltme yok)")
        self.slope_dip = _spin(0.0, 0.0, 90.0, 1.0, 1)
        self.slope_dd = _spin(0.0, 0.0, 360.0, 5.0, 1)
        self.friction = _spin(0.0, 0.0, 89.0, 1.0, 1)
        self.lateral = _spin(20.0, 1.0, 90.0, 1.0, 1)
        form.addRow(pick, self.file)
        form.addRow("Veri biçimi", self.fmt)
        form.addRow("İzdüşüm", self.method)
        form.addRow("Eklem takımı sayısı (0: yok)", self.count)
        form.addRow("Terzaghi hattı yön/dalım", self.terzaghi)
        form.addRow("Şev eğimi, derece", self.slope_dip)
        form.addRow("Şev eğim yönü, derece", self.slope_dd)
        form.addRow("İçsel sürtünme açısı, derece", self.friction)
        form.addRow("Yanal sınır, ±derece", self.lateral)
        b1 = QPushButton("Stereonet çiz")
        b1.clicked.connect(self._safe(self.stereonet))
        b2 = QPushButton("Kinematik analiz")
        b2.clicked.connect(self._safe(self.kinematic))
        form.addRow(b1)
        form.addRow(b2)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.out.setFont(font)
        left.addWidget(self.out)
        self.image = QLabel("Stereonet burada görünür")
        self.image.setMinimumSize(560, 560)
        top.addWidget(self.image, 1)
        self._png = Path(tempfile.gettempdir()) / "minecore_stereonet.png"

    def _safe(self, fn: Callable[[], None]) -> Callable[[], None]:
        def run() -> None:
            try:
                fn()
            except Exception as exc:
                QMessageBox.critical(self, "Süreksizlikler", str(exc))

        return run

    def _pick(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Süreksizlikler", "", "CSV (*.csv *.txt)")
        if path:
            self.file.setText(path)

    def _base(self, action: str) -> dict[str, object]:
        if not self.file.text():
            raise ValueError("Süreksizlik dosyasını seçin.")
        return {
            "gt_command": action, "file": self.file.text(),
            "format": FORMATS[self.fmt.currentText()],
            "terzaghi": self.terzaghi.text().strip() or None, "max_weight": 10.0,
        }  # fmt: skip

    def stereonet(self) -> None:
        kw = self._base("stereonet")
        slope = None
        if self.slope_dip.value() > 0:
            slope = f"{self.slope_dip.value()}/{self.slope_dd.value()}"
        kw.update(
            count=self.count.value(), seed=[], max_angle=90.0, csv=None, png=str(self._png),
            method="equal-area" if self.method.currentIndex() == 0 else "equal-angle",
            no_contours=False, slope=slope, friction=self.friction.value() or None, title="",
        )  # fmt: skip
        buf = io.StringIO()
        cli_geotech.geotech_command(argparse.Namespace(**kw), buf)
        self.out.setPlainText(buf.getvalue())
        pix = QPixmap(str(self._png))
        self.image.setPixmap(pix.scaled(self.image.size(), Qt.AspectRatioMode.KeepAspectRatio))

    def kinematic(self) -> None:
        if self.slope_dip.value() <= 0 or self.friction.value() <= 0:
            raise ValueError("Şev eğimini ve sürtünme açısını girin.")
        kw = self._base("kinematic")
        kw.update(
            slope_dip=self.slope_dip.value(), slope_dipdir=self.slope_dd.value(),
            friction=self.friction.value(), lateral=self.lateral.value(),
        )  # fmt: skip
        buf = io.StringIO()
        cli_geotech.geotech_command(argparse.Namespace(**kw), buf)
        self.out.setPlainText(buf.getvalue())
