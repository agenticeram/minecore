"""Inclinometer dialog (JT46). Runs ``minecore inclinometer``; interval,
instrument constant, groove azimuth and the shear flag are typed by the user."""

from __future__ import annotations

import argparse
import io
import tempfile
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QFontDatabase, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from minecore import cli_inclinometer
from minecore.gui.layout import fit_to_screen
from minecore.gui.resource import _spin


class InclinometerDialog(QDialog):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("İnklinometre: yer değiştirme profilleri, kayma zonları")
        fit_to_screen(self, 1200, 800)
        top = QHBoxLayout(self)
        left = QVBoxLayout()
        top.addLayout(left, 1)
        form = QFormLayout()
        left.addLayout(form)
        self.file = QLineEdit()
        pick = QPushButton("Okumalar (tarih,derinlik,a0,a180,b0,b180)...")
        pick.clicked.connect(self._pick)
        form.addRow(pick, self.file)
        self.interval = _spin(0.0, 0.0, 5.0, 0.1, 2)
        self.constant = _spin(0.0, 0.0, 1e6, 100.0, 1)
        self.azimuth = _spin(0.0, 0.0, 360.0, 1.0, 1)
        self.baseline = QLineEdit()
        self.baseline.setPlaceholderText("boş: en eski ölçüm")
        self.shear = _spin(0.0, 0.0, 1000.0, 0.5, 2)
        for label, w in (
            ("Okuma aralığı, m", self.interval), ("Alet sabiti K", self.constant),
            ("A0 oluk azimutu, derece", self.azimuth), ("Referans ölçüm tarihi", self.baseline),
            ("Kayma zonu eşiği, mm (0: yok)", self.shear),
        ):  # fmt: skip
            form.addRow(label, w)
        run = QPushButton("Hesapla")
        run.clicked.connect(self.run)
        left.addWidget(run)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.out.setFont(font)
        left.addWidget(self.out)
        self.image = QLabel("Profiller burada görünür")
        self.image.setMinimumSize(560, 600)
        top.addWidget(self.image, 1)
        self._png = Path(tempfile.gettempdir()) / "minecore_inclinometer.png"

    def _pick(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Okumalar", "", "CSV (*.csv *.txt)")
        if path:
            self.file.setText(path)

    def run(self) -> None:
        try:
            if not self.file.text():
                raise ValueError("Okuma dosyasını seçin.")
            args = argparse.Namespace(
                readings=self.file.text(), interval=self.interval.value(),
                constant=self.constant.value(), a0_azimuth=self.azimuth.value(),
                baseline=self.baseline.text().strip() or None,
                shear=self.shear.value() or None, csv=None, png=str(self._png),
            )  # fmt: skip
            buf = io.StringIO()
            cli_inclinometer.inclinometer_command(args, buf)
            self.out.setPlainText(buf.getvalue())
            pix = QPixmap(str(self._png))
            self.image.setPixmap(pix.scaled(self.image.size(), Qt.AspectRatioMode.KeepAspectRatio))
        except Exception as exc:
            QMessageBox.critical(self, "İnklinometre", str(exc))
