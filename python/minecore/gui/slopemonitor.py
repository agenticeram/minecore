"""Slope monitoring dialog (JT42-JT44): prism/GNSS displacements, velocity,
inverse velocity failure time and TARP levels. Runs ``minecore slope-monitor``;
the velocity window and every alarm threshold are typed by the user."""

from __future__ import annotations

import argparse
import io
import tempfile
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QFontDatabase, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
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

from minecore import cli_monitor
from minecore.gui.layout import fit_to_screen
from minecore.gui.resource import _spin


class SlopeMonitorDialog(QDialog):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Şev izleme: prizma/GNSS yer değiştirme, hız, ters hız, TARP")
        fit_to_screen(self, 1250, 820)
        top = QHBoxLayout(self)
        left = QVBoxLayout()
        top.addLayout(left, 1)
        form = QFormLayout()
        left.addLayout(form)
        self.file = QLineEdit()
        pick = QPushButton("Okumalar (nokta,zaman,doğu,kuzey,kot)...")
        pick.clicked.connect(self._pick)
        form.addRow(pick, self.file)
        self.hours = _spin(0.0, 0.0, 24.0 * 60, 1.0, 1)
        self.baseline = QLineEdit()
        self.baseline.setPlaceholderText("boş: ilk okuma; ör. 2026-11-01T00:00")
        self.points = QLineEdit()
        self.points.setPlaceholderText("boş: tüm noktalar")
        self.levels = QLineEdit()
        self.levels.setPlaceholderText("ör. Yeşil:0,Sarı:5,Turuncu:10,Kırmızı:20 (mm/gün)")
        self.iv = QCheckBox("Ters hız ile göçme zamanı tahmini")
        self.onset = QLineEdit()
        self.onset.setPlaceholderText("ivmelenme başlangıcı, ör. 2026-11-20 (boş: tümü)")
        for label, w in (
            ("Hız penceresi, saat", self.hours), ("Referans zamanı", self.baseline),
            ("Noktalar", self.points), ("TARP seviyeleri", self.levels), ("", self.iv),
            ("Ters hız başlangıcı", self.onset),
        ):  # fmt: skip
            form.addRow(label, w)
        run = QPushButton("Hesapla")
        run.clicked.connect(self.run)
        left.addWidget(run)
        save = QPushButton("Tabloyu CSV kaydet...")
        save.clicked.connect(self.save_csv)
        left.addWidget(save)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.out.setFont(font)
        left.addWidget(self.out)
        self.image = QLabel("Grafikler burada görünür")
        self.image.setMinimumSize(520, 600)
        top.addWidget(self.image, 1)
        self._png = Path(tempfile.gettempdir()) / "minecore_slope_monitor.png"

    def _pick(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Okumalar", "", "CSV (*.csv *.txt)")
        if path:
            self.file.setText(path)

    def _args(self, csv: str | None, png: str | None) -> argparse.Namespace:
        if not self.file.text():
            raise ValueError("Okuma dosyasını seçin.")
        if self.hours.value() <= 0:
            raise ValueError("Hız penceresini girin.")
        return argparse.Namespace(
            readings=self.file.text(), window=self.hours.value(),
            baseline=self.baseline.text().strip() or None,
            points=self.points.text().strip() or None,
            levels=self.levels.text().strip() or None, inverse_velocity=self.iv.isChecked(),
            onset=self.onset.text().strip() or None, csv=csv, png=png,
        )  # fmt: skip

    def _go(self, csv: str | None) -> None:
        try:
            buf = io.StringIO()
            cli_monitor.monitor_command(self._args(csv, str(self._png)), buf)
            self.out.setPlainText(buf.getvalue())
            pix = QPixmap(str(self._png))
            self.image.setPixmap(pix.scaled(self.image.size(), Qt.AspectRatioMode.KeepAspectRatio))
        except Exception as exc:
            QMessageBox.critical(self, "Şev izleme", str(exc))

    def run(self) -> None:
        self._go(None)

    def save_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Tablo", "", "CSV (*.csv)")
        if path:
            self._go(path)
