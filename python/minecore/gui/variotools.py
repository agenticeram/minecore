"""Variography tools dialog (JK28): normal score transform and back-
transform, experimental variogram measures. Runs ``minecore nscore`` /
``backtr`` / ``variogram``; tail limits, lags and tolerances are user
inputs (empty = not used)."""

from __future__ import annotations

import argparse
import io
import tempfile
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QFontDatabase, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from minecore import cli_nscore, cli_variogram
from minecore import contact as ct
from minecore.estimation.vgmeasures import MEASURES
from minecore.gui.layout import fit_to_screen
from minecore.gui.resource import _spin

MODES = (
    ("nscore", "Normal skor dönüşümü"),
    ("backtr", "Normal skordan geri dönüşüm"),
    ("variogram", "Deneysel variogram (korelogram, pairwise, madogram, kuyu boyunca)"),
)
MEASURE_TEXT = {
    "semivariogram": "Yarı-variogram",
    "correlogram": "Korelogram (1 - rho)",
    "pairwise": "Pairwise relative",
    "madogram": "Madogram",
}


def _float(text: str) -> float | None:
    t = text.strip().replace(",", ".")
    return float(t) if t else None


class VarioToolsDialog(QDialog):
    def __init__(self, parent: QWidget, mode: str = "nscore") -> None:  # noqa: PLR0915
        super().__init__(parent)
        self.setWindowTitle("Variografi araçları")
        fit_to_screen(self, 900, 700)
        lay = QVBoxLayout(self)
        form = QFormLayout()
        lay.addLayout(form)
        self.mode = QComboBox()
        for key, text in MODES:
            self.mode.addItem(text, key)
        self.mode.setCurrentIndex(max(0, [k for k, _ in MODES].index(mode)))
        self.mode.currentIndexChanged.connect(self._mode_changed)
        form.addRow("İşlem", self.mode)
        self.file = QLineEdit()
        pick = QPushButton("Veri dosyası (CSV)...")
        pick.clicked.connect(self._pick)
        form.addRow(pick, self.file)
        self.columns = QLabel("")
        self.columns.setWordWrap(True)
        form.addRow("Sütunlar", self.columns)
        self.table = QLineEdit()
        self.table.setPlaceholderText("dönüşüm tablosu (değer, skor) CSV")
        pick_t = QPushButton("Dönüşüm tablosu...")
        pick_t.clicked.connect(self._pick_table)
        form.addRow(pick_t, self.table)

        self.ns_group = QGroupBox("Normal skor")
        nf = QFormLayout(self.ns_group)
        self.grade = QLineEdit()
        self.weight = QLineEdit()
        self.weight.setPlaceholderText("boş: eşit ağırlık; ör. declustering ağırlığı")
        nf.addRow("Dönüştürülecek sütun", self.grade)
        nf.addRow("Ağırlık sütunu", self.weight)
        lay.addWidget(self.ns_group)

        self.bt_group = QGroupBox("Geri dönüşüm")
        bf = QFormLayout(self.bt_group)
        self.score = QLineEdit()
        self.zmin = QLineEdit()
        self.zmax = QLineEdit()
        self.zmin.setPlaceholderText("boş: tablo dışına uzatma yok")
        self.zmax.setPlaceholderText("boş: tablo dışına uzatma yok")
        bf.addRow("Skor sütunu", self.score)
        bf.addRow("Alt kuyruk sınırı zmin", self.zmin)
        bf.addRow("Üst kuyruk sınırı zmax", self.zmax)
        lay.addWidget(self.bt_group)

        self.vg_group = QGroupBox("Deneysel variogram")
        vf = QFormLayout(self.vg_group)
        self.vg_grade = QLineEdit()
        self.xyz = QLineEdit("x y z")
        self.xyz.setToolTip("Doğu, kuzey ve kot sütunlarının adları")
        self.hole = QLineEdit()
        self.downhole = QCheckBox("Yalnız aynı kuyudaki çiftler (kuyu boyunca)")
        self.measure = QComboBox()
        for key in MEASURES:
            self.measure.addItem(MEASURE_TEXT[key], key)
        self.lag = _spin(10.0, 0.001, 1e5, 1.0, 3)
        self.nlags = _spin(10, 1, 200, 1, 0)
        self.azimuth = QLineEdit()
        self.azimuth.setPlaceholderText("boş: her yön")
        self.dip = _spin(0.0, -90.0, 90.0, 5.0, 1)
        self.tol = _spin(22.5, 0.1, 90.0, 2.5, 1)
        self.band = QLineEdit()
        self.band.setPlaceholderText("boş: bant sınırı yok")
        vf.addRow("Tenör / skor sütunu", self.vg_grade)
        vf.addRow("X Y Z sütunları", self.xyz)
        vf.addRow("Kuyu sütunu", self.hole)
        vf.addRow(self.downhole)
        vf.addRow("Ölçü", self.measure)
        vf.addRow("Adım (lag)", self.lag)
        vf.addRow("Adım sayısı", self.nlags)
        vf.addRow("Azimut", self.azimuth)
        vf.addRow("Dalım", self.dip)
        vf.addRow("Açı toleransı", self.tol)
        vf.addRow("Bant genişliği", self.band)
        lay.addWidget(self.vg_group)
        self.image = QLabel()
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._png = Path(tempfile.gettempdir()) / "minecore_variogram.png"

        run = QPushButton("Hesapla ve kaydet...")
        run.clicked.connect(self.run)
        lay.addWidget(run)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.out.setFont(font)
        lay.addWidget(self.out, 1)
        lay.addWidget(self.image, 1)
        self._mode_changed()

    def _mode_changed(self) -> None:
        key = self.mode.currentData()
        self.ns_group.setVisible(key == "nscore")
        self.bt_group.setVisible(key == "backtr")
        self.vg_group.setVisible(key == "variogram")
        self.table.setEnabled(key != "variogram")

    def _pick(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Veri", "", "CSV (*.csv *.txt)")
        if path:
            self.file.setText(path)
            self.columns.setText(" ".join(ct.headers(path)))

    def _pick_table(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Dönüşüm tablosu", "", "CSV (*.csv)")
        if path:
            self.table.setText(path)

    def args(self, out_path: str, table_path: str | None = None) -> tuple[str, argparse.Namespace]:
        if not self.file.text():
            raise ValueError("Veri dosyasını seçin.")
        if self.mode.currentData() == "variogram":
            names = self.xyz.text().split()
            if len(names) != 3 or not self.vg_grade.text().strip():
                raise ValueError("Tenör sütununu ve üç koordinat sütununu yazın.")
            return "variogram", argparse.Namespace(
                samples=self.file.text(), grade=self.vg_grade.text().strip(), x=names[0],
                y=names[1], z=names[2], hole=self.hole.text().strip() or None,
                downhole=self.downhole.isChecked(), measure=self.measure.currentData(),
                lag=self.lag.value(), nlags=int(self.nlags.value()),
                azimuth=_float(self.azimuth.text()), dip=self.dip.value(),
                tolerance=self.tol.value(), bandwidth=_float(self.band.text()),
                table=out_path or None, png=str(self._png),
            )  # fmt: skip
        if self.mode.currentData() == "nscore":
            if not self.grade.text().strip():
                raise ValueError("Dönüştürülecek sütunu yazın.")
            return "nscore", argparse.Namespace(
                samples=self.file.text(), grade=self.grade.text().strip(),
                weight=self.weight.text().strip() or None, out=out_path,
                table=table_path or self.table.text().strip(),
            )  # fmt: skip
        if not (self.score.text().strip() and self.table.text().strip()):
            raise ValueError("Skor sütununu ve dönüşüm tablosunu seçin.")
        return "backtr", argparse.Namespace(
            samples=self.file.text(), score=self.score.text().strip(),
            table=self.table.text().strip(), zmin=_float(self.zmin.text()),
            zmax=_float(self.zmax.text()), out=out_path,
        )  # fmt: skip

    def run(self) -> None:
        if self.mode.currentData() == "variogram":
            try:
                command, args = self.args("")
                buf = io.StringIO()
                cli_variogram.HANDLERS[command](args, buf)
                self.out.setPlainText(buf.getvalue())
                self.image.setPixmap(QPixmap(str(self._png)).scaledToWidth(
                    700, Qt.TransformationMode.SmoothTransformation))  # fmt: skip
            except Exception as exc:
                QMessageBox.critical(self, "Variografi araçları", str(exc))
            return
        try:
            path, _ = QFileDialog.getSaveFileName(self, "Sonuç", "sonuc.csv", "CSV (*.csv)")
            if not path:
                return
            table = None
            if self.mode.currentData() == "nscore" and not self.table.text().strip():
                table = str(Path(path).with_name(Path(path).stem + "_donusum.csv"))
            command, args = self.args(path, table)
            buf = io.StringIO()
            cli_nscore.HANDLERS[command](args, buf)
            self.out.setPlainText(buf.getvalue())
        except Exception as exc:
            QMessageBox.critical(self, "Variografi araçları", str(exc))
