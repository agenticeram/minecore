"""Variography tools dialog (JK28): normal score transform and back-
transform. Runs ``minecore nscore`` / ``minecore backtr``; tail limits
are user inputs (empty = no extrapolation)."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import (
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

from minecore import cli_nscore
from minecore import contact as ct
from minecore.gui.layout import fit_to_screen

MODES = (
    ("nscore", "Normal skor dönüşümü"),
    ("backtr", "Normal skordan geri dönüşüm"),
)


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

        run = QPushButton("Hesapla ve kaydet...")
        run.clicked.connect(self.run)
        lay.addWidget(run)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.out.setFont(font)
        lay.addWidget(self.out, 1)
        self._mode_changed()

    def _mode_changed(self) -> None:
        key = self.mode.currentData()
        self.ns_group.setVisible(key == "nscore")
        self.bt_group.setVisible(key == "backtr")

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
