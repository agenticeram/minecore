"""Duplicate precision and umpire laboratory dialog (JK12, JK13). Runs
``minecore qaqc-dup`` / ``qaqc-umpire``; limits and the pass share are user
inputs."""

from __future__ import annotations

import argparse
import csv
import io
import tempfile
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
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from minecore import cli_qaqc
from minecore.gui.layout import fit_to_screen
from minecore.gui.resource import _spin

MODES = (("duplicate", "Duplikat kesinliği (HARD, CV, Thompson-Howarth)"),
         ("umpire", "Hakem laboratuvar yanlılığı (t testi, RMA, QQ)"))  # fmt: skip


class QaqcPairsDialog(QDialog):
    def __init__(self, parent: QWidget, mode: str = "duplicate") -> None:  # noqa: PLR0915
        super().__init__(parent)
        self.setWindowTitle("QA/QC: duplikat ve hakem laboratuvar")
        fit_to_screen(self, 1400, 850)
        top = QHBoxLayout(self)
        left = QVBoxLayout()
        top.addLayout(left, 1)
        form = QFormLayout()
        left.addLayout(form)
        self.mode = QComboBox()
        for key, text in MODES:
            self.mode.addItem(text, key)
        self.mode.setCurrentIndex(0 if mode == "duplicate" else 1)
        form.addRow("Analiz", self.mode)
        self.file = QLineEdit()
        pick = QPushButton("Çiftler (sample, tenör A, tenör B, grup)...")
        pick.clicked.connect(self._pick)
        form.addRow(pick, self.file)
        self.col_a = QComboBox()
        self.col_b = QComboBox()
        self.group = QComboBox()
        for box in (self.col_a, self.col_b, self.group):
            box.setEditable(True)
        form.addRow("A: orijinal / birincil lab", self.col_a)
        form.addRow("B: duplikat / hakem lab", self.col_b)
        form.addRow("Grup sütunu (isteğe bağlı)", self.group)
        self.hard_limit = _spin(0.0, 0.0, 200.0, 1.0, 2)
        self.pass_pct = _spin(0.0, 0.0, 100.0, 1.0, 1)
        self.min_mean = _spin(0.0, 0.0, 1e6, 0.01, 4)
        self.th_group = QSpinBox()
        self.th_group.setRange(3, 1000)
        self.th_group.setValue(11)
        self.precision_at = QLineEdit()
        self.precision_at.setPlaceholderText("ör. 0.5,1,5")
        self.confidence = _spin(95.0, 50.0, 99.99, 1.0, 2)
        form.addRow("HARD sınırı % (0: yok)", self.hard_limit)
        form.addRow("Sınır içinde olması gereken çift %", self.pass_pct)
        form.addRow("En küçük çift ortalaması", self.min_mean)
        form.addRow("Thompson-Howarth grup boyu", self.th_group)
        form.addRow("Kesinlik hesaplanacak tenörler", self.precision_at)
        form.addRow("Güven düzeyi %", self.confidence)
        row = QHBoxLayout()
        run = QPushButton("Hesapla")
        run.clicked.connect(lambda: self.run(None))
        save = QPushButton("Çift tablosunu CSV kaydet...")
        save.clicked.connect(self._save)
        row.addWidget(run)
        row.addWidget(save)
        left.addLayout(row)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.out.setFont(font)
        left.addWidget(self.out)
        self.image = QLabel("Grafikler burada görünür")
        self.image.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        scroll = QScrollArea()
        scroll.setWidget(self.image)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(700)
        top.addWidget(scroll, 1)
        self._png = Path(tempfile.gettempdir()) / "minecore_qaqc_pairs.png"

    def _pick(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Çiftler", "", "CSV (*.csv *.txt)")
        if not path:
            return
        self.file.setText(path)
        with Path(path).open(newline="", encoding="utf-8-sig") as f:
            head = f.readline()
        delim = ";" if head.count(";") > head.count(",") else ","
        cols = [c.strip() for c in next(csv.reader([head], delimiter=delim), [])]
        values = [c for c in cols if c.lower() != "sample"]
        for box in (self.col_a, self.col_b):
            box.clear()
            box.addItems(values)
        if len(values) > 1:
            self.col_b.setCurrentIndex(1)
        self.group.clear()
        self.group.addItems(["", *values])

    def _args(self, csv_path: str | None) -> argparse.Namespace:
        if not self.file.text():
            raise ValueError("Çift dosyasını seçin.")
        a, b = self.col_a.currentText().strip(), self.col_b.currentText().strip()
        if not a or not b or a == b:
            raise ValueError("A ve B için iki farklı tenör sütunu seçin.")
        return argparse.Namespace(
            pairs=self.file.text(), a=a, b=b, group=self.group.currentText().strip() or None,
            hard_limit=self.hard_limit.value() or None, pass_pct=self.pass_pct.value() or None,
            min_mean=self.min_mean.value(), th_group=self.th_group.value(),
            precision_at=self.precision_at.text(), confidence=self.confidence.value() / 100,
            csv=csv_path, png=str(self._png),
        )  # fmt: skip

    def run(self, csv_path: str | None = None) -> None:
        try:
            buf = io.StringIO()
            if self.mode.currentData() == "duplicate":
                cli_qaqc.dup_command(self._args(csv_path), buf)
            else:
                cli_qaqc.umpire_command(self._args(csv_path), buf)
            self.out.setPlainText(buf.getvalue())
            pix = QPixmap(str(self._png))
            width = max(self.image.width() - 20, 500)
            smooth = Qt.TransformationMode.SmoothTransformation
            self.image.setPixmap(pix.scaledToWidth(width, smooth))
        except Exception as exc:
            QMessageBox.critical(self, "QA/QC", str(exc))

    def _save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Çift tablosu", "ciftler.csv", "CSV (*.csv)")
        if path:
            self.run(path)
