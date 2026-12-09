"""Assay QA/QC dialog (JK10, JK11). Runs ``minecore qaqc``; certified values,
Westgard rules and the blank threshold are chosen by the user."""

from __future__ import annotations

import argparse
import csv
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


class QaqcDialog(QDialog):
    def __init__(self, parent: QWidget) -> None:  # noqa: PLR0915 - one widget per line
        super().__init__(parent)
        self.setWindowTitle("QA/QC: standart (CRM) kontrol grafikleri ve kör numune")
        fit_to_screen(self, 1300, 850)
        top = QHBoxLayout(self)
        left = QVBoxLayout()
        top.addLayout(left, 1)
        form = QFormLayout()
        left.addLayout(form)
        self.file = QLineEdit()
        pick = QPushButton("Analizler (sample,type,batch,standard,tenör)...")
        pick.clicked.connect(self._pick)
        form.addRow(pick, self.file)
        self.grade = QComboBox()
        self.grade.setEditable(True)
        form.addRow("Tenör sütunu", self.grade)
        self.library = QLineEdit()
        lib = QPushButton("CRM sertifikaları (standard,expected,sd)...")
        lib.clicked.connect(self._pick_library)
        form.addRow(lib, self.library)
        rules = QHBoxLayout()
        self.rules: dict[str, QCheckBox] = {}
        for name in ("1-2s", "1-3s", "2-2s", "R-4s", "4-1s"):
            box = QCheckBox(name)
            rules.addWidget(box)
            self.rules[name] = box
        self.nx = QSpinBox()
        self.nx.setRange(0, 50)
        self.nx.setSpecialValueText("Nx yok")
        self.nx.setSuffix("x")
        rules.addWidget(self.nx)
        form.addRow("Westgard kuralları", rules)
        self.blank_limit = _spin(0.0, 0.0, 1e6, 0.001, 4)
        self.dl = _spin(0.0, 0.0, 1e6, 0.001, 4)
        self.dl_factor = _spin(0.0, 0.0, 1000.0, 1.0, 2)
        form.addRow("Kör eşiği, tenör (0: DL x katsayı)", self.blank_limit)
        form.addRow("Algılama sınırı (DL)", self.dl)
        form.addRow("DL katsayısı", self.dl_factor)
        row = QHBoxLayout()
        run = QPushButton("Hesapla")
        run.clicked.connect(lambda: self.run(None))
        save = QPushButton("Sonuçları CSV kaydet...")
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
        self.image = QLabel("Kontrol grafikleri burada görünür")
        self.image.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        scroll = QScrollArea()
        scroll.setWidget(self.image)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(620)
        top.addWidget(scroll, 1)
        self._png = Path(tempfile.gettempdir()) / "minecore_qaqc.png"

    def _pick(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Analizler", "", "CSV (*.csv *.txt)")
        if not path:
            return
        self.file.setText(path)
        with Path(path).open(newline="", encoding="utf-8-sig") as f:
            head = f.readline()
        delim = ";" if head.count(";") > head.count(",") else ","
        cols = next(csv.reader([head], delimiter=delim), [])
        skip = {"sample", "type", "batch", "standard"}
        self.grade.clear()
        self.grade.addItems([c.strip() for c in cols if c.strip().lower() not in skip])

    def _pick_library(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "CRM sertifikaları", "", "CSV (*.csv *.txt)")
        if path:
            self.library.setText(path)

    def _args(self, csv_path: str | None) -> argparse.Namespace:
        if not self.file.text():
            raise ValueError("Analiz dosyasını seçin.")
        rules = [n for n, b in self.rules.items() if b.isChecked()]
        if self.nx.value():
            rules.append(f"{self.nx.value()}x")
        if self.library.text() and not rules:
            raise ValueError("En az bir Westgard kuralı seçin.")
        return argparse.Namespace(
            samples=self.file.text(), grade=self.grade.currentText().strip(),
            crm_library=self.library.text() or None, rules=",".join(rules) or "1-3s",
            blank_limit=self.blank_limit.value() or None,
            detection_limit=self.dl.value() or None, dl_factor=self.dl_factor.value() or None,
            csv=csv_path, png=str(self._png),
        )  # fmt: skip

    def run(self, csv_path: str | None = None) -> None:
        try:
            buf = io.StringIO()
            cli_qaqc.qaqc_command(self._args(csv_path), buf)
            self.out.setPlainText(buf.getvalue())
            pix = QPixmap(str(self._png))
            width = max(self.image.width() - 20, 400)
            smooth = Qt.TransformationMode.SmoothTransformation
            self.image.setPixmap(pix.scaledToWidth(width, smooth))
        except Exception as exc:
            QMessageBox.critical(self, "QA/QC", str(exc))

    def _save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "QC sonuçları", "qaqc.csv", "CSV (*.csv)")
        if path:
            self.run(path)
