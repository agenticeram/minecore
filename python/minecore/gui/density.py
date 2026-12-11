"""Bulk density dialog (JK14): reduce measurements, domain statistics and
regression (``minecore density``), then write a density attribute to a block
model (same steps as ``minecore density-assign``)."""

from __future__ import annotations

import argparse
import csv
import io
import tempfile
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QFontDatabase, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from minecore import cli_density
from minecore import density as dn
from minecore.blockmodel.model import BlockModel
from minecore.gui.layout import fit_to_screen
from minecore.gui.resource import _spin, block_models
from minecore.project import Project

METHOD_TEXT = (
    ("archimedes", "Arşimet (suda tartım)"),
    ("wax", "Parafin kaplı (gözenekli kaya)"),
    ("caliper", "Kumpas / geometrik hacim"),
    ("direct", "Ölçülmüş yoğunluk sütunu"),
)


class DensityDialog(QDialog):
    def __init__(self, parent: QWidget, project: Project | None) -> None:  # noqa: PLR0915
        super().__init__(parent)
        self.project = project
        self.setWindowTitle("Yoğunluk: ölçüm, istatistik ve blok modele atama")
        fit_to_screen(self, 1400, 900)
        top = QHBoxLayout(self)
        left = QVBoxLayout()
        top.addLayout(left, 1)
        form = QFormLayout()
        left.addLayout(form)
        self.file = QLineEdit()
        pick = QPushButton("Ölçümler (CSV)...")
        pick.clicked.connect(self._pick)
        form.addRow(pick, self.file)
        self.method = QComboBox()
        for key, text in METHOD_TEXT:
            self.method.addItem(text, key)
        form.addRow("Yöntem (method sütunu yoksa)", self.method)
        self.water = _spin(1.0, 0.9, 1.1, 0.001, 4)
        self.wax = _spin(0.0, 0.0, 2.0, 0.01, 3)
        self.min_d = _spin(0.0, 0.0, 25.0, 0.1, 3)
        self.max_d = _spin(0.0, 0.0, 25.0, 0.1, 3)
        form.addRow("Su yoğunluğu g/cm3", self.water)
        form.addRow("Parafin yoğunluğu g/cm3 (0: yok)", self.wax)
        form.addRow("Kabul edilen en düşük yoğunluk (0: yok)", self.min_d)
        form.addRow("Kabul edilen en yüksek yoğunluk (0: yok)", self.max_d)
        self.domain = QComboBox()
        self.domain.setEditable(True)
        form.addRow("Alan sütunu (litoloji, oksidasyon)", self.domain)
        self.grades = QLineEdit()
        self.grades.setPlaceholderText("regresyon için tenör sütunları, ör. FE,S")
        form.addRow("Tenör sütunları", self.grades)
        row = QHBoxLayout()
        run = QPushButton("Hesapla")
        run.clicked.connect(lambda: self.run(None))
        save = QPushButton("İndirgenmiş ölçümleri CSV kaydet...")
        save.clicked.connect(self._save)
        row.addWidget(run)
        row.addWidget(save)
        left.addLayout(row)

        box = QGroupBox("Blok modeline ata")
        bform = QFormLayout(box)
        self.model = QComboBox()
        self.block_domain = QComboBox()
        self.domain_map = QLineEdit()
        self.domain_map.setPlaceholderText("ör. OX=1,SUL=2 (sayısal kodlarda boş)")
        self.default = _spin(0.0, 0.0, 25.0, 0.1, 3)
        self.regression = QCheckBox("Blok tenörlerinden regresyon (aynı adlı öznitelikler)")
        self.clip = QCheckBox("Regresyonu ölçülen aralıkla sınırla")
        self.clip.setChecked(True)
        self.radius = _spin(0.0, 0.0, 1e5, 10.0, 1)
        self.target = QLineEdit("YOGUNLUK")
        bform.addRow("Blok modeli", self.model)
        bform.addRow("Blok alan özniteliği", self.block_domain)
        bform.addRow("Alan adı = blok kodu", self.domain_map)
        bform.addRow("Varsayılan yoğunluk (zorunlu)", self.default)
        bform.addRow(self.regression)
        bform.addRow(self.clip)
        bform.addRow("Ters mesafe arama yarıçapı m (0: yok)", self.radius)
        bform.addRow("Yazılacak öznitelik", self.target)
        write = QPushButton("Blok modeline yaz")
        write.clicked.connect(self.assign)
        bform.addRow(write)
        left.addWidget(box)
        if project is not None:
            self.model.addItems(block_models(project))
            self.model.currentTextChanged.connect(self._fill_model)
            self._fill_model(self.model.currentText())
        box.setEnabled(project is not None and self.model.count() > 0)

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
        scroll.setMinimumWidth(650)
        top.addWidget(scroll, 1)
        self._png = Path(tempfile.gettempdir()) / "minecore_density.png"

    def _fill_model(self, name: str) -> None:
        self.block_domain.clear()
        if name and self.project is not None:
            self.block_domain.addItems(["", *BlockModel.open(self.project, name).attributes])

    def _pick(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Ölçümler", "", "CSV (*.csv *.txt)")
        if not path:
            return
        self.file.setText(path)
        with Path(path).open(newline="", encoding="utf-8-sig") as f:
            head = f.readline()
        delim = ";" if head.count(";") > head.count(",") else ","
        cols = [c.strip() for c in next(csv.reader([head], delimiter=delim), [])]
        self.domain.clear()
        self.domain.addItems(["", *cols])

    def _args(self, csv_path: str | None) -> argparse.Namespace:
        if not self.file.text():
            raise ValueError("Ölçüm dosyasını seçin.")
        return argparse.Namespace(
            measurements=self.file.text(), method=self.method.currentData(),
            water_density=self.water.value(), wax_density=self.wax.value() or None,
            min_density=self.min_d.value() or None, max_density=self.max_d.value() or None,
            domain=self.domain.currentText().strip() or None, grades=self.grades.text(),
            csv=csv_path, table=None, png=str(self._png),
        )  # fmt: skip

    def run(self, csv_path: str | None = None) -> None:
        try:
            buf = io.StringIO()
            cli_density.density_command(self._args(csv_path), buf)
            self.out.setPlainText(buf.getvalue())
            pix = QPixmap(str(self._png))
            width = max(self.image.width() - 20, 500)
            self.image.setPixmap(
                pix.scaledToWidth(width, Qt.TransformationMode.SmoothTransformation)
            )
        except Exception as exc:
            QMessageBox.critical(self, "Yoğunluk", str(exc))

    def _save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Ölçümler", "yogunluk.csv", "CSV (*.csv)")
        if path:
            self.run(path)

    def assign(self) -> None:
        try:
            self.out.appendPlainText(self._assign())
        except Exception as exc:
            QMessageBox.critical(self, "Yoğunluk", str(exc))

    def _assign(self) -> str:
        assert self.project is not None
        if not self.default.value() > 0:
            raise ValueError("Varsayılan yoğunluğu girin.")
        args = self._args(None)
        opt = cli_density._options(args)
        rows = dn.read_measurements(args.measurements, opt)
        res = dn.analyse(rows, opt)
        model = BlockModel.open(self.project, self.model.currentText())
        attr = self.block_domain.currentText().strip() or None
        if attr and not opt.domain:
            raise ValueError("Blok alan özniteliği için ölçümlerde alan sütunu seçin.")
        bgr = None
        if self.regression.isChecked():
            if not opt.grades:
                raise ValueError("Regresyon için tenör sütunlarını yazın.")
            bgr = np.column_stack([model.values(g) for g in opt.grades])
        aopt = dn.AssignOptions(self.default.value(), attr,
                                dn.parse_domain_map(self.domain_map.text()),
                                self.regression.isChecked(), self.clip.isChecked(),
                                self.radius.value() or None)  # fmt: skip
        dens, src = dn.assign(model.grid.centroids(), model.values(attr) if attr else None, bgr,
                              rows, res, aopt)  # fmt: skip
        name = self.target.text().strip() or "YOGUNLUK"
        model.set_attributes({name: dens, f"{name}_src": src}, {name: {"unit": "t/m3"}},
                             f"density from {Path(args.measurements).name}")  # fmt: skip
        counts = ", ".join(f"{k} {v}" for k, v in dn.source_counts(src).items())
        return f"\n{name}: {len(dens)} blok, ortalama {dens.mean():.3f} t/m3 ({counts})"
