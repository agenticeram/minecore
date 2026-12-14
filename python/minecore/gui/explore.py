"""Exploratory statistics dialog (JK15). Runs the ``minecore stats-*``
commands; whisker factor and CV limit are user inputs (0 = not used)."""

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

from minecore import cli_explore
from minecore import contact as ct
from minecore.gui.layout import fit_to_screen
from minecore.gui.resource import _spin

MODES = (
    ("box", "Alanlara göre kutu grafiği ve istatistik"),
    ("correl", "Korelasyon matrisi, dağılım grafiği, regresyon"),
    ("qq", "QQ ve PP grafiği: iki alan veya iki dosya"),
)


def _combo() -> QComboBox:
    box = QComboBox()
    box.setEditable(True)
    return box


class ExploreDialog(QDialog):
    def __init__(self, parent: QWidget, mode: str = "box") -> None:  # noqa: PLR0915
        super().__init__(parent)
        self.setWindowTitle("Keşifsel istatistik")
        fit_to_screen(self, 1400, 900)
        top = QHBoxLayout(self)
        left = QVBoxLayout()
        top.addLayout(left, 1)
        form = QFormLayout()
        left.addLayout(form)
        self.mode = QComboBox()
        for key, text in MODES:
            self.mode.addItem(text, key)
        self.mode.setCurrentIndex(max(0, [k for k, _ in MODES].index(mode)))
        self.mode.currentIndexChanged.connect(self._mode_changed)
        form.addRow("Analiz", self.mode)
        self.file = QLineEdit()
        pick = QPushButton("Numuneler / kompozitler (CSV)...")
        pick.clicked.connect(self._pick)
        form.addRow(pick, self.file)
        self.weighted = QCheckBox("Başlangıç / bitiş varsa uzunlukla ağırlıklandır")
        self.weighted.setChecked(True)
        form.addRow(self.weighted)

        self.box_group = QGroupBox("Kutu grafiği")
        bf = QFormLayout(self.box_group)
        self.grade = _combo()
        self.domain_col = _combo()
        self.domain_col.setPlaceholderText("boş: tüm numuneler tek kutu")
        self.domains = QLineEdit()
        self.domains.setPlaceholderText("boş: tüm alanlar; ör. OKS GEC TAZE")
        self.whisker = _spin(1.5, 0.0, 10.0, 0.5, 2)
        self.whisker.setToolTip("Bıyık uzunluğu, çeyrekler arası aralık katı (Tukey: 1,5)")
        self.log = QCheckBox("Logaritmik tenör")
        self.cv_limit = _spin(0.0, 0.0, 100.0, 0.1, 2)
        self.cv_limit.setToolTip("Bu değerin üzerinde KV olan alanlar işaretlenir. 0: yok")
        bf.addRow("Tenör sütunu", self.grade)
        bf.addRow("Alan sütunu", self.domain_col)
        bf.addRow("Karşılaştırılacak alanlar", self.domains)
        bf.addRow("Bıyık (IQR katı)", self.whisker)
        bf.addRow(self.log)
        bf.addRow("KV uyarı sınırı (0: yok)", self.cv_limit)
        left.addWidget(self.box_group)

        self.corr_group = QGroupBox("Korelasyon ve regresyon")
        cf = QFormLayout(self.corr_group)
        self.columns = QLineEdit()
        self.columns.setPlaceholderText(
            "ör. AU_PPM CU_YÜZDE AG; regresyon: 2. sütun 1. sütuna göre"
        )
        self.corr_domain_col = _combo()
        self.corr_only = _combo()
        self.corr_only.setPlaceholderText("boş: tüm numuneler")
        self.corr_log = QCheckBox("Logaritmik değerler")
        cf.addRow("Sütunlar", self.columns)
        cf.addRow("Alan sütunu", self.corr_domain_col)
        cf.addRow("Yalnız bu alan", self.corr_only)
        cf.addRow(self.corr_log)
        left.addWidget(self.corr_group)

        self.qq_group = QGroupBox("QQ / PP karşılaştırması")
        qf = QFormLayout(self.qq_group)
        self.qq_grade = _combo()
        self.qq_domain_col = _combo()
        self.qq_a = _combo()
        self.qq_b = _combo()
        self.qq_a.setPlaceholderText("ör. OKS")
        self.qq_b.setPlaceholderText("ikinci dosya seçiliyse boş bırakılabilir")
        self.file_b = QLineEdit()
        self.file_b.setPlaceholderText("boş: iki alan aynı dosyadan")
        pick_b = QPushButton("İkinci dosya (isteğe bağlı)...")
        pick_b.clicked.connect(self._pick_b)
        self.grade_b = _combo()
        self.grade_b.setPlaceholderText("boş: aynı tenör sütunu")
        self.qq_log = QCheckBox("Logaritmik eksenler")
        qf.addRow("Tenör sütunu", self.qq_grade)
        qf.addRow("Alan sütunu", self.qq_domain_col)
        qf.addRow("Alan A (yatay eksen)", self.qq_a)
        qf.addRow("Alan B (düşey eksen)", self.qq_b)
        qf.addRow(pick_b, self.file_b)
        qf.addRow("İkinci dosyada tenör sütunu", self.grade_b)
        qf.addRow(self.qq_log)
        left.addWidget(self.qq_group)

        run = QPushButton("Hesapla")
        run.clicked.connect(self.run)
        left.addWidget(run)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.out.setFont(font)
        left.addWidget(self.out, 1)
        save = QPushButton("Sonuç tablosunu CSV kaydet...")
        save.clicked.connect(self._save)
        left.addWidget(save)
        self.image = QLabel("Grafik burada görünür")
        self.image.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        scroll = QScrollArea()
        scroll.setWidget(self.image)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(650)
        top.addWidget(scroll, 1)
        self._png = Path(tempfile.gettempdir()) / "minecore_explore.png"
        self._mode_changed()

    def _groups(self) -> dict[str, QGroupBox]:
        return {"box": self.box_group, "correl": self.corr_group, "qq": self.qq_group}

    def _combos(self) -> list[QComboBox]:
        return [
            self.grade,
            self.domain_col,
            self.corr_domain_col,
            self.qq_grade,
            self.qq_domain_col,
        ]

    def _pick_b(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "İkinci dosya", "", "CSV (*.csv *.txt)")
        if path:
            self.file_b.setText(path)
            self.grade_b.clear()
            self.grade_b.addItems(["", *ct.headers(path)])

    def _mode_changed(self) -> None:
        for key, group in self._groups().items():
            group.setVisible(key == self.mode.currentData())

    def _pick(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Numuneler", "", "CSV (*.csv *.txt)")
        if path:
            self.file.setText(path)
            cols = ct.headers(path)
            for box in self._combos():
                box.clear()
                box.addItems(["", *cols])

    def _args(self, table: str | None = None) -> tuple[str, argparse.Namespace]:
        if not self.file.text():
            raise ValueError("Numune dosyasını seçin.")
        common: dict[str, object] = {
            "samples": self.file.text(), "frm": None, "to": None,
            "unweighted": not self.weighted.isChecked(), "table": table,
            "png": str(self._png),
        }  # fmt: skip
        if self.mode.currentData() == "qq":
            if not self.qq_grade.currentText().strip():
                raise ValueError("Tenör sütununu seçin.")
            return "stats-qq", argparse.Namespace(
                **common, grade=self.qq_grade.currentText().strip(),
                domain_col=self.qq_domain_col.currentText().strip() or None,
                a=self.qq_a.currentText().strip() or None,
                b=self.qq_b.currentText().strip() or None,
                file_b=self.file_b.text().strip() or None,
                grade_b=self.grade_b.currentText().strip() or None, probs=None,
                log=self.qq_log.isChecked(),
            )  # fmt: skip
        if self.mode.currentData() == "correl":
            if len(self.columns.text().split()) < 2:
                raise ValueError("En az iki sütun yazın.")
            only = self.corr_only.currentText().strip() or None
            dcol = self.corr_domain_col.currentText().strip() or None
            if only and not dcol:
                raise ValueError("Alan seçmek için alan sütununu seçin.")
            return "stats-correl", argparse.Namespace(
                **common, columns=self.columns.text(), domain_col=dcol, domain=only,
                log=self.corr_log.isChecked(),
            )  # fmt: skip
        if not self.grade.currentText().strip():
            raise ValueError("Tenör sütununu seçin.")
        return "stats-domain", argparse.Namespace(
            **common, grade=self.grade.currentText().strip(),
            domain_col=self.domain_col.currentText().strip() or None,
            domains=self.domains.text(), whisker=self.whisker.value(), log=self.log.isChecked(),
            cv_limit=self.cv_limit.value() or None,
        )  # fmt: skip

    def run(self, table: str | None = None) -> None:
        try:
            command, args = self._args(table if isinstance(table, str) else None)
            buf = io.StringIO()
            cli_explore.HANDLERS[command](args, buf)
            self.out.setPlainText(buf.getvalue())
            pix = QPixmap(str(self._png))
            width = max(self.image.width() - 20, 500)
            self.image.setPixmap(
                pix.scaledToWidth(width, Qt.TransformationMode.SmoothTransformation)
            )
        except Exception as exc:
            QMessageBox.critical(self, "Keşifsel istatistik", str(exc))

    def _save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Sonuç", "istatistik.csv", "CSV (*.csv)")
        if path:
            self.run(path)
