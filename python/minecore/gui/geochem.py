"""Exploration geochemistry dialog (JK16). Runs the ``minecore geochem-*``
commands; every k, percentile and the detection-limit fraction are user
inputs (0 = method not used)."""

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

from minecore import cli_geochem
from minecore import contact as ct
from minecore.gui.layout import fit_to_screen
from minecore.gui.resource import _spin

MODES = (
    ("threshold", "Anomali eşikleri (element başına)"),
    ("logratio", "Log-oran dönüşümü (clr, alr) ve varyasyon matrisi"),
    ("pca", "Temel bileşen analizi (PCA), biplot"),
)


class GeochemDialog(QDialog):
    def __init__(self, parent: QWidget, mode: str = "threshold") -> None:  # noqa: PLR0915
        super().__init__(parent)
        self.setWindowTitle("Jeokimya: keşifsel analiz")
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
        pick = QPushButton("Numuneler (CSV, element başına sütun)...")
        pick.clicked.connect(self._pick)
        form.addRow(pick, self.file)
        self.elements = QLineEdit()
        self.elements.setPlaceholderText("ör. AU_PPB CU_PPM AS_PPM")
        form.addRow("Element sütunları", self.elements)
        self.columns = QLabel("")
        self.columns.setWordWrap(True)
        form.addRow("Dosyadaki sütunlar", self.columns)
        self.dl_fraction = _spin(0.5, 0.01, 1.0, 0.05, 2)
        self.dl_fraction.setToolTip("<DL yerine DL x bu oran kullanılır")
        form.addRow("Dedeksiyon altı: DL x", self.dl_fraction)
        self.negative_bdl = QCheckBox("Eksi değerler dedeksiyon altı kodu (-DL)")
        form.addRow(self.negative_bdl)

        self.th_group = QGroupBox("Anomali eşikleri (log değerler üzerinde)")
        tf = QFormLayout(self.th_group)
        self.sd_k = _spin(2.0, 0.0, 10.0, 0.5, 2)
        self.tukey_k = _spin(1.5, 0.0, 10.0, 0.5, 2)
        self.mad_k = _spin(0.0, 0.0, 10.0, 0.5, 2)
        self.pcts = QLineEdit()
        self.pcts.setPlaceholderText("ör. 95 98")
        self.method = QLineEdit()
        self.method.setPlaceholderText("boş: ilk yöntem; ör. med+3MAD")
        tf.addRow("Ortalama + k SS, k (0: yok)", self.sd_k)
        tf.addRow("Tukey Q3 + k IQR, k (0: yok)", self.tukey_k)
        tf.addRow("Medyan + k MAD, k (0: yok)", self.mad_k)
        tf.addRow("Yüzdelikler", self.pcts)
        tf.addRow("İşaret için yöntem", self.method)
        flags = QPushButton("İşaretli numuneleri CSV kaydet...")
        flags.clicked.connect(self._save_flags)
        tf.addRow(flags)
        left.addWidget(self.th_group)

        self.lr_group = QGroupBox("Log-oran dönüşümü")
        lf = QFormLayout(self.lr_group)
        self.transform = QComboBox()
        self.transform.addItem("clr: merkezlenmiş log-oran", "clr")
        self.transform.addItem("alr: referans elemente göre log-oran", "alr")
        self.ref = QLineEdit()
        self.ref.setPlaceholderText("alr için referans element, ör. AL_YUZDE")
        lf.addRow("Dönüşüm", self.transform)
        lf.addRow("Referans element", self.ref)
        save_lr = QPushButton("Dönüştürülmüş sütunlarla CSV kaydet...")
        save_lr.clicked.connect(self._save_logratio)
        lf.addRow(save_lr)
        left.addWidget(self.lr_group)

        self.pca_group = QGroupBox("Temel bileşen analizi")
        pf = QFormLayout(self.pca_group)
        self.basis = QComboBox()
        self.basis.addItem("clr değerleri (kovaryans)", "clr")
        self.basis.addItem("log değerleri (kovaryans)", "log")
        self.basis.addItem("standart log değerleri (korelasyon)", "logstd")
        self.components = _spin(0, 0, 50, 1, 0)
        self.components.setToolTip("Kaydedilecek skor sütunu sayısı. 0: hepsi")
        pf.addRow("Veri", self.basis)
        pf.addRow("Skor sütunu (0: hepsi)", self.components)
        save_pc = QPushButton("Skorlarla CSV kaydet...")
        save_pc.clicked.connect(self._save_scores)
        pf.addRow(save_pc)
        left.addWidget(self.pca_group)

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
        self._png = Path(tempfile.gettempdir()) / "minecore_geochem.png"
        self._mode_changed()

    def _groups(self) -> dict[str, QGroupBox]:
        return {"threshold": self.th_group, "logratio": self.lr_group, "pca": self.pca_group}

    def _mode_changed(self) -> None:
        for key, group in self._groups().items():
            group.setVisible(key == self.mode.currentData())

    def _pick(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Numuneler", "", "CSV (*.csv *.txt)")
        if path:
            self.file.setText(path)
            self.columns.setText(" ".join(ct.headers(path)))

    def _args(self, table: str | None, flags: str | None) -> tuple[str, argparse.Namespace]:
        if not self.file.text():
            raise ValueError("Numune dosyasını seçin.")
        if not self.elements.text().split():
            raise ValueError("Element sütunlarını yazın.")
        common: dict[str, object] = {
            "samples": self.file.text(), "elements": self.elements.text(),
            "dl_fraction": self.dl_fraction.value(),
            "negative_bdl": self.negative_bdl.isChecked(), "table": table,
            "png": str(self._png),
        }  # fmt: skip
        if self.mode.currentData() == "pca":
            return "geochem-pca", argparse.Namespace(
                **common, basis=self.basis.currentData(),
                components=int(self.components.value()) or None, out=flags,
            )  # fmt: skip
        if self.mode.currentData() == "logratio":
            return "geochem-logratio", argparse.Namespace(
                **common, transform=self.transform.currentData(),
                ref=self.ref.text().strip() or None, out=flags,
            )  # fmt: skip
        return "geochem-threshold", argparse.Namespace(
            **common, sd_k=self.sd_k.value() or None, tukey_k=self.tukey_k.value() or None,
            mad_k=self.mad_k.value() or None, percentiles=self.pcts.text(), flags=flags,
            method=self.method.text().strip() or None,
        )  # fmt: skip

    def run(self, table: str | None = None, flags: str | None = None) -> None:
        try:
            command, args = self._args(
                table if isinstance(table, str) else None, flags if isinstance(flags, str) else None
            )
            buf = io.StringIO()
            cli_geochem.HANDLERS[command](args, buf)
            self.out.setPlainText(buf.getvalue())
            pix = QPixmap(str(self._png))
            width = max(self.image.width() - 20, 500)
            self.image.setPixmap(
                pix.scaledToWidth(width, Qt.TransformationMode.SmoothTransformation)
            )
        except Exception as exc:
            QMessageBox.critical(self, "Jeokimya", str(exc))

    def _save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Sonuç", "jeokimya.csv", "CSV (*.csv)")
        if path:
            self.run(path)

    def _save_flags(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "İşaretler", "anomali.csv", "CSV (*.csv)")
        if path:
            self.run(None, path)

    def _save_logratio(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Log-oran", "log_oran.csv", "CSV (*.csv)")
        if path:
            self.run(None, path)

    def _save_scores(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Skorlar", "pca_skor.csv", "CSV (*.csv)")
        if path:
            self.run(None, path)
