"""Contact analysis (JK17) and top cut selection (JK18) dialog. Runs
``minecore contact`` / ``minecore topcut``; significance, tolerance and the
Parrish thresholds are user inputs (0 = not used)."""

from __future__ import annotations

import argparse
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

from minecore import cli_grade
from minecore import contact as ct
from minecore.gui.layout import fit_to_screen
from minecore.gui.resource import _spin

MODES = (("contact", "Kontak analizi (sert / yumuşak sınır)"),
         ("topcut", "Üst kesme seçimi (decile, kümülatif CV, kırılma)"))  # fmt: skip


def _combo() -> QComboBox:
    box = QComboBox()
    box.setEditable(True)
    return box


class GradeAnalysisDialog(QDialog):
    def __init__(self, parent: QWidget, mode: str = "contact") -> None:  # noqa: PLR0915
        super().__init__(parent)
        self.setWindowTitle("Kontak analizi ve üst kesme seçimi")
        fit_to_screen(self, 1400, 900)
        top = QHBoxLayout(self)
        left = QVBoxLayout()
        top.addLayout(left, 1)
        form = QFormLayout()
        left.addLayout(form)
        self.mode = QComboBox()
        for key, text in MODES:
            self.mode.addItem(text, key)
        self.mode.setCurrentIndex(0 if mode == "contact" else 1)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        form.addRow("Analiz", self.mode)
        self.file = QLineEdit()
        pick = QPushButton("Numuneler (kuyu, başlangıç, bitiş, tenör)...")
        pick.clicked.connect(self._pick)
        form.addRow(pick, self.file)
        self.grade = _combo()
        form.addRow("Tenör sütunu", self.grade)
        self.domain_file = QLineEdit()
        self.domain_file.setPlaceholderText("boş: alan sütunu numune dosyasında")
        pick_d = QPushButton("Alan dosyası (litoloji logu)...")
        pick_d.clicked.connect(self._pick_domain)
        form.addRow(pick_d, self.domain_file)
        self.domain_col = _combo()
        form.addRow("Alan sütunu (litoloji, domain)", self.domain_col)

        self.contact_box = QGroupBox("Kontak analizi")
        cf = QFormLayout(self.contact_box)
        self.dom_a = _combo()
        self.dom_b = _combo()
        self.dom_a.setPlaceholderText("boş: tüm çiftler")
        cf.addRow("Alan A (eksi mesafe)", self.dom_a)
        cf.addRow("Alan B (artı mesafe)", self.dom_b)
        self.bin = _spin(2.0, 0.01, 1000.0, 0.5, 2)
        self.maxd = _spin(20.0, 0.1, 10000.0, 5.0, 1)
        self.near = _spin(0.0, 0.0, 1000.0, 0.5, 2)
        self.gap = _spin(0.0, 0.0, 1000.0, 0.5, 2)
        self.alpha = _spin(0.0, 0.0, 0.5, 0.01, 3)
        self.tol = _spin(0.0, 0.0, 10.0, 0.05, 3)
        self.alpha.setToolTip("Örn. 0,05. 0: karar göstergesi verilmez.")
        self.tol.setToolTip("Uzak alan ortalamasına göre oran, örn. 0,15. 0: geçiş mesafesi yok.")
        cf.addRow("Sınıf aralığı m", self.bin)
        cf.addRow("Kontaktan en çok mesafe m", self.maxd)
        cf.addRow("Yakın pencere m (0: bir sınıf)", self.near)
        cf.addRow("Ara veren boşluk m", self.gap)
        cf.addRow("Anlamlılık düzeyi (0: yok)", self.alpha)
        cf.addRow("Tolerans, uzak ortalamaya oran (0: yok)", self.tol)
        left.addWidget(self.contact_box)

        self.top_box = QGroupBox("Üst kesme")
        tf = QFormLayout(self.top_box)
        self.only = _combo()
        self.only.setPlaceholderText("boş: tüm numuneler")
        tf.addRow("Yalnız bu alan", self.only)
        self.pcts = QLineEdit("95 97.5 99 99.5 99.9")
        self.caps = QLineEdit()
        self.caps.setPlaceholderText("denenecek kesme değerleri, ör. 10 15 20")
        tf.addRow("Yüzdelikler", self.pcts)
        tf.addRow("Kullanıcı kesme değerleri", self.caps)
        self.t1 = _spin(0.0, 0.0, 1.0, 0.05, 3)
        self.t2 = _spin(0.0, 0.0, 100.0, 0.1, 2)
        self.t3 = _spin(0.0, 0.0, 1.0, 0.01, 3)
        self.t1.setToolTip("Parrish (1997) başvuru değeri 0,40")
        self.t2.setToolTip("Parrish (1997) başvuru değeri 2,3")
        self.t3.setToolTip("Parrish (1997) başvuru değeri 0,10")
        tf.addRow("Üst decile metal payı sınırı (0: yok)", self.t1)
        tf.addRow("Üst / 9. decile metal oranı sınırı (0: yok)", self.t2)
        tf.addRow("Üst yüzdelik metal payı sınırı (0: yok)", self.t3)
        self.apply = _spin(0.0, 0.0, 1e9, 1.0, 4)
        tf.addRow("Uygulanacak kesme değeri", self.apply)
        save = QPushButton("Kesilmiş tenörle CSV kaydet...")
        save.clicked.connect(self._save)
        tf.addRow(save)
        left.addWidget(self.top_box)

        run = QPushButton("Hesapla")
        run.clicked.connect(self.run)
        left.addWidget(run)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.out.setFont(font)
        left.addWidget(self.out, 1)
        self.image = QLabel("Grafikler burada görünür")
        self.image.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        scroll = QScrollArea()
        scroll.setWidget(self.image)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(650)
        top.addWidget(scroll, 1)
        self._png = Path(tempfile.gettempdir()) / "minecore_grade.png"
        self._mode_changed()

    def _mode_changed(self) -> None:
        contact = self.mode.currentData() == "contact"
        self.contact_box.setVisible(contact)
        self.top_box.setVisible(not contact)

    def _pick(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Numuneler", "", "CSV (*.csv *.txt)")
        if path:
            self.file.setText(path)
            cols = ct.headers(path)
            for box in (self.grade, self.domain_col):
                box.clear()
                box.addItems(["", *cols])

    def _pick_domain(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Alan dosyası", "", "CSV (*.csv *.txt)")
        if path:
            self.domain_file.setText(path)
            self.domain_col.clear()
            self.domain_col.addItems(["", *ct.headers(path)])

    def _args(self, csv_path: str | None = None) -> argparse.Namespace:
        if not self.file.text():
            raise ValueError("Numune dosyasını seçin.")
        if not self.grade.currentText().strip():
            raise ValueError("Tenör sütununu seçin.")
        common: dict[str, object] = {
            "samples": self.file.text(), "grade": self.grade.currentText().strip(),
            "hole": None, "frm": None, "to": None,
            "domain_file": self.domain_file.text().strip() or None,
            "domain_col": self.domain_col.currentText().strip() or None, "table": None,
            "png": str(self._png),
        }  # fmt: skip
        if self.mode.currentData() == "contact":
            return argparse.Namespace(
                **common, a=self.dom_a.currentText().strip() or None,
                b=self.dom_b.currentText().strip() or None, bin=self.bin.value(),
                max_distance=self.maxd.value(), window=self.near.value() or None,
                max_gap=self.gap.value(), alpha=self.alpha.value() or None,
                tolerance=self.tol.value() or None, min_contacts=1,
            )  # fmt: skip
        return argparse.Namespace(
            **common, domain=self.only.currentText().strip() or None, unweighted=False,
            percentiles=self.pcts.text(), cap=self.caps.text(),
            decile_share=self.t1.value() or None, decile_ratio=self.t2.value() or None,
            percentile_share=self.t3.value() or None,
            apply=self.apply.value() or None if csv_path else None, csv=csv_path,
        )  # fmt: skip

    def run(self, csv_path: str | None = None) -> None:
        try:
            args = self._args(csv_path if isinstance(csv_path, str) else None)
            buf = io.StringIO()
            if self.mode.currentData() == "contact":
                cli_grade.contact_command(args, buf)
            else:
                cli_grade.topcut_command(args, buf)
            self.out.setPlainText(buf.getvalue())
            pix = QPixmap(str(self._png))
            width = max(self.image.width() - 20, 500)
            self.image.setPixmap(
                pix.scaledToWidth(width, Qt.TransformationMode.SmoothTransformation)
            )
        except Exception as exc:
            QMessageBox.critical(self, "Kontak / üst kesme", str(exc))

    def _save(self) -> None:
        if not self.apply.value() > 0:
            QMessageBox.warning(self, "Üst kesme", "Uygulanacak kesme değerini girin.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Kesilmiş", "ust_kesme.csv", "CSV (*.csv)")
        if path:
            self.run(path)
