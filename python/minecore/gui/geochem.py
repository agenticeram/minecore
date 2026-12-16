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
    ("cluster", "Kümeleme ile domain (k-ortalama, Gauss karışımı)"),
    ("compare", "Kümeleri litoloji loguyla karşılaştır"),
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

        self.cl_group = QGroupBox("Kümeleme")
        kf = QFormLayout(self.cl_group)
        self.cl_method = QComboBox()
        self.cl_method.addItem("k-ortalama (dirsek, siluet)", "kmeans")
        self.cl_method.addItem("Gauss karışım modeli (EM, BIC, olasılık)", "gmm")
        kf.addRow("Yöntem", self.cl_method)
        self.cl_basis = QComboBox()
        self.cl_basis.addItem("clr değerleri", "clr")
        self.cl_basis.addItem("log değerleri", "log")
        self.cl_basis.addItem("standart log değerleri", "logstd")
        self.k = _spin(4, 1, 50, 1, 0)
        self.k_from = _spin(2, 0, 50, 1, 0)
        self.k_to = _spin(8, 0, 50, 1, 0)
        self.k_from.setToolTip("Dirsek ve siluet taraması. 0: tarama yok")
        self.restarts = _spin(10, 1, 200, 1, 0)
        self.seed = _spin(0, 0, 1e6, 1, 0)
        self.seed.setToolTip("Aynı tohumla aynı sonuç alınır")
        kf.addRow("Veri", self.cl_basis)
        kf.addRow("Küme sayısı k", self.k)
        kf.addRow("Tarama: k başlangıç (0: yok)", self.k_from)
        kf.addRow("Tarama: k bitiş", self.k_to)
        kf.addRow("Yeniden başlatma", self.restarts)
        kf.addRow("Rastgele tohum", self.seed)
        save_cl = QPushButton("Küme sütunuyla CSV kaydet...")
        save_cl.clicked.connect(self._save_clusters)
        kf.addRow(save_cl)
        left.addWidget(self.cl_group)

        self.cmp_group = QGroupBox("Küme ve litoloji karşılaştırması")
        mf = QFormLayout(self.cmp_group)
        self.cluster_col = QLineEdit("cluster")
        self.lith_col = QLineEdit()
        self.lith_col.setPlaceholderText("ör. LITOLOJI")
        self.lith_file = QLineEdit()
        self.lith_file.setPlaceholderText("boş: litoloji aynı dosyada")
        pick_l = QPushButton("Litoloji dosyası (isteğe bağlı)...")
        pick_l.clicked.connect(self._pick_lith)
        self.key_col = QLineEdit()
        self.key_col.setPlaceholderText("boş: kuyu ve orta derinlikle litoloji logundan")
        mf.addRow("Küme sütunu", self.cluster_col)
        mf.addRow("Litoloji sütunu", self.lith_col)
        mf.addRow(pick_l, self.lith_file)
        mf.addRow("Eşleştirme sütunu", self.key_col)
        left.addWidget(self.cmp_group)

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
        return {"threshold": self.th_group, "logratio": self.lr_group, "pca": self.pca_group,
                "cluster": self.cl_group, "compare": self.cmp_group}  # fmt: skip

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
        if self.mode.currentData() == "compare":
            if not self.lith_col.text().strip():
                raise ValueError("Litoloji sütununu yazın.")
            return "cluster-compare", argparse.Namespace(
                samples=self.file.text(), cluster=self.cluster_col.text().strip() or "cluster",
                lith=self.lith_col.text().strip(), lith_file=self.lith_file.text().strip() or None,
                key=self.key_col.text().strip() or None, table=table, png=str(self._png),
            )  # fmt: skip
        if not self.elements.text().split():
            raise ValueError("Element sütunlarını yazın.")
        common: dict[str, object] = {
            "samples": self.file.text(), "elements": self.elements.text(),
            "dl_fraction": self.dl_fraction.value(),
            "negative_bdl": self.negative_bdl.isChecked(), "table": table,
            "png": str(self._png),
        }  # fmt: skip
        if self.mode.currentData() == "cluster":
            k0, k1 = int(self.k_from.value()), int(self.k_to.value())
            return "geochem-cluster", argparse.Namespace(
                **common, method=self.cl_method.currentData(),
                basis=self.cl_basis.currentData(), k=int(self.k.value()),
                k_range=f"{k0} {k1}" if k0 else None, restarts=int(self.restarts.value()),
                seed=int(self.seed.value()), out=flags,
            )  # fmt: skip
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

    def _save_clusters(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Kümeler", "kumeler.csv", "CSV (*.csv)")
        if path:
            self.run(None, path)

    def _pick_lith(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Litoloji", "", "CSV (*.csv *.txt)")
        if path:
            self.lith_file.setText(path)
