"""Variography tools dialog (JK28): normal score transform and back-
transform, experimental variogram measures, variogram map, indicator
variograms, direct and cross variograms, LMC fit. Runs ``minecore nscore`` /
``backtr`` / ``variogram`` / ``variogram-map`` / ``variogram-indicator`` /
``variogram-cross`` / ``variogram-lmc``; tail limits, lags and tolerances are user inputs
(empty = not used)."""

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
    ("map", "Variogram haritası ve en sürekli yön"),
    ("indicator", "İndikatör variogramları (eşik / yüzdelik)"),
    ("cross", "Doğrudan ve çapraz variogramlar (birden çok değişken)"),
    ("lmc", "Çok değişkenli model uydurma (LMC, Goulard-Voltz)"),
)
VARIO_MODES = {"variogram", "map", "indicator", "cross", "lmc"}
MULTI_MODES = {"cross", "lmc"}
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
        self.vg_grade.setToolTip("Çapraz variogramda virgülle iki veya daha çok sütun: AU, CU")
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

        self.ind_group = QGroupBox("İndikatör eşikleri")
        inf = QFormLayout(self.ind_group)
        self.cut_kind = QComboBox()
        self.cut_kind.addItem("Veri yüzdelikleri (0-1)", "quantiles")
        self.cut_kind.addItem("Tenör eşikleri", "cutoffs")
        self.cuts = QLineEdit("0.25, 0.5, 0.75, 0.9")
        self.cuts.setToolTip("Virgülle ayrılmış değerler")
        inf.addRow("Eşik türü", self.cut_kind)
        inf.addRow("Eşikler", self.cuts)
        lay.addWidget(self.ind_group)

        self.lmc_group = QGroupBox("Ortak bölgeselleşme modeli (LMC)")
        lf = QFormLayout(self.lmc_group)
        self.structures = QLineEdit("nugget; spherical:50; spherical:200")
        self.structures.setToolTip(
            "Noktalı virgülle yapılar: nugget, spherical:menzil, exponential:büyük/orta/küçük"
        )
        self.model_angles = QLineEdit("0 0 0")
        self.model_angles.setToolTip("Elipsoid azimut, dalım, rake (derece)")
        self.lmc_json = QLineEdit()
        self.lmc_json.setPlaceholderText("boş: model kaydedilmez; ör. lmc.json")
        lf.addRow("Yapılar", self.structures)
        lf.addRow("Elipsoid açıları", self.model_angles)
        lf.addRow("Model dosyası (JSON)", self.lmc_json)
        lay.addWidget(self.lmc_group)

        self.map_group = QGroupBox("Variogram haritası")
        mf = QFormLayout(self.map_group)
        self.cell = _spin(10.0, 0.001, 1e5, 1.0, 3)
        self.ncells = _spin(10, 1, 100, 1, 0)
        self.vertical = QLineEdit()
        self.vertical.setPlaceholderText("boş: yatay düzlem; sayı: bu azimutta düşey düzlem")
        self.thickness = QLineEdit()
        self.thickness.setPlaceholderText("boş: sınır yok")
        self.step = _spin(15.0, 1.0, 90.0, 5.0, 1)
        self.search_lag = _spin(0.0, 0.0, 1e5, 1.0, 3)
        self.search_lag.setToolTip("Yön araması için adım. 0: arama yok")
        mf.addRow("Hücre boyu", self.cell)
        mf.addRow("Her yöne hücre sayısı", self.ncells)
        mf.addRow("Düzlem", self.vertical)
        mf.addRow("Düzleme en çok uzaklık", self.thickness)
        mf.addRow("Yön araması adımı (lag, 0: yok)", self.search_lag)
        mf.addRow("Azimut aralığı, derece", self.step)
        lay.addWidget(self.map_group)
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
        self.vg_group.setVisible(key in VARIO_MODES)
        self.map_group.setVisible(key == "map")
        self.ind_group.setVisible(key == "indicator")
        self.lmc_group.setVisible(key == "lmc")
        for w in (self.hole, self.downhole, self.lag, self.nlags, self.azimuth, self.dip):
            w.setEnabled(key in {"variogram", "indicator", "cross", "lmc"})
        self.measure.setEnabled(key == "variogram")
        self.table.setEnabled(key not in VARIO_MODES)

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
        if self.mode.currentData() == "map":
            names = self.xyz.text().split()
            if len(names) != 3 or not self.vg_grade.text().strip():
                raise ValueError("Tenör sütununu ve üç koordinat sütununu yazın.")
            return "variogram-map", argparse.Namespace(
                samples=self.file.text(), grade=self.vg_grade.text().strip(), x=names[0],
                y=names[1], z=names[2], cell=self.cell.value(), ncells=int(self.ncells.value()),
                vertical=_float(self.vertical.text()), thickness=_float(self.thickness.text()),
                search_lag=self.search_lag.value() or None, search_nlags=5,
                step=self.step.value(), tolerance=self.tol.value(),
                bandwidth=_float(self.band.text()), table=out_path or None, png=str(self._png),
            )  # fmt: skip
        if self.mode.currentData() in MULTI_MODES:
            return self._multi_args(out_path)
        if self.mode.currentData() == "indicator":
            names = self.xyz.text().split()
            if len(names) != 3 or not self.vg_grade.text().strip():
                raise ValueError("Tenör sütununu ve üç koordinat sütununu yazın.")
            if not self.cuts.text().strip():
                raise ValueError("En az bir eşik yazın.")
            kind = self.cut_kind.currentData()
            return "variogram-indicator", argparse.Namespace(
                samples=self.file.text(), grade=self.vg_grade.text().strip(), x=names[0],
                y=names[1], z=names[2], hole=self.hole.text().strip() or None,
                downhole=self.downhole.isChecked(),
                quantiles=self.cuts.text() if kind == "quantiles" else None,
                cutoffs=self.cuts.text() if kind == "cutoffs" else None,
                lag=self.lag.value(), nlags=int(self.nlags.value()),
                azimuth=_float(self.azimuth.text()), dip=self.dip.value(),
                tolerance=self.tol.value(), bandwidth=_float(self.band.text()),
                table=out_path or None, png=str(self._png),
            )  # fmt: skip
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

    def _multi_args(self, out_path: str) -> tuple[str, argparse.Namespace]:
        names = self.xyz.text().split()
        grades = [g for g in self.vg_grade.text().replace(";", ",").split(",") if g.strip()]
        if len(names) != 3 or len(grades) < 2:
            raise ValueError("Virgülle en az iki tenör sütunu ve üç koordinat sütunu yazın.")
        ns = argparse.Namespace(
            samples=self.file.text(), grades=",".join(g.strip() for g in grades),
            x=names[0], y=names[1], z=names[2], hole=self.hole.text().strip() or None,
            downhole=self.downhole.isChecked(), lag=self.lag.value(),
            nlags=int(self.nlags.value()), azimuth=_float(self.azimuth.text()),
            dip=self.dip.value(), tolerance=self.tol.value(),
            bandwidth=_float(self.band.text()), png=str(self._png),
        )  # fmt: skip
        if self.mode.currentData() == "cross":
            ns.table = out_path or None
            return "variogram-cross", ns
        structures = [t.strip() for t in self.structures.text().split(";") if t.strip()]
        if not structures:
            raise ValueError("En az bir yapı yazın, ör. nugget; spherical:50")
        try:
            angles = [float(t.replace(",", ".")) for t in self.model_angles.text().split()]
        except ValueError as exc:
            raise ValueError("Elipsoid açıları: üç sayı yazın (azimut dalım rake).") from exc
        if len(angles) != 3:
            raise ValueError("Elipsoid açıları: üç sayı yazın (azimut dalım rake).")
        ns.structure = structures
        ns.model_azimuth, ns.model_dip, ns.model_rake = angles
        ns.json = self.lmc_json.text().strip() or None
        return "variogram-lmc", ns

    def run(self) -> None:
        if self.mode.currentData() in VARIO_MODES:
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
