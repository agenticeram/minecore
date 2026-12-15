"""Kriging neighbourhood analysis dialog (JK30). Runs ``minecore kna`` on the open
project: samples from a drillhole field, a saved variogram, test blocks typed
or read from a CSV, and lists of maximum samples, search factors and block
sizes. Target KE and SoR are user inputs (0 = not used)."""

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

from minecore import cli_kna
from minecore.blockmodel.workflow import load_variograms
from minecore.drillholes import DrillholeDatabase
from minecore.estimation import kna
from minecore.gui.layout import fit_to_screen
from minecore.gui.resource import EllipsoidBox, _spin, numeric_interval_fields
from minecore.project import Project


def _floats(text: str) -> list[float]:
    return [float(t.replace(",", ".")) for t in text.replace(";", " ").split() if t]


def parse_triples(text: str) -> list[list[float]]:
    """``"10 10 5; 20 20 10"`` or one triple per line -> [[10, 10, 5], [20, 20, 10]]."""
    out = []
    for part in text.replace("\n", ";").split(";"):
        vals = [float(t.replace(",", ".")) for t in part.replace("x", " ").split() if t]
        if not vals:
            continue
        if len(vals) != 3:
            raise ValueError(f"Üç değer gerekli: {part.strip()!r}")
        out.append(vals)
    return out


class KnaDialog(QDialog):
    def __init__(self, db: DrillholeDatabase, project: Project, parent: QWidget) -> None:  # noqa: PLR0915
        super().__init__(parent)
        self.project_path = str(project.path)
        self.setWindowTitle("Kriging komşuluk analizi (KNA)")
        fit_to_screen(self, 1400, 900)
        top = QHBoxLayout(self)
        left = QVBoxLayout()
        top.addLayout(left, 1)
        form = QFormLayout()
        left.addLayout(form)
        self.source = QComboBox()
        self.source.addItems(numeric_interval_fields(db))
        form.addRow("Örnekler (tablo/alan)", self.source)
        self.variograms = load_variograms(project)
        self.variogram = QComboBox()
        self.variogram.addItems(sorted(self.variograms))
        self.variogram.currentTextChanged.connect(self._search_from_variogram)
        form.addRow("Variogram modeli", self.variogram)
        self.method = QComboBox()
        self.method.addItem("Sıradan kriging (OK)", "ok")
        self.method.addItem("Basit kriging (SK, ortalama: örnek ortalaması)", "sk")
        form.addRow("Yöntem", self.method)
        self.blocks = QPlainTextEdit()
        self.blocks.setPlaceholderText("Her satıra bir test bloğu merkezi: X Y Z")
        self.blocks.setMaximumHeight(90)
        pick = QPushButton("CSV'den ekle...")
        pick.clicked.connect(self._pick_blocks)
        form.addRow(pick, self.blocks)
        self.max = QLineEdit("4 8 12 16 24 32")
        self.max.setToolTip("Denenecek en çok örnek sayıları")
        form.addRow("En çok örnek (liste)", self.max)
        self.min = QSpinBox()
        self.min.setRange(1, 1000)
        self.min.setValue(4)
        form.addRow("En az örnek", self.min)
        self.factor = QLineEdit("1")
        self.factor.setToolTip("Arama elipsoidi yarıçaplarının çarpanları, ör. 0,5 1 1,5 2")
        form.addRow("Arama çarpanları (liste)", self.factor)
        self.sizes = QLineEdit("10 10 5")
        self.sizes.setToolTip("Blok boyutları; birden çoksa ';' ile ayırın: 10 10 5; 20 20 10")
        form.addRow("Blok boyutları (m)", self.sizes)
        self.disc = QSpinBox()
        self.disc.setRange(1, 10)
        self.disc.setValue(2)
        form.addRow("Ayrıklaştırma (eksen başına)", self.disc)
        self.per_hole = QSpinBox()
        self.per_hole.setRange(0, 1000)
        form.addRow("Kuyu başına en çok (0: sınırsız)", self.per_hole)
        self.target_ke = _spin(0.0, 0.0, 1.0, 0.05, 3)
        self.target_sor = _spin(0.0, 0.0, 2.0, 0.05, 3)
        form.addRow("Hedef KE (0: yok)", self.target_ke)
        form.addRow("Hedef SoR (0: yok)", self.target_sor)
        self.search = EllipsoidBox("Temel arama elipsoidi (çarpan 1)")
        left.addWidget(self.search)
        self._search_from_variogram()
        run = QPushButton("Hesapla")
        run.clicked.connect(self.run)
        left.addWidget(run)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.out.setFont(font)
        left.addWidget(self.out, 1)
        save = QPushButton("Ayrıntı ve özet tablolarını CSV kaydet...")
        save.clicked.connect(self._save)
        left.addWidget(save)
        self.image = QLabel("Grafik burada görünür")
        self.image.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        scroll = QScrollArea()
        scroll.setWidget(self.image)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(650)
        top.addWidget(scroll, 1)
        self._png = Path(tempfile.gettempdir()) / "minecore_kna.png"

    def _search_from_variogram(self) -> None:
        vg = self.variograms.get(self.variogram.currentText())
        if vg is not None and vg.structures:
            self.search.set_value(max(vg.structures, key=lambda s: s.ranges.major).ranges)

    def _pick_blocks(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Test blokları", "", "CSV (*.csv *.txt)")
        if path:
            try:
                pts = kna.read_blocks(path)
            except Exception as exc:
                QMessageBox.critical(self, "Test blokları", str(exc))
                return
            lines = [self.blocks.toPlainText().strip()] if self.blocks.toPlainText().strip() else []
            lines += [f"{x:.3f} {y:.3f} {z:.3f}" for x, y, z in pts]
            self.blocks.setPlainText("\n".join(lines))

    def args(self, table: str | None = None, summary: str | None = None) -> argparse.Namespace:
        if not self.source.currentText():
            raise ValueError("Projede sayısal bir aralık alanı yok; önce sondaj verisi yükleyin.")
        if not self.variogram.currentText():
            raise ValueError("Kayıtlı variogram yok; önce 'Variogram analizi' ile kaydedin.")
        blocks = parse_triples(self.blocks.toPlainText())
        if not blocks:
            raise ValueError("En az bir test bloğu merkezi yazın (X Y Z).")
        sizes = parse_triples(self.sizes.text())
        if not sizes:
            raise ValueError("En az bir blok boyutu yazın (DX DY DZ).")
        e = self.search.value()
        source = self.source.currentText().replace(" / ", "/")
        return argparse.Namespace(
            samples=None, project=self.project_path, source=source,
            grade=None, x=None, y=None, z=None, hole=None,
            variogram=self.variogram.currentText(), block=blocks, blocks=None,
            max=[int(v) for v in _floats(self.max.text())], min=self.min.value(),
            factor=_floats(self.factor.text()), size=sizes,
            radius=[e.major, e.semi, e.minor], angles=[e.azimuth, e.dip, e.rake],
            per_hole=self.per_hole.value(), disc=[self.disc.value()] * 3,
            method=self.method.currentData(), mean=None,
            target_ke=self.target_ke.value() or None, target_sor=self.target_sor.value() or None,
            table=table, summary=summary, weights=None, weights_for=None,
            png=str(self._png), json=False,
        )  # fmt: skip

    def run(self, table: str | None = None, summary: str | None = None) -> None:
        try:
            args = self.args(table if isinstance(table, str) else None, summary)
            buf = io.StringIO()
            cli_kna.kna_command(args, buf)
            self.out.setPlainText(buf.getvalue())
            pix = QPixmap(str(self._png))
            width = max(self.image.width() - 20, 500)
            self.image.setPixmap(
                pix.scaledToWidth(width, Qt.TransformationMode.SmoothTransformation)
            )
        except Exception as exc:
            QMessageBox.critical(self, "Kriging komşuluk analizi", str(exc))

    def _save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Ayrıntı tablosu", "kna.csv", "CSV (*.csv)")
        if path:
            p = Path(path)
            self.run(str(p), str(p.with_name(p.stem + "_ozet.csv")))
