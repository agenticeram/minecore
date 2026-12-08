"""Bench crest/toe dialog (OC15 part): extract crest and toe lines from a
surveyed or scanned surface and check them against design lines. Runs the
same code as ``minecore surface crest-toe``."""

from __future__ import annotations

import argparse
import io
from collections.abc import Callable

from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from minecore import cli_surfacetools, strings, surfaces
from minecore.gui.layout import fit_to_screen
from minecore.gui.resource import _row, _spin
from minecore.project import Project

NONE = "(yok: kontrol yapma)"


class BenchLinesDialog(QDialog):
    def __init__(self, project: Project, parent: QWidget) -> None:
        super().__init__(parent)
        self.project = project
        self.changed = False
        self.setWindowTitle("Basamak üst ve alt kenarı: çıkarım ve tasarım kontrolü")
        fit_to_screen(self, 820, 680)
        box = QVBoxLayout(self)
        form = QFormLayout()
        self.surface = QComboBox()
        self.surface.addItems(surfaces.surface_names(project))
        self.face = _spin(0.0, 0.0, 89.9, 1.0, 1)
        self.min_len = _spin(0.0, 0.0, 1e4, 1.0)
        self.simplify = _spin(0.0, 0.0, 100.0, 0.05, 3)
        self.save = QLineEdit("basamak_kenarlari")
        self.dxf = QLineEdit()
        self.design = QComboBox()
        self.design.addItem(NONE)
        self.design.addItems(strings.string_names(project))
        self.crest_layers, self.toe_layers = QLineEdit(), QLineEdit()
        self.tol = _spin(0.0, 0.0, 100.0, 0.1, 3)
        self.spacing = _spin(1.0, 0.01, 1e3, 0.5)
        self.csv = QLineEdit()
        form.addRow("Yüzey (ölçü / tarama)", self.surface)
        form.addRow("Şev yüzü eşiği, ° (bu eğim ve üstü şev)", self.face)
        form.addRow("En kısa çizgi, m (kısası atılır)", self.min_len)
        form.addRow("Sadeleştirme toleransı, m (0: yok)", self.simplify)
        form.addRow("Dizi seti adı (boşsa kaydetme)", self.save)
        form.addRow("DXF çıktısı (isteğe bağlı)", self._browse(self.dxf, "DXF (*.dxf)"))
        form.addRow("Tasarım dizi seti", self.design)
        form.addRow("Tasarım üst kenar katmanları (virgülle)", self.crest_layers)
        form.addRow("Tasarım alt kenar katmanları (virgülle)", self.toe_layers)
        form.addRow("Plan toleransı, m", self.tol)
        form.addRow("Örnek aralığı, m", self.spacing)
        form.addRow("Kontrol CSV (isteğe bağlı)", self._browse(self.csv, "CSV (*.csv)"))
        run = QPushButton("Çıkar")
        run.clicked.connect(self._guard(self.extract))
        form.addRow(run)
        box.addLayout(form)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.out.setFont(font)
        box.addWidget(self.out)

    def _guard(self, slot: Callable[[], None]) -> Callable[[], None]:
        def run() -> None:
            try:
                slot()
            except (Exception, SystemExit) as exc:
                QMessageBox.critical(self, "Basamak kenarı", str(exc))

        return run

    def _browse(self, edit: QLineEdit, filt: str) -> QWidget:
        def pick() -> None:
            path, _ = QFileDialog.getSaveFileName(self, "Kaydet", "", filt)
            if path:
                edit.setText(path)

        w = QWidget()
        b = QPushButton("...")
        b.clicked.connect(pick)
        lay = _row(edit, b)
        lay.setContentsMargins(0, 0, 0, 0)
        w.setLayout(lay)
        return w

    @staticmethod
    def _layers(edit: QLineEdit) -> list[str]:
        return [t.strip() for t in edit.text().split(",") if t.strip()]

    def extract(self) -> None:
        if not self.surface.currentText():
            raise ValueError("Projede yüzey yok.")
        if self.face.value() <= 0:
            raise ValueError("Şev yüzü eşiğini girin (ör. 45°).")
        chosen = self.design.currentText()
        design = None if chosen == NONE else chosen
        if design and self.tol.value() <= 0:
            raise ValueError("Tasarım kontrolü için plan toleransını girin.")
        buf = io.StringIO()
        args = argparse.Namespace(
            surface=self.surface.currentText(),
            face_angle=self.face.value(),
            min_length=self.min_len.value(),
            simplify=self.simplify.value(),
            save=self.save.text().strip() or None,
            dxf=self.dxf.text() or None,
            design=design,
            crest_layers=self._layers(self.crest_layers),
            toe_layers=self._layers(self.toe_layers),
            tolerance=self.tol.value() if design else None,
            spacing=self.spacing.value(),
            csv=self.csv.text() or None,
        )
        cli_surfacetools._crest_toe(self.project, args, buf)
        self.out.setPlainText(buf.getvalue())
        if args.save:
            self.changed = True
