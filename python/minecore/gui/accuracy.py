"""Check point accuracy dialog (OC12): surveyed check points against points
measured on a drone/lidar product or against a DSM surface. Runs the same
code as ``minecore survey accuracy``."""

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

from minecore import cli_survey, surfaces
from minecore.gui.layout import fit_to_screen
from minecore.gui.resource import _row, _spin
from minecore.project import Project

POINT_FILTER = "Nokta dosyası (*.csv *.txt *.dat *.gsi);;Tüm dosyalar (*)"
NONE = "(yok: ölçülen nokta dosyası kullan)"


class AccuracyDialog(QDialog):
    def __init__(self, project: Project, parent: QWidget) -> None:
        super().__init__(parent)
        self.project = project
        self.setWindowTitle("Kontrol noktası doğruluğu: drone / lidar / DSM")
        fit_to_screen(self, 800, 640)
        box = QVBoxLayout(self)
        form = QFormLayout()
        self.reference, self.measured = QLineEdit(), QLineEdit()
        self.surface = QComboBox()
        self.surface.addItem(NONE)
        self.surface.addItems(surfaces.surface_names(project))
        self.columns = QLineEdit("name,y,x,z")
        self.h_limit = _spin(0.0, 0.0, 100.0, 0.01, 3)
        self.v_limit = _spin(0.0, 0.0, 100.0, 0.01, 3)
        self.csv = QLineEdit()
        form.addRow("Kontrol noktaları (arazi ölçüsü)", self._browse(self.reference, False))
        form.addRow("Üründen ölçülen noktalar", self._browse(self.measured, False))
        form.addRow("veya yüzey (DSM, yalnız düşey)", self.surface)
        form.addRow("Sütun sırası", self.columns)
        form.addRow("Yatay RMSE sınırı, m (0: yok)", self.h_limit)
        form.addRow("Düşey RMSE sınırı, m (0: yok)", self.v_limit)
        form.addRow("Nokta tablosu CSV (isteğe bağlı)", self._browse(self.csv, True))
        run = QPushButton("Hesapla")
        run.clicked.connect(self._guard(self.compute))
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
                QMessageBox.critical(self, "Doğruluk", str(exc))

        return run

    def _browse(self, edit: QLineEdit, save: bool) -> QWidget:
        def pick() -> None:
            if save:
                path, _ = QFileDialog.getSaveFileName(self, "Kaydet", "", "CSV (*.csv)")
            else:
                path, _ = QFileDialog.getOpenFileName(self, "Dosya seç", "", POINT_FILTER)
            if path:
                edit.setText(path)

        w = QWidget()
        b = QPushButton("...")
        b.clicked.connect(pick)
        lay = _row(edit, b)
        lay.setContentsMargins(0, 0, 0, 0)
        w.setLayout(lay)
        return w

    def compute(self) -> None:
        if not self.reference.text():
            raise ValueError("Kontrol noktası dosyasını seçin.")
        chosen = self.surface.currentText()
        surface = None if chosen == NONE else chosen
        if surface is None and not self.measured.text():
            raise ValueError("Üründen ölçülen nokta dosyasını ya da bir yüzey seçin.")
        buf = io.StringIO()
        args = argparse.Namespace(
            reference=self.reference.text(),
            measured=None if surface else self.measured.text(),
            surface=surface,
            columns=self.columns.text(),
            h_limit=self.h_limit.value() or None,
            v_limit=self.v_limit.value() or None,
            csv=self.csv.text() or None,
        )
        cli_survey._accuracy(self.project, args, buf)
        self.out.setPlainText(buf.getvalue())
