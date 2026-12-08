"""Bench crest/toe lines and as-built bench geometry dialog (OC15).

Runs ``minecore survey benches``: traces crest and toe lines on an as-built
surface, measures face angle, bench height and berm width on profiles and
checks them against the user's design values and tolerances.
"""

from __future__ import annotations

import argparse
import io
from collections.abc import Callable

from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import (
    QCheckBox,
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
from minecore.gui.resource import _spin
from minecore.project import Project


class BenchCheckDialog(QDialog):
    def __init__(self, project: Project, parent: QWidget) -> None:  # noqa: PLR0915 - one widget per row
        super().__init__(parent)
        self.project = project
        self.changed = False
        self.setWindowTitle("Basamak tepe / topuk çizgileri ve basamak geometrisi kontrolü")
        fit_to_screen(self, 860, 760)
        box = QVBoxLayout(self)
        form = QFormLayout()
        box.addLayout(form)
        self.surface = QComboBox()
        self.surface.addItems(surfaces.surface_names(project))
        self.face_min = _spin(45.0, 1.0, 89.0, 1.0, 1)
        self.cell = _spin(0.5, 0.05, 20.0, 0.1)
        self.min_area = _spin(0.0, 0.0, 1e6, 10.0, 0)
        self.min_length = _spin(0.0, 0.0, 1e4, 5.0, 1)
        self.spacing = _spin(0.0, 0.0, 1e4, 5.0, 1)
        self.reach = _spin(0.0, 0.0, 1e4, 5.0, 1)
        self.min_height = _spin(1.0, 0.1, 1e3, 0.5, 1)
        self.check = QCheckBox("Tasarıma göre kontrol et")
        self.d_angle = _spin(0.0, 0.0, 90.0, 1.0, 1)
        self.d_angle_tol = _spin(0.0, 0.0, 45.0, 0.5, 1)
        self.d_height = _spin(0.0, 0.0, 100.0, 0.5, 2)
        self.d_height_tol = _spin(0.0, 0.0, 50.0, 0.1, 2)
        self.d_berm = _spin(0.0, 0.0, 200.0, 0.5, 2)
        self.save = QLineEdit("tepe_topuk")
        self.csv = QLineEdit()
        pick = QPushButton("Profil CSV...")
        pick.clicked.connect(self._pick_csv)
        form.addRow("Ocak yüzeyi (ölçülen)", self.surface)
        form.addRow("Şev yüzü sınır eğimi, derece", self.face_min)
        form.addRow("Çizgi izleme hücresi, m", self.cell)
        form.addRow("En küçük şev yüzü alanı, m2", self.min_area)
        form.addRow("En kısa çizgi, m", self.min_length)
        form.addRow("Profil aralığı (tepe boyunca), m", self.spacing)
        form.addRow("Profil uzunluğu (aşağı), m", self.reach)
        form.addRow("En küçük basamak yüksekliği, m", self.min_height)
        form.addRow(self.check)
        form.addRow("Tasarım şev açısı, derece", self.d_angle)
        form.addRow("Şev açısı toleransı, ±derece", self.d_angle_tol)
        form.addRow("Tasarım basamak yüksekliği, m", self.d_height)
        form.addRow("Yükseklik toleransı, ±m", self.d_height_tol)
        form.addRow("En küçük berm genişliği, m", self.d_berm)
        form.addRow("Çizgileri dizi seti olarak kaydet", self.save)
        form.addRow(pick, self.csv)
        run = QPushButton("Çizgileri çıkar ve ölç")
        run.clicked.connect(self._guard(self.run))
        form.addRow(run)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.out.setFont(font)
        box.addWidget(self.out)

    def _pick_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "CSV", "", "CSV (*.csv)")
        if path:
            self.csv.setText(path)

    def _guard(self, slot: Callable[[], None]) -> Callable[[], None]:
        def run() -> None:
            try:
                slot()
            except Exception as exc:
                QMessageBox.critical(self, "Basamak kontrolü", str(exc))

        return run

    def run(self) -> None:
        if not self.surface.currentText():
            raise ValueError("Projede yüzey yok.")
        if self.spacing.value() <= 0 or self.reach.value() <= 0:
            raise ValueError("Profil aralığını ve profil uzunluğunu girin.")
        design: dict[str, float | None] = dict.fromkeys(
            ("design_angle", "angle_tol", "design_height", "height_tol", "min_berm")
        )
        if self.check.isChecked():
            if self.d_angle.value() <= 0 or self.d_height.value() <= 0:
                raise ValueError("Tasarım şev açısını ve basamak yüksekliğini girin.")
            design = {
                "design_angle": self.d_angle.value(),
                "angle_tol": self.d_angle_tol.value(),
                "design_height": self.d_height.value(),
                "height_tol": self.d_height_tol.value(),
                "min_berm": self.d_berm.value(),
            }
        buf = io.StringIO()
        args = argparse.Namespace(
            surface=self.surface.currentText(),
            face_min=self.face_min.value(),
            cell=self.cell.value(),
            min_area=self.min_area.value(),
            min_length=self.min_length.value(),
            spacing=self.spacing.value(),
            reach=self.reach.value(),
            step=0.1,
            min_height=self.min_height.value(),
            save=self.save.text().strip() or None,
            csv=self.csv.text() or None,
            dxf=None,
            **design,
        )
        cli_survey._benches(self.project, args, buf)
        self.out.setPlainText(buf.getvalue())
        self.changed = bool(args.save)
