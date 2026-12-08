"""Plane failure dialog (JT19). Runs ``minecore geotech planar``; strengths,
water, seismic coefficient and target FS are typed by the user."""

from __future__ import annotations

import argparse
import io

from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFormLayout,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from minecore import cli_geotech
from minecore.gui.layout import fit_to_screen
from minecore.gui.resource import _spin


class PlanarDialog(QDialog):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Şev duraylılığı: düzlemsel kayma (limit denge)")
        fit_to_screen(self, 720, 760)
        box = QVBoxLayout(self)
        form = QFormLayout()
        box.addLayout(form)
        self.h = _spin(0.0, 0.0, 2000.0, 1.0, 1)
        self.face = _spin(0.0, 0.0, 90.0, 1.0, 1)
        self.plane = _spin(0.0, 0.0, 89.0, 1.0, 1)
        self.critical = QCheckBox("Kritik çekme çatlağı derinliği (kuru)")
        self.critical.setChecked(True)
        self.z = _spin(0.0, 0.0, 2000.0, 0.5, 2)
        self.gamma = _spin(0.0, 0.0, 40.0, 0.5, 2)
        self.c = _spin(0.0, 0.0, 10000.0, 5.0, 1)
        self.phi = _spin(0.0, 0.0, 70.0, 1.0, 1)
        self.fill = _spin(0.0, 0.0, 100.0, 10.0, 0)
        self.kh = _spin(0.0, 0.0, 1.0, 0.01, 3)
        self.bolt = _spin(0.0, 0.0, 1e6, 50.0, 1)
        self.plunge = _spin(0.0, -30.0, 90.0, 5.0, 1)
        self.target = _spin(0.0, 0.0, 5.0, 0.1, 2)
        for label, w in (
            ("Şev yüksekliği H, m", self.h), ("Şev yüzü açısı, derece", self.face),
            ("Kayma düzlemi eğimi, derece", self.plane), ("", self.critical),
            ("Çekme çatlağı derinliği, m", self.z), ("Birim hacim ağırlık, kN/m3", self.gamma),
            ("Düzlemde kohezyon, kPa", self.c), ("Düzlemde içsel sürtünme, derece", self.phi),
            ("Çatlakta su doluluğu, %", self.fill), ("Yatay deprem katsayısı, g", self.kh),
            ("Bulon/ankraj kuvveti, kN/m", self.bolt), ("Bulon dalımı (yataydan aşağı), derece",
                                                       self.plunge),
            ("Hedef FS (0: yok)", self.target),
        ):  # fmt: skip
            form.addRow(label, w)
        run = QPushButton("Güvenlik katsayısını hesapla")
        run.clicked.connect(self.run)
        box.addWidget(run)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.out.setFont(font)
        box.addWidget(self.out)

    def run(self) -> None:
        args = argparse.Namespace(
            gt_command="planar", height=self.h.value(), face=self.face.value(),
            plane=self.plane.value(),
            crack_depth="critical" if self.critical.isChecked() else str(self.z.value()),
            unit_weight=self.gamma.value(), cohesion=self.c.value(), friction=self.phi.value(),
            water_fill=self.fill.value(), water_unit_weight=9.81, seismic=self.kh.value(),
            bolt=self.bolt.value(), bolt_plunge=self.plunge.value(),
            target_fs=self.target.value() or None,
        )  # fmt: skip
        try:
            buf = io.StringIO()
            cli_geotech.geotech_command(args, buf)
            self.out.setPlainText(buf.getvalue())
        except Exception as exc:
            QMessageBox.critical(self, "Düzlemsel kayma", str(exc))
