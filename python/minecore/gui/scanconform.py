"""Underground scan conformance dialog (OC16).

Tab "Galeri taraması": scan point cloud against the design drive profile
along a centreline; section table of over/underbreak and volumes.
Tab "Pano taraması": design stope solid against the scanned void (CMS):
overbreak, underbreak, dilution, ore loss and ELOS by wall.
Both run ``minecore survey drive-scan|stope-scan``.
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
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from minecore import cli_survey, pointcloud, solids, strings
from minecore.gui.layout import fit_to_screen
from minecore.gui.resource import _spin
from minecore.project import Project


class ScanConformDialog(QDialog):
    def __init__(self, project: Project, parent: QWidget, tab: str = "drive") -> None:
        super().__init__(parent)
        self.project = project
        self.changed = False
        self.setWindowTitle("Yeraltı tarama: galeri profili, aşırı kazı, pano dilüsyonu")
        fit_to_screen(self, 900, 720)
        self.tabs = QTabWidget()
        box = QVBoxLayout(self)
        box.addWidget(self.tabs)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.out.setFont(font)
        self.tabs.addTab(self._drive_tab(), "Galeri taraması")
        self.tabs.addTab(self._stope_tab(), "Pano taraması")
        box.addWidget(self.out)
        self.tabs.setCurrentIndex(0 if tab == "drive" else 1)

    def _guard(self, slot: Callable[[], None]) -> Callable[[], None]:
        def run() -> None:
            try:
                slot()
            except Exception as exc:
                QMessageBox.critical(self, "Yeraltı tarama", str(exc))

        return run

    def _run(self, fn: Callable[..., None], **kw: object) -> None:
        buf = io.StringIO()
        fn(self.project, argparse.Namespace(**kw), buf)
        self.out.setPlainText(buf.getvalue())

    def _save_path(self, edit: QLineEdit) -> Callable[[], None]:
        def pick() -> None:
            path, _ = QFileDialog.getSaveFileName(self, "CSV", "", "CSV (*.csv)")
            if path:
                edit.setText(path)

        return pick

    def _drive_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        self.d_cloud, self.d_line = QComboBox(), QComboBox()
        self.d_cloud.addItems(pointcloud.cloud_names(self.project))
        self.d_line.addItems(strings.string_names(self.project))
        self.d_width = _spin(0.0, 0.0, 50.0, 0.1)
        self.d_wall = _spin(0.0, 0.0, 50.0, 0.1)
        self.d_rise = _spin(0.0, 0.0, 25.0, 0.1)
        self.d_profile = QLineEdit()
        self.d_interval = _spin(0.0, 0.0, 1000.0, 1.0)
        self.d_slice = _spin(0.0, 0.0, 20.0, 0.1)
        self.d_search = _spin(0.0, 0.0, 20.0, 0.1)
        self.d_bin = _spin(2.0, 0.5, 30.0, 0.5, 1)
        self.d_floor = QCheckBox("Tabanı da hesaba kat (pasa yoksa)")
        self.d_save = QLineEdit("tarama_profilleri")
        self.d_csv = QLineEdit()
        pick = QPushButton("CSV...")
        pick.clicked.connect(self._save_path(self.d_csv))
        form.addRow("Tarama nokta bulutu", self.d_cloud)
        form.addRow("Taban ekseni (dizi seti)", self.d_line)
        form.addRow("Tasarım genişliği, m", self.d_width)
        form.addRow("Yan duvar yüksekliği, m", self.d_wall)
        form.addRow("Kemer yüksekliği, m (0: düz tavan)", self.d_rise)
        form.addRow("Özel profil dosyası u,v (isteğe bağlı)", self.d_profile)
        form.addRow("Kesit aralığı, m", self.d_interval)
        form.addRow("Kesit dilim kalınlığı, m", self.d_slice)
        form.addRow("Tasarımdan en çok uzaklık, m", self.d_search)
        form.addRow("Açı aralığı, derece", self.d_bin)
        form.addRow(self.d_floor)
        form.addRow("Profilleri dizi seti olarak kaydet", self.d_save)
        form.addRow(pick, self.d_csv)
        run = QPushButton("Galeri taramasını karşılaştır")
        run.clicked.connect(self._guard(self.drive))
        form.addRow(run)
        return w

    def drive(self) -> None:
        if not self.d_cloud.currentText() or not self.d_line.currentText():
            raise ValueError("Projede nokta bulutu ve eksen dizisi olmalı.")
        for box, what in (
            (self.d_interval, "kesit aralığını"),
            (self.d_slice, "dilim kalınlığını"),
            (self.d_search, "en çok uzaklığı"),
        ):
            if box.value() <= 0:
                raise ValueError(f"Lütfen {what} girin.")
        self._run(
            cli_survey._drive_scan,
            cloud=self.d_cloud.currentText(),
            centreline=self.d_line.currentText(),
            width=self.d_width.value() or None,
            wall=self.d_wall.value() or None,
            rise=self.d_rise.value(),
            profile=self.d_profile.text() or None,
            interval=self.d_interval.value(),
            slice=self.d_slice.value(),
            search=self.d_search.value(),
            bin=self.d_bin.value(),
            floor=self.d_floor.isChecked(),
            csv=self.d_csv.text() or None,
            save=self.d_save.text().strip() or None,
            dxf=None,
        )
        self.changed = bool(self.d_save.text().strip())

    def _stope_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        names = solids.solid_names(self.project)
        self.s_design, self.s_scan = QComboBox(), QComboBox()
        self.s_design.addItems(names)
        self.s_scan.addItems(names)
        self.s_hw = _spin(0.0, 0.0, 360.0, 5.0, 1)
        self.s_cell = _spin(0.25, 0.05, 5.0, 0.05)
        self.s_density = _spin(0.0, 0.0, 10.0, 0.1)
        self.s_csv = QLineEdit()
        pick = QPushButton("CSV...")
        pick.clicked.connect(self._save_path(self.s_csv))
        form.addRow("Tasarım pano katısı", self.s_design)
        form.addRow("Tarama (CMS) katısı", self.s_scan)
        form.addRow("Tavan taşı eğim yönü, derece", self.s_hw)
        form.addRow("Örnekleme hücresi, m", self.s_cell)
        form.addRow("Yoğunluk, t/m3 (0: ton yok)", self.s_density)
        form.addRow(pick, self.s_csv)
        run = QPushButton("Pano mutabakatı")
        run.clicked.connect(self._guard(self.stope))
        form.addRow(run)
        return w

    def stope(self) -> None:
        if self.s_design.currentText() == self.s_scan.currentText():
            raise ValueError("Tasarım ve tarama katısı farklı olmalı.")
        self._run(
            cli_survey._stope_scan,
            design=self.s_design.currentText(),
            scan=self.s_scan.currentText(),
            hw_dip_dir=self.s_hw.value(),
            cell=self.s_cell.value(),
            density=self.s_density.value() or None,
            tolerance=0.001,
            csv=self.s_csv.text() or None,
        )
