"""Survey computations dialog: traverse and least-squares network adjustment
(OC02, OC03). The observation text is edited in the dialog, read from or
saved to a file; results go to the report box, CSV and DXF."""

from __future__ import annotations

import argparse
import io
import tempfile
from collections.abc import Callable
from pathlib import Path

from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from minecore import cli_survey
from minecore.gui.layout import fit_to_screen
from minecore.gui.resource import _row, _spin

TRAVERSE_HELP = """# Poligon: her satır bir kayıt (boşluk, ; veya , ile)
# BACK  ad Y X     başlangıçta bakılan bilinen nokta
# START ad Y X     başlangıç noktası (bilinen)
# END   ad Y X     bitiş noktası (bilinen; kapalı poligonda START ile aynı)
# FORE  ad Y X     bitişte bakılan bilinen nokta
# ANGLE nokta açı  saat yönünde kırılma açısı (geriden ileriye), sırayla
# DIST  a b metre  yatay kenar
"""
NETWORK_HELP = """# Ağ dengelemesi: her satır bir kayıt
# KNOWN  ad Y X               sabit nokta
# APPROX ad Y X               yaklaşık koordinat (gerekirse)
# DIR    durulan bakılan değer [sigma cc/"]   doğrultu
# DIST   durulan bakılan metre [sigma mm]      yatay kenar
# AZI    durulan bakılan değer [sigma]         semt
"""


def _mono(edit: QPlainTextEdit) -> None:
    font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    font.setStyleHint(QFont.StyleHint.Monospace)
    edit.setFont(font)


class SurveyCalcDialog(QDialog):
    def __init__(self, parent: QWidget, tab: str = "adjust") -> None:
        super().__init__(parent)
        self.setWindowTitle("Ölçme hesapları: poligon ve en küçük kareler ağ dengelemesi")
        fit_to_screen(self, 1000, 720)
        self.tabs = QTabWidget()
        QVBoxLayout(self).addWidget(self.tabs)
        self.t_text, self.t_out = QPlainTextEdit(TRAVERSE_HELP), QPlainTextEdit()
        self.n_text, self.n_out = QPlainTextEdit(NETWORK_HELP), QPlainTextEdit()
        for e in (self.t_text, self.t_out, self.n_text, self.n_out):
            _mono(e)
        self.t_out.setReadOnly(True)
        self.n_out.setReadOnly(True)
        self.tabs.addTab(self._traverse_tab(), "Poligon")
        self.tabs.addTab(self._network_tab(), "Ağ dengelemesi")
        self.tabs.setCurrentIndex(0 if tab == "traverse" else 1)

    def _guard(self, slot: Callable[[], None]) -> Callable[[], None]:
        def run() -> None:
            try:
                slot()
            except Exception as exc:
                QMessageBox.critical(self, "Ölçme hesapları", str(exc))

        return run

    def _file_buttons(self, edit: QPlainTextEdit) -> list[QPushButton]:
        load = QPushButton("Dosyadan oku...")
        save = QPushButton("Dosyaya kaydet...")

        def do_load() -> None:
            path, _ = QFileDialog.getOpenFileName(self, "Ölçü dosyası", "", "Metin (*.txt *.csv)")
            if path:
                edit.setPlainText(Path(path).read_text(encoding="utf-8-sig", errors="replace"))

        def do_save() -> None:
            path, _ = QFileDialog.getSaveFileName(self, "Ölçü dosyası", "", "Metin (*.txt)")
            if path:
                Path(path).write_text(edit.toPlainText(), encoding="utf-8")

        load.clicked.connect(self._guard(do_load))
        save.clicked.connect(self._guard(do_save))
        return [load, save]

    @staticmethod
    def _unit_box() -> QComboBox:
        box = QComboBox()
        box.addItem("Grad (gon), doğruluk cc", "gon")
        box.addItem("Derece, doğruluk saniye", "deg")
        return box

    def _traverse_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        form = QFormLayout()
        lay.addLayout(form)
        self.t_unit = self._unit_box()
        self.t_rule = QComboBox()
        self.t_rule.addItem("Kenar uzunluğuyla orantılı (Bowditch)", "compass")
        self.t_rule.addItem("Koordinat farklarıyla orantılı (transit)", "transit")
        form.addRow("Açı birimi", self.t_unit)
        form.addRow("Kapanma dağıtımı", self.t_rule)
        lay.addWidget(self.t_text, 2)
        run = QPushButton("Poligonu hesapla")
        run.clicked.connect(self._guard(self.run_traverse))
        csv = QPushButton("Koordinatları CSV yaz...")
        csv.clicked.connect(self._guard(lambda: self.run_traverse(ask_csv=True)))
        lay.addLayout(_row(*self._file_buttons(self.t_text), run, csv))
        lay.addWidget(self.t_out, 2)
        return w

    def _network_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        form = QFormLayout()
        lay.addLayout(form)
        self.n_unit = self._unit_box()
        self.n_dir = _spin(10.0, 0.01, 1000.0, 1.0, 2)
        self.n_dist = _spin(3.0, 0.01, 1000.0, 0.5, 2)
        self.n_ppm = _spin(2.0, 0.0, 100.0, 0.5, 2)
        self.n_alpha = _spin(0.05, 0.0001, 0.5, 0.01, 4)
        self.n_alpha_w = _spin(0.001, 0.00001, 0.5, 0.001, 5)
        self.n_scale = _spin(1000.0, 1.0, 1e6, 100.0, 0)
        form.addRow("Açı birimi", self.n_unit)
        form.addRow('Doğrultu doğruluğu (cc veya ")', self.n_dir)
        form.addRow("Kenar doğruluğu (mm + ppm)", _row(self.n_dist, self.n_ppm))
        form.addRow("Anlamlılık: global test / w-testi", _row(self.n_alpha, self.n_alpha_w))
        form.addRow("DXF elips büyütme katsayısı", self.n_scale)
        lay.addWidget(self.n_text, 2)
        run = QPushButton("Dengele")
        run.clicked.connect(self._guard(self.run_adjust))
        out = QPushButton("Sonuç CSV + DXF (elipsler) yaz...")
        out.clicked.connect(self._guard(lambda: self.run_adjust(ask_files=True)))
        lay.addLayout(_row(*self._file_buttons(self.n_text), run, out))
        lay.addWidget(QLabel("Şüpheli ölçüler raporda '<-- suspect' ile işaretlenir."))
        lay.addWidget(self.n_out, 2)
        return w

    def _input_file(self, text: str) -> Path:
        tmp = Path(tempfile.mkdtemp(prefix="minecore_olcme_")) / "olcu.txt"
        tmp.write_text(text, encoding="utf-8")
        return tmp

    def run_traverse(self, ask_csv: bool = False) -> None:
        csv = None
        if ask_csv:
            csv, _ = QFileDialog.getSaveFileName(self, "Koordinatlar", "", "CSV (*.csv)")
            if not csv:
                return
        args = argparse.Namespace(
            file=str(self._input_file(self.t_text.toPlainText())),
            unit=self.t_unit.currentData(),
            rule=self.t_rule.currentData(),
            csv=csv,
        )
        out = io.StringIO()
        cli_survey._traverse(args, out)
        self.t_out.setPlainText(out.getvalue())

    def run_adjust(self, ask_files: bool = False) -> None:
        csv = dxf = None
        if ask_files:
            csv, _ = QFileDialog.getSaveFileName(self, "Sonuç", "", "CSV (*.csv)")
            if not csv:
                return
            dxf = str(Path(csv).with_suffix(".dxf"))
        args = argparse.Namespace(
            file=str(self._input_file(self.n_text.toPlainText())),
            unit=self.n_unit.currentData(),
            dir_sigma=self.n_dir.value(),
            dist_sigma=self.n_dist.value(),
            ppm=self.n_ppm.value(),
            alpha=self.n_alpha.value(),
            alpha_w=self.n_alpha_w.value(),
            csv=csv,
            dxf=dxf,
            ellipse_scale=self.n_scale.value(),
        )
        out = io.StringIO()
        cli_survey._adjust(args, out)
        self.n_out.setPlainText(out.getvalue() + (f"\n{csv}\n{dxf}\n" if csv else ""))
