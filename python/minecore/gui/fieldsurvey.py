"""Field survey data and stake-out dialog (OC04, OC05).

Tab "Saha verisi": a coded point file (delimited or Leica GSI) and a code list
draw string sets and, optionally, a surface from spot heights and breaklines.
Tab "Aplikasyon": stake-out points along a design string set, and the check of
staked points against the design (offset, cut/fill) with the user's tolerances.
Both tabs run the same code as ``minecore survey field|stakeout|stake-check``.
"""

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
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from minecore import cli_survey, strings, surfaces
from minecore.gui.layout import fit_to_screen
from minecore.gui.resource import _row, _spin
from minecore.project import Project

POINT_FILTER = "Ölçü dosyası (*.csv *.txt *.dat *.gsi);;Tüm dosyalar (*)"
NONE = "(yok: dizinin kotu)"


class FieldSurveyDialog(QDialog):
    def __init__(self, project: Project, parent: QWidget, tab: str = "field") -> None:
        super().__init__(parent)
        self.project = project
        self.changed = False
        self.setWindowTitle("Saha ölçüsü: kodlu nokta, otomatik çizim, aplikasyon")
        fit_to_screen(self, 900, 700)
        self.tabs = QTabWidget()
        box = QVBoxLayout(self)
        box.addWidget(self.tabs)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.out.setFont(font)
        self.tabs.addTab(self._field_tab(), "Saha verisi")
        self.tabs.addTab(self._stake_tab(), "Aplikasyon")
        box.addWidget(self.out)
        self.tabs.setCurrentIndex(0 if tab == "field" else 1)

    def _guard(self, slot: Callable[[], None]) -> Callable[[], None]:
        def run() -> None:
            try:
                slot()
            except Exception as exc:
                QMessageBox.critical(self, "Saha ölçüsü", str(exc))

        return run

    def _file(self, edit: QLineEdit, filt: str) -> Callable[[], None]:
        def pick() -> None:
            path, _ = QFileDialog.getOpenFileName(self, "Dosya seç", "", filt)
            if path:
                edit.setText(path)

        return pick

    def _save_to(self, edit: QLineEdit, filt: str) -> Callable[[], None]:
        def pick() -> None:
            path, _ = QFileDialog.getSaveFileName(self, "Kaydet", "", filt)
            if path:
                edit.setText(path)

        return pick

    def _browse(self, edit: QLineEdit, filt: str, save: bool = False) -> QWidget:
        w = QWidget()
        b = QPushButton("...")
        b.clicked.connect(self._save_to(edit, filt) if save else self._file(edit, filt))
        lay = _row(edit, b)
        lay.setContentsMargins(0, 0, 0, 0)
        w.setLayout(lay)
        return w

    def _run(self, fn: Callable[..., None], **kw: object) -> None:
        buf = io.StringIO()
        fn(self.project, argparse.Namespace(**kw), buf)
        self.out.setPlainText(buf.getvalue())

    # -- field data -------------------------------------------------------------------

    def _field_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        self.f_file, self.f_codes = QLineEdit(), QLineEdit()
        self.f_columns = QLineEdit("name,y,x,z,code")
        self.f_set, self.f_surface = QLineEdit("saha_olcusu"), QLineEdit()
        self.f_start, self.f_end, self.f_close = QLineEdit("B"), QLineEdit("S"), QLineEdit("K")
        self.f_edge = _spin(0.0, 0.0, 1e5, 10.0)
        self.f_dxf = QLineEdit()
        form.addRow("Ölçü dosyası (CSV/TXT/GSI)", self._browse(self.f_file, POINT_FILTER))
        form.addRow(
            "Kod listesi (kod;katman;tür;yüzey)",
            self._browse(self.f_codes, "Kod listesi (*.csv *.txt)"),
        )
        form.addRow("Sütun sırası", self.f_columns)
        form.addRow("Dizi seti adı", self.f_set)
        form.addRow(
            "Kontrol sözcükleri: başla / bitir / kapat",
            _row(self.f_start, self.f_end, self.f_close),
        )
        form.addRow("Yüzey adı (boşsa yüzey yok)", self.f_surface)
        form.addRow("En uzun üçgen kenarı, m (0: sınırsız)", self.f_edge)
        form.addRow("DXF çıktısı (isteğe bağlı)", self._browse(self.f_dxf, "DXF (*.dxf)", True))
        run = QPushButton("İçe al ve çiz")
        run.clicked.connect(self._guard(self.import_field))
        form.addRow(run)
        return w

    def import_field(self) -> None:
        if not self.f_file.text() or not self.f_codes.text():
            raise ValueError("Ölçü dosyasını ve kod listesini seçin.")
        self._run(
            cli_survey._field,
            file=self.f_file.text(),
            codes=self.f_codes.text(),
            columns=self.f_columns.text(),
            set_name=self.f_set.text().strip(),
            start_word=self.f_start.text(),
            end_word=self.f_end.text(),
            close_word=self.f_close.text(),
            surface=self.f_surface.text().strip() or None,
            max_edge=self.f_edge.value() or None,
            dxf=self.f_dxf.text() or None,
        )
        self.changed = True
        self._refresh_lists()

    # -- stake-out ----------------------------------------------------------------------

    def _stake_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        self.s_strings, self.s_surface = QComboBox(), QComboBox()
        self._refresh_lists()
        self.s_interval = _spin(0.0, 0.0, 1e4, 5.0)
        self.s_offsets = QLineEdit("0")
        self.s_prefix = QLineEdit("A")
        self.s_csv, self.s_dxf = QLineEdit(), QLineEdit()
        self.c_file = QLineEdit()
        self.c_columns = QLineEdit("name,y,x,z,code")
        self.c_plan = _spin(0.0, 0.0, 100.0, 0.01, 3)
        self.c_z = _spin(0.0, 0.0, 100.0, 0.01, 3)
        self.c_csv = QLineEdit()
        form.addRow("Tasarım dizi seti", self.s_strings)
        form.addRow("Tasarım yüzeyi (kot için)", self.s_surface)
        form.addRow("Aralık, m", self.s_interval)
        form.addRow("Paralel ötelemeler, m (+ sol; virgülle)", self.s_offsets)
        form.addRow("Nokta adı ön eki", self.s_prefix)
        form.addRow("CSV", self._browse(self.s_csv, "CSV (*.csv)", True))
        form.addRow("DXF", self._browse(self.s_dxf, "DXF (*.dxf)", True))
        b = QPushButton("Aplikasyon noktalarını üret")
        b.clicked.connect(self._guard(self.stakeout))
        form.addRow(b)
        form.addRow("Ölçülen (aplike edilen) noktalar", self._browse(self.c_file, POINT_FILTER))
        form.addRow("Sütun sırası", self.c_columns)
        form.addRow("Plan toleransı, m", self.c_plan)
        form.addRow("Kot toleransı, m", self.c_z)
        form.addRow("Kontrol CSV", self._browse(self.c_csv, "CSV (*.csv)", True))
        c = QPushButton("Tasarıma göre kontrol et")
        c.clicked.connect(self._guard(self.stake_check))
        form.addRow(c)
        return w

    def _refresh_lists(self) -> None:
        if not hasattr(self, "s_strings"):
            return
        cur = self.s_strings.currentText()
        self.s_strings.clear()
        self.s_strings.addItems(strings.string_names(self.project))
        self.s_strings.setCurrentText(cur)
        cur = self.s_surface.currentText()
        self.s_surface.clear()
        self.s_surface.addItems([NONE, *surfaces.surface_names(self.project)])
        self.s_surface.setCurrentText(cur or NONE)

    def _design(self) -> tuple[str, str | None]:
        name = self.s_strings.currentText()
        if not name:
            raise ValueError("Projede tasarım dizi seti yok.")
        surf = self.s_surface.currentText()
        return name, None if surf in ("", NONE) else surf

    def stakeout(self) -> None:
        name, surf = self._design()
        if self.s_interval.value() <= 0:
            raise ValueError("Aplikasyon aralığını girin.")
        offsets = [
            float(v) for v in self.s_offsets.text().replace(";", ",").split(",") if v.strip()
        ]
        self._run(
            cli_survey._stakeout,
            strings=name,
            surface=surf,
            interval=self.s_interval.value(),
            offset=offsets,
            prefix=self.s_prefix.text() or "A",
            csv=self.s_csv.text() or None,
            dxf=self.s_dxf.text() or None,
        )

    def stake_check(self) -> None:
        name, surf = self._design()
        if not self.c_file.text():
            raise ValueError("Ölçülen nokta dosyasını seçin.")
        if self.c_plan.value() <= 0 or self.c_z.value() <= 0:
            raise ValueError("Plan ve kot toleranslarını girin (şartnamedeki değerler).")
        self._run(
            cli_survey._stake_check,
            file=self.c_file.text(),
            strings=name,
            surface=surf,
            columns=self.c_columns.text(),
            plan_tol=self.c_plan.value(),
            z_tol=self.c_z.value(),
            csv=self.c_csv.text() or None,
        )
