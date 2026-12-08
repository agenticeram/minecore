"""Survey logbook and monthly survey report dialog (OC20).

Tab "Kayıt defteri": add an entry (date, kind, surveyor, instrument, CRS,
files, note) with an optional control check, and list the entries.
Tab "Aylık rapor": logbook, control checks, stockpile surveys of a month and
extra CSV tables to PDF. Both run ``minecore survey log|log-list|report``.
"""

from __future__ import annotations

import argparse
import io
from collections.abc import Callable

from PySide6.QtCore import QDate
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import (
    QComboBox,
    QDateEdit,
    QDialog,
    QFileDialog,
    QFormLayout,
    QLineEdit,
    QListWidget,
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
from minecore.project import Project
from minecore.survey import logbook as lb

KIND_LABELS = {
    "Topoğrafya": "topo",
    "Stok ölçümü": "stockpile",
    "Aplikasyon": "stake-out",
    "Poligon / nirengi kontrolü": "control",
    "Tarama": "scan",
    "Diğer": "other",
}


class SurveyLogDialog(QDialog):
    def __init__(self, project: Project, parent: QWidget, tab: str = "log") -> None:
        super().__init__(parent)
        self.project = project
        self.setWindowTitle("Ölçme kayıt defteri ve aylık ölçme raporu")
        fit_to_screen(self, 900, 720)
        box = QVBoxLayout(self)
        self.tabs = QTabWidget()
        box.addWidget(self.tabs)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.out.setFont(font)
        box.addWidget(self.out)
        self.tabs.addTab(self._log_tab(), "Kayıt defteri")
        self.tabs.addTab(self._report_tab(), "Aylık rapor")
        self.tabs.setCurrentIndex(0 if tab == "log" else 1)

    def _guard(self, slot: Callable[[], None]) -> Callable[[], None]:
        def run() -> None:
            try:
                slot()
            except Exception as exc:
                QMessageBox.critical(self, "Ölçme kayıt defteri", str(exc))

        return run

    def _call(self, fn: Callable[..., None], **kw: object) -> None:
        buf = io.StringIO()
        fn(self.project, argparse.Namespace(**kw), buf)
        self.out.setPlainText(buf.getvalue())

    def _browse(self, edit: QLineEdit, save: bool = False, filt: str = "") -> QWidget:
        def pick() -> None:
            if save:
                path, _ = QFileDialog.getSaveFileName(self, "Kaydet", "", filt)
            else:
                path, _ = QFileDialog.getOpenFileName(self, "Dosya seç", "", filt)
            if path:
                edit.setText(path)

        w = QWidget()
        b = QPushButton("...")
        b.clicked.connect(pick)
        lay = _row(edit, b)
        lay.setContentsMargins(0, 0, 0, 0)
        w.setLayout(lay)
        return w

    def _log_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        self.date = QDateEdit(QDate.currentDate())
        self.date.setDisplayFormat("yyyy-MM-dd")
        self.date.setCalendarPopup(True)
        self.kind = QComboBox()
        self.kind.addItems(list(KIND_LABELS))
        self.surveyor, self.instrument, self.crs = QLineEdit(), QLineEdit(), QLineEdit()
        self.files, self.note = QLineEdit(), QLineEdit()
        self.known, self.measured = QLineEdit(), QLineEdit()
        self.plan_tol = _spin(0.0, 0.0, 10.0, 0.005, 3)
        self.z_tol = _spin(0.0, 0.0, 10.0, 0.005, 3)
        form.addRow("Tarih", self.date)
        form.addRow("Ölçü türü", self.kind)
        form.addRow("Ölçen", self.surveyor)
        form.addRow("Alet", self.instrument)
        form.addRow("Koordinat sistemi", self.crs)
        form.addRow("Veri dosyaları (; ile)", self.files)
        form.addRow("Not", self.note)
        filt = "Nokta dosyası (*.csv *.txt *.gsi)"
        form.addRow("Kontrol: bilinen noktalar", self._browse(self.known, filt=filt))
        form.addRow("Kontrol: ölçülen noktalar", self._browse(self.measured, filt=filt))
        form.addRow("Kontrol plan toleransı, m", self.plan_tol)
        form.addRow("Kontrol kot toleransı, m", self.z_tol)
        add = QPushButton("Kayda ekle")
        add.clicked.connect(self._guard(self.add))
        form.addRow(add)
        self.list = QListWidget()
        form.addRow(self.list)
        self._refresh()
        return w

    def _refresh(self) -> None:
        self.list.clear()
        for e in lb.entries(self.project):
            ctl = (
                "" if e.control is None else (" kontrol UYGUN" if e.control.ok else " kontrol AŞIM")
            )
            self.list.addItem(f"{e.date}  {e.kind}  {e.surveyor}  {e.instrument}{ctl}  {e.note}")

    def add(self) -> None:
        with_control = bool(self.known.text() or self.measured.text())
        if with_control and (self.plan_tol.value() <= 0 or self.z_tol.value() <= 0):
            raise ValueError("Kontrol için plan ve kot toleranslarını girin.")
        self._call(
            cli_survey._log,
            date=self.date.date().toString("yyyy-MM-dd"),
            kind=KIND_LABELS[self.kind.currentText()],
            surveyor=self.surveyor.text().strip(),
            instrument=self.instrument.text().strip(),
            crs=self.crs.text().strip(),
            files=[f.strip() for f in self.files.text().split(";") if f.strip()],
            note=self.note.text().strip(),
            known=self.known.text() or None,
            measured=self.measured.text() or None,
            plan_tol=self.plan_tol.value() or None,
            z_tol=self.z_tol.value() or None,
        )
        self._refresh()

    def _report_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        self.month = QDateEdit(QDate.currentDate())
        self.month.setDisplayFormat("yyyy-MM")
        self.title = QLineEdit("Aylık ölçme raporu")
        self.tables: list[tuple[str, str]] = []
        self.table_list = QListWidget()
        add = QPushButton("CSV tablo ekle (ör. ay sonu kazı)...")
        add.clicked.connect(self._add_table)
        self.pdf = QLineEdit()
        form.addRow("Ay", self.month)
        form.addRow("Rapor başlığı", self.title)
        form.addRow(add)
        form.addRow(self.table_list)
        form.addRow("PDF", self._browse(self.pdf, save=True, filt="PDF (*.pdf)"))
        run = QPushButton("Raporu hazırla")
        run.clicked.connect(self._guard(self.report))
        form.addRow(run)
        return w

    def _add_table(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "CSV tablo", "", "CSV (*.csv)")
        if path:
            from pathlib import Path  # noqa: PLC0415

            self.tables.append((Path(path).stem, path))
            self.table_list.addItem(path)

    def report(self) -> None:
        self._call(
            cli_survey._report,
            month=self.month.date().toString("yyyy-MM"),
            title=self.title.text(),
            table=[list(t) for t in self.tables],
            pdf=self.pdf.text() or None,
            txt=None,
        )
