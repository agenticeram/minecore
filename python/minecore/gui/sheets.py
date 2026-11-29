"""Drawing sheet dialog: plan, single section or a section series at a true print scale."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from minecore import sheets as sh
from minecore import solids, strings, surfaces
from minecore.blockmodel import BlockModel
from minecore.drillholes import DrillholeDatabase
from minecore.gui.layout import fit_to_screen
from minecore.gui.resource import _row, _spin, block_models, numeric_interval_fields
from minecore.project import Project

VIEWS = ("Plan", "Kesit", "Kesit serisi (+ plan indeksi)")
AUTO = "Otomatik"


def _list(names: list[str]) -> QListWidget:
    box = QListWidget()
    box.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
    box.addItems(names)
    box.setMaximumHeight(70)
    return box


def _chosen(box: QListWidget) -> tuple[str, ...]:
    return tuple(i.text() for i in box.selectedItems())


class SheetDialog(QDialog):
    def __init__(
        self, project: Project, parent: QWidget, db: DrillholeDatabase | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Plan ve kesit paftası")
        fit_to_screen(self, 900, 720)
        self.project = project
        self.db = db
        if self.db is None:
            dbs = project.objects("drillhole_db")
            self.db = DrillholeDatabase(project, dbs[0].object_id) if dbs else None
        self.sheet_result: sh.SheetResult | None = None
        outer = QHBoxLayout(self)
        left, right = QVBoxLayout(), QVBoxLayout()
        outer.addLayout(left, 1)
        outer.addLayout(right, 1)
        left.addWidget(self._view_box())
        left.addWidget(self._layer_box())
        right.addWidget(self._page_box())
        right.addWidget(self._title_box())
        write = QPushButton("Paftayı yaz (PDF / PNG / SVG)...")
        write.clicked.connect(self._guard(self._write_chosen))
        right.addWidget(write)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        right.addWidget(self.summary)
        right.addStretch(1)
        self._view_changed()

    # -- boxes -------------------------------------------------------------------

    def _view_box(self) -> QGroupBox:
        box = QGroupBox("Görünüm")
        form = QFormLayout(box)
        self.view = QComboBox()
        self.view.addItems(list(VIEWS))
        self.view.currentIndexChanged.connect(self._view_changed)
        form.addRow("Pafta türü", self.view)
        self.use_z = QCheckBox("Bu kotta kes")
        self.z = _spin(0.0, -1e4, 1e4, 5.0, 2)
        form.addRow("Plan kotu Z (m)", _row(self.use_z, self.z))
        self.line_set = QComboBox()
        self.line_set.addItem("(koordinatla gir)")
        self.line_set.addItems(strings.string_names(self.project))
        form.addRow("Kesit hattı (çizgiden)", self.line_set)
        self.x0 = _spin(0.0, -1e8, 1e8, 10.0, 2)
        self.y0 = _spin(0.0, -1e8, 1e8, 10.0, 2)
        form.addRow("Başlangıç X / Y", _row(self.x0, self.y0))
        self.azimuth = _spin(90.0, -360.0, 360.0, 5.0, 2)
        self.length = _spin(500.0, 0.01, 1e6, 10.0, 2)
        form.addRow("Azimut (°) / uzunluk (m)", _row(self.azimuth, self.length))
        self.spacing = _spin(25.0, 0.01, 1e5, 5.0, 2)
        self.count = QSpinBox(minimum=1, maximum=1000, value=5)
        form.addRow("Seri aralığı (m) / adet", _row(self.spacing, self.count))
        self.index = QCheckBox("Planda kesit hatlarını (indeks) göster")
        form.addRow(self.index)
        self.prefix = QLineEdit("S")
        self.exaggeration = _spin(1.0, 0.1, 20.0, 0.5, 2)
        form.addRow("Ad öneki / düşey abartma", _row(self.prefix, self.exaggeration))
        note = QLabel(
            "Kesitte yatay eksen azimut yönündedir; bakış yönü azimut - 90°. Seri, "
            "bakış yönünde ilerler. Tüm sayfalar aynı ölçekte çizilir."
        )
        note.setWordWrap(True)
        form.addRow(note)
        return box

    def _layer_box(self) -> QGroupBox:
        box = QGroupBox("Katmanlar")
        form = QFormLayout(box)
        self.model = QComboBox()
        self.model.addItem("(yok)")
        self.model.addItems(block_models(self.project))
        self.model.currentIndexChanged.connect(self._model_changed)
        self.attribute = QComboBox()
        form.addRow("Blok modeli / öznitelik", _row(self.model, self.attribute))
        self.classes = QLineEdit()
        self.classes.setPlaceholderText("ör. 0.3 0.5 1 2 (boş = sürekli renk)")
        form.addRow("Renk sınıf sınırları", self.classes)
        self.drill = QComboBox()
        self.drill.addItem("(yok)")
        if self.db is not None:
            self.drill.addItems(numeric_interval_fields(self.db))
        self.holes = QCheckBox("Sondaj izleri")
        self.labels = QCheckBox("Kuyu adları")
        self.labels.setChecked(True)
        form.addRow("Örnek değeri", self.drill)
        form.addRow(_row(self.holes, self.labels))
        self.surfaces = _list(surfaces.surface_names(self.project))
        form.addRow("Yüzeyler", self.surfaces)
        self.contour = _spin(0.0, 0.0, 1000.0, 1.0, 2)
        self.contour.setToolTip("Planda yüzey konturu aralığı; 0 = yalnız sınır çizgisi.")
        form.addRow("Plan kontur aralığı (m)", self.contour)
        self.solids = _list(solids.solid_names(self.project))
        form.addRow("Katılar", self.solids)
        self.strings = _list(strings.string_names(self.project))
        form.addRow("Çizgiler", self.strings)
        self.slab = _spin(10.0, 0.01, 1e5, 5.0, 2)
        self.slab.setToolTip("Kesit/plan düzleminin iki yanında toplam kalınlık.")
        form.addRow("Dilim kalınlığı (m)", self.slab)
        self._model_changed()
        return box

    def _page_box(self) -> QGroupBox:
        box = QGroupBox("Sayfa")
        form = QFormLayout(box)
        self.paper = QComboBox()
        self.paper.addItems(list(sh.PAPER_MM))
        self.paper.setCurrentText("A3")
        self.portrait = QCheckBox("Dikey")
        form.addRow("Kağıt", _row(self.paper, self.portrait))
        self.scale = QComboBox()
        self.scale.setEditable(True)
        self.scale.addItems([AUTO, *(str(s) for s in sh.STANDARD_SCALES)])
        form.addRow("Ölçek 1:", self.scale)
        self.grid = _spin(0.0, 0.0, 1e5, 10.0, 2)
        self.grid.setToolTip("0 = kağıtta en az 20 mm aralıkla otomatik.")
        self.grid_style = QComboBox()
        self.grid_style.addItems(["Çizgi", "Artı (+)"])
        form.addRow("Izgara aralığı (m) / biçim", _row(self.grid, self.grid_style))
        return box

    def _title_box(self) -> QGroupBox:
        box = QGroupBox("Antet")
        form = QFormLayout(box)
        self.t_title = QLineEdit()
        self.t_company = QLineEdit()
        self.t_drawn = QLineEdit()
        self.t_checked = QLineEdit()
        self.t_sheet = QLineEdit()
        self.t_crs = QLineEdit()
        self.t_notes = QLineEdit()
        form.addRow("Pafta başlığı", self.t_title)
        form.addRow("Şirket", self.t_company)
        form.addRow("Çizen / kontrol", _row(self.t_drawn, self.t_checked))
        form.addRow("Pafta no", self.t_sheet)
        form.addRow("Koordinat sistemi", self.t_crs)
        form.addRow("Not", self.t_notes)
        return box

    # -- behaviour ---------------------------------------------------------------

    def _guard(self, slot: Callable[[], None]) -> Callable[[], None]:
        def run() -> None:
            try:
                slot()
            except Exception as exc:
                QMessageBox.critical(self, "Pafta", str(exc))

        return run

    def _view_changed(self) -> None:
        plan = self.view.currentIndex() == 0
        series = self.view.currentIndex() == 2
        self.exaggeration.setEnabled(not plan)
        self.index.setEnabled(plan)
        self.spacing.setEnabled(series or plan)
        self.count.setEnabled(series or plan)

    def _model_changed(self) -> None:
        self.attribute.clear()
        if self.model.currentIndex() > 0:
            m = BlockModel.open(self.project, self.model.currentText())
            self.attribute.addItems(list(m.attributes))

    def _line(self) -> sh.SectionLine:
        if self.line_set.currentIndex() > 0:
            items = strings.load_strings(self.project, self.line_set.currentText())
            if not items:
                raise RuntimeError("Seçilen çizgi kümesi boş.")
            pts = items[0].points
            return sh.SectionLine.through(pts[0], pts[-1], f"{self.prefix.text() or 'S'}-1")
        return sh.SectionLine(
            self.x0.value(), self.y0.value(), self.azimuth.value(), self.length.value(), "A"
        )

    def views(self) -> list[sh.View]:
        z = self.z.value() if self.use_z.isChecked() else None
        kind = self.view.currentIndex()
        if kind == 1:
            return [self._line()]
        if kind == 0 and not self.index.isChecked():
            return [sh.PlanView(z)]
        prefix = self.prefix.text().strip() or "S"
        lines = sh.section_series(self._line(), self.spacing.value(), self.count.value(), prefix)
        plan = sh.PlanView(z, tuple(lines))
        return [plan] if kind == 0 else [plan, *lines]

    def layers(self) -> sh.Layers:
        drill = None
        if self.drill.currentIndex() > 0:
            table, field = self.drill.currentText().split(" / ", 1)
            drill = (table, field)
        text = self.classes.text().replace(",", " ").replace(";", " ").split()
        return sh.Layers(
            model=self.model.currentText() if self.model.currentIndex() > 0 else None,
            attribute=self.attribute.currentText() or None,
            classes=tuple(float(t) for t in text),
            drill=drill,
            holes=self.holes.isChecked(),
            hole_labels=self.labels.isChecked(),
            surfaces=_chosen(self.surfaces),
            contour_interval=self.contour.value(),
            solids=_chosen(self.solids),
            strings=_chosen(self.strings),
            width=self.slab.value(),
        )

    def spec(self) -> sh.SheetSpec:
        scale_text = self.scale.currentText().strip().replace(".", "").replace("1:", "")
        scale = None if scale_text in ("", AUTO) else int(scale_text)
        return sh.SheetSpec(
            paper=self.paper.currentText(),
            portrait=self.portrait.isChecked(),
            scale=scale,
            grid=self.grid.value() or None,
            grid_style="lines" if self.grid_style.currentIndex() == 0 else "crosses",
            exaggeration=self.exaggeration.value(),
            title=sh.TitleBlock(
                company=self.t_company.text(),
                title=self.t_title.text(),
                drawn_by=self.t_drawn.text(),
                checked_by=self.t_checked.text(),
                sheet_no=self.t_sheet.text(),
                coordinate_system=self.t_crs.text(),
                notes=self.t_notes.text(),
            ),
        )

    def _write_chosen(self) -> None:
        self.write()

    def write(self, path: str | None = None) -> None:
        if path is None:
            path, _ = QFileDialog.getSaveFileName(
                self, "Paftayı kaydet", "pafta.pdf", "PDF (*.pdf);;PNG (*.png);;SVG (*.svg)"
            )
            if not path:
                return
        self.sheet_result = sh.draw_sheets(
            self.project, self.views(), self.layers(), self.spec(), Path(path), db=self.db
        )
        pages = self.sheet_result.pages
        lines = [
            f"{len(pages)} sayfa, ölçek 1:{pages[0].scale}"
            + (f" / kesitler 1:{pages[-1].scale}" if pages[-1].scale != pages[0].scale else "")
            + f", ızgara {pages[0].grid:g} m.",
            "Dosya: " + ", ".join(str(f) for f in self.sheet_result.files),
        ]
        notes = sorted({n for p in pages for n in p.notes})
        lines += [f"Not: {n}" for n in notes]
        self.summary.setText("\n".join(lines))
