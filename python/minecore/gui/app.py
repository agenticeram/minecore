"""MineCore workbench: the first desktop window (Turkish UI).

Scope: create/open a project, import drillhole files, review the validation
report, view holes in 3D coloured by a field, composite and export; define a
block model, model variograms, estimate grades (NN, IDW, OK), view blocks in
3D above a cut-off and report grade-tonnage. Every action calls the same public API as scripts do.
"""

from __future__ import annotations

import contextlib
import csv
import io
import math
import sys
import traceback
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QColor, QIcon
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from minecore import __version__, cli, solids, strings, surfaces
from minecore import pointcloud as pc
from minecore import viewtools as vt
from minecore.blockmodel import BlockModel, Grid
from minecore.blockmodel.csvexport import export_block_model_csv
from minecore.blockmodel.workflow import load_variograms
from minecore.drillholes import (
    DrillholeDatabase,
    FieldType,
    Role,
    Severity,
    ValidationReport,
    validate,
)
from minecore.drillholes.importer import (
    ImportOptions,
    import_folder,
    import_table,
    import_workbook,
)
from minecore.drillholes.workflow import composite_table, hole_geometry, save_composites
from minecore.gui import command_line, view3d
from minecore.gui.issues_tr import rows as issue_rows
from minecore.gui.layout import fit_to_screen
from minecore.gui.resource import (
    BlockModelDialog,
    EstimationDialog,
    GradeTonnageDialog,
    ValidationDialog,
    VariogramDialog,
    block_models,
)
from minecore.io.dxf import read_dxf, write_dxf
from minecore.pitopt.design import export_pit
from minecore.project import Project, ProjectLockedError
from minecore.script import ScriptError, split_words

SAMPLE_DIR = Path(__file__).resolve().parent / "sample"
ICON_PATH = Path(__file__).resolve().parent / "assets" / "minecore.png"


def new_project_path(folder: Path, name: str) -> Path:
    """Package path for a new project called ``name`` in ``folder`` (Windows-safe file name)."""
    stem = "".join("_" if c in '<>:"/\\|?*' or ord(c) < 32 else c for c in name.strip())
    stem = stem.rstrip(". ") or "Proje"
    if stem.lower().endswith(".mcproj"):
        stem = stem[: -len(".mcproj")] or "Proje"
    return folder / f"{stem}.mcproj"


def free_name(prefix: str, taken: set[str]) -> str:
    """First of ``prefix_1``, ``prefix_2``, ... that is not in ``taken``."""
    index = 1
    while f"{prefix}_{index}" in taken:
        index += 1
    return f"{prefix}_{index}"


def find_projects(folder: Path) -> list[Path]:
    """Projects meant by a chosen folder: the package itself, one it is inside, or its children."""
    for candidate in (folder, *folder.parents):
        if candidate.suffix.lower() == ".mcproj" and candidate.is_dir():
            return [candidate]
    return sorted(p for p in folder.glob("*.mcproj") if p.is_dir())


ROLE_TR = {
    Role.COLLAR: "Kuyu ağzı",
    Role.SURVEY: "Sapma",
    Role.INTERVAL: "Aralık",
    Role.POINT: "Nokta",
}
SEVERITY_TR = {Severity.ERROR: "Hata", Severity.WARNING: "Uyarı", Severity.INFO: "Bilgi"}
SEVERITY_COLOR = {Severity.ERROR: "#c62828", Severity.WARNING: "#ef6c00", Severity.INFO: "#1565c0"}


def _viewer(parent: QWidget) -> Any:
    """The 3D view, or a placeholder when no OpenGL is available."""
    try:
        from pyvistaqt import QtInteractor  # noqa: PLC0415

        view: Any = QtInteractor(parent)
        view.set_background("#1e1e24", top="#3a3f4b")
        view.add_axes()
        return view
    except Exception:  # pragma: no cover - depends on the graphics driver
        label = QLabel("3B görünüm başlatılamadı (OpenGL yok).")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        return label


SECTION_AXES = (
    ("Yok (3B)", -1),
    ("Kuzey-güney kesiti (X sabit)", 0),
    ("Doğu-batı kesiti (Y sabit)", 1),
    ("Plan (Z sabit)", 2),
)


def block_mesh(grid: Grid, origin: Any) -> Any:
    """VTK cells of a block model (i fastest, then j, then k), shifted by ``origin``.

    A rotated model (ADR-0009) becomes a structured grid with the same cells
    in the same order, every node turned about the model origin.
    """
    import pyvista as pv  # noqa: PLC0415

    if not grid.rotated:
        return pv.ImageData(
            dimensions=np.array(grid.count) + 1,
            spacing=grid.size,
            origin=np.asarray(grid.origin) - origin,
        )
    mesh = pv.ImageData(dimensions=np.array(grid.count) + 1, spacing=grid.size)
    turned = mesh.cast_to_structured_grid()
    turned.points = grid.to_world(np.asarray(turned.points)) - np.asarray(origin)
    return turned


LABEL_COLOURS = {
    "hole": "white",
    "depth": "#b0bec5",
    "interval": "#ffeb3b",
    "string": "#fff59d",
    "object": "#80cbc4",
    "block": "#ffffff",
}


def in_slab(points: Any, axis: int, centre: float, width: float) -> Any:
    """Points whose coordinate on ``axis`` lies within ``width / 2`` of ``centre``."""
    return np.abs(np.asarray(points, float)[:, axis] - centre) <= 0.5 * width


CLOUD_DRAW_LIMIT = 1_000_000


class CompositeDialog(QDialog):
    def __init__(self, db: DrillholeDatabase, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Kompozit")
        self.db = db
        form = QFormLayout(self)
        self.table = QComboBox()
        for info in db.tables_with_role(Role.INTERVAL):
            if any(f.type is FieldType.NUMERIC for f in info.fields):
                self.table.addItem(info.name)
        self.fields = QListWidget()
        self.fields.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        self.domain = QComboBox()
        self.length = QDoubleSpinBox(minimum=0.1, maximum=1000.0, value=2.0, suffix=" m")
        self.coverage = QDoubleSpinBox(minimum=0.0, maximum=1.0, value=0.5, singleStep=0.05)
        self.bdl = QDoubleSpinBox(minimum=0.0, maximum=1.0, value=0.5, singleStep=0.05)
        form.addRow("Tablo", self.table)
        form.addRow("Alanlar", self.fields)
        form.addRow("Domen alanı", self.domain)
        form.addRow("Kompozit boyu", self.length)
        form.addRow("En az kapsama", self.coverage)
        form.addRow("Tespit sınırı altı çarpanı", self.bdl)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.table.currentTextChanged.connect(self._fill)
        self._fill(self.table.currentText())

    def _fill(self, name: str) -> None:
        self.fields.clear()
        self.domain.clear()
        self.domain.addItem("(yok)")
        if not name:
            return
        for spec in self.db.table_info(name).fields:
            if spec.type is FieldType.NUMERIC:
                item = QListWidgetItem(spec.name)
                self.fields.addItem(item)
                item.setSelected(True)
            else:
                self.domain.addItem(spec.name)

    def values(self) -> dict[str, Any]:
        domain = self.domain.currentText()
        return {
            "table": self.table.currentText(),
            "fields": [i.text() for i in self.fields.selectedItems()],
            "length": self.length.value(),
            "domain_field": None if domain == "(yok)" else domain,
            "min_coverage": self.coverage.value(),
            "below_detection_factor": self.bdl.value(),
        }


class MainWindow(QMainWindow):
    def __init__(self) -> None:  # noqa: PLR0915 - builds the whole window
        super().__init__()
        self.project: Project | None = None
        self.db: DrillholeDatabase | None = None
        self.report: ValidationReport | None = None
        self.setWindowTitle(f"MineCore {__version__}")
        fit_to_screen(self, 1400, 900)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Proje", "Satır"])
        self.tree.setColumnWidth(0, 210)
        self.tree.itemDoubleClicked.connect(self._show_table_item)
        dock = QDockWidget("Gezgin", self)
        dock.setWidget(self.tree)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)

        self.tabs = QTabWidget()
        view_page = QWidget()
        layout = QVBoxLayout(view_page)
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Renk:"))
        self.color_by = QComboBox()
        self.color_by.setMinimumWidth(260)
        self.color_by.currentIndexChanged.connect(self.redraw)
        bar.addWidget(self.color_by)
        bar.addSpacing(20)
        bar.addWidget(QLabel("Blok:"))
        self.block_by = QComboBox()
        self.block_by.setMinimumWidth(260)
        self.block_by.currentIndexChanged.connect(self.redraw)
        bar.addWidget(self.block_by)
        bar.addWidget(QLabel("Sınır tenör ≥"))
        self.block_cutoff = QDoubleSpinBox(minimum=-1e9, maximum=1e9, value=0.0, decimals=3)
        self.block_cutoff.setKeyboardTracking(False)
        self.block_cutoff.valueChanged.connect(self.redraw)
        bar.addWidget(self.block_cutoff)
        bar.addStretch(1)
        layout.addLayout(bar)
        layout.addLayout(self._section_bar())
        self.clip_bar = view3d.ClipBar()
        self.clip_bar.changed.connect(self.redraw)
        self.clip_bar.fit_requested.connect(lambda: self._guard(self.fit_clip_box))
        self.clip_bar.report_requested.connect(lambda: self._guard(self.clip_report))
        self.clip_bar.handles_toggled.connect(lambda on: self._guard(lambda: self._handles(on)))
        layout.addWidget(self.clip_bar)
        self.view = _viewer(view_page)
        layout.addWidget(self.view, 1)
        self._origin = np.zeros(3)
        self.hidden: set[tuple[str, str]] = set()
        self.label_options: vt.LabelOptions | None = None
        self._scene_cache: tuple[Any, vt.Scene] | None = None
        self._shown_blocks: Any = None
        if hasattr(self.view, "track_click_position"):
            self.view.track_click_position(self._picked, side="left", double=True)
        self.tabs.addTab(view_page, "3B Görünüm")
        self.issues = QTableWidget(0, 6)
        self.issues.setHorizontalHeaderLabels(["Önem", "Kod", "Tablo", "Kuyu", "Satır", "Açıklama"])
        self.issues.horizontalHeader().setStretchLastSection(True)
        self.issues.setSortingEnabled(True)
        self.tabs.addTab(self.issues, "Doğrulama Raporu")
        self.data = QTableWidget()
        self.tabs.addTab(self.data, "Tablo")
        self.setCentralWidget(self.tabs)
        self._command_dock()
        self._selection_dock()
        self._menus()
        self.statusBar().showMessage("Bir proje oluşturun veya açın.")

    def _command_dock(self) -> None:
        self.shared = False  # project open read-only between actions (external commands)
        self._stamp: tuple[int, int] | None = None
        self._watch = QTimer(self)
        self._watch.setInterval(1500)
        self._watch.timeout.connect(self._check_external_change)
        self.aliases = command_line.workbench_aliases(self)
        self.command = command_line.CommandLine(
            self.aliases.names() + list(command_line.BUILTIN_WORDS), self
        )
        self.command.submitted.connect(self.run_command)
        self.command_dock = QDockWidget("Komut satırı", self)
        self.command_dock.setObjectName("command_line")
        self.command_dock.setWidget(self.command)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.command_dock)
        self.resizeDocks([self.command_dock], [170], Qt.Orientation.Vertical)
        self.command.write("MineCore komut satırı. Komut listesi için YARDIM yazın.")

    def _selection_dock(self) -> None:
        self.selection = view3d.SelectionPanel()
        self.selection.hide_requested.connect(self.hide_object)
        self.selection.show_all_requested.connect(self.show_all_objects)
        self.selection.centre_box_requested.connect(self._centre_box_on_pick)
        self.selection_dock = QDockWidget("Seçim (nesne bilgisi)", self)
        self.selection_dock.setObjectName("selection")
        self.selection_dock.setWidget(self.selection)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.selection_dock)
        self.selection_dock.hide()

    def _section_bar(self) -> QHBoxLayout:
        sec = QHBoxLayout()
        sec.addWidget(QLabel("Kesit:"))
        self.section_axis = QComboBox()
        for text, axis in SECTION_AXES:
            self.section_axis.addItem(text, axis)
        self.section_axis.currentIndexChanged.connect(self._section_axis_changed)
        sec.addWidget(self.section_axis)
        sec.addWidget(QLabel("Konum:"))
        self.section_at = QDoubleSpinBox(minimum=-1e8, maximum=1e8, value=0.0, decimals=2)
        self.section_at.setKeyboardTracking(False)
        self.section_at.valueChanged.connect(self.redraw)
        sec.addWidget(self.section_at)
        sec.addWidget(QLabel("Kalınlık (m):"))
        self.section_width = QDoubleSpinBox(minimum=0.1, maximum=1e5, value=20.0, decimals=1)
        self.section_width.setKeyboardTracking(False)
        self.section_width.valueChanged.connect(self.redraw)
        sec.addWidget(self.section_width)
        step_back = QPushButton("◀")
        step_back.clicked.connect(lambda: self._step_section(-1))
        step_fwd = QPushButton("▶")
        step_fwd.clicked.connect(lambda: self._step_section(1))
        sec.addWidget(step_back)
        sec.addWidget(step_fwd)
        print_btn = QPushButton("Kesiti yazdır (PDF/PNG)...")
        print_btn.clicked.connect(lambda: self._guard(self.print_section))
        sec.addWidget(print_btn)
        sheet_btn = QPushButton("Ölçekli pafta...")
        sheet_btn.setToolTip("Antetli, ölçekli plan / kesit / kesit serisi paftası")
        sheet_btn.clicked.connect(lambda: self._guard(self.drawing_sheet))
        sec.addWidget(sheet_btn)
        sec.addStretch(1)
        return sec

    # -- menus ---------------------------------------------------------------

    def _menus(self) -> None:  # noqa: PLR0915 - one line per menu entry
        def action(menu: Any, text: str, slot: Any, shortcut: str | None = None) -> QAction:
            act = QAction(text, self)
            if shortcut:
                act.setShortcut(shortcut)
            act.triggered.connect(lambda: self._guard(slot))
            menu.addAction(act)
            return act

        project = self.menuBar().addMenu("&Proje")
        action(project, "Yeni proje...", self.new_project, "Ctrl+N")
        action(project, "Proje aç...", self.open_project, "Ctrl+O")
        action(project, "OMF içe aktar...", self.import_omf)
        action(
            project, "OMF olarak dışa aktar (Leapfrog, Deswik, Micromine...)...", self.export_omf
        )
        project.addSeparator()
        action(project, "Geri al", self.undo, "Ctrl+Z")
        action(project, "Yinele", self.redo, "Ctrl+Y")
        project.addSeparator()
        action(project, "Çıkış", self.close)
        drill = self.menuBar().addMenu("&Sondaj")
        action(drill, "Klasörden içe aktar (kuyu ağzı, sapma, analizler)...", self.import_folder)
        action(drill, "Dosya içe aktar...", self.import_file)
        drill.addSeparator()
        action(drill, "Doğrula", self.revalidate, "F5")
        action(drill, "Kompozit oluştur...", self.composite)
        action(drill, "Tabloyu CSV olarak dışa aktar...", self.export_table)
        drill.addSeparator()
        action(drill, "QA/QC: standart (CRM) ve kör numune kontrolü...", self.qaqc)
        action(drill, "QA/QC: duplikat kesinliği (HARD, Thompson-Howarth)...", self.qaqc_dup)
        action(drill, "QA/QC: hakem laboratuvar yanlılığı...", self.qaqc_umpire)
        action(drill, "Yoğunluk: ölçüm, istatistik, blok modele atama...", self.density)
        action(drill, "Jeokimya: anomali eşikleri (log SD, Tukey, MAD)...", self.geochem_threshold)
        action(drill, "Jeokimya: log-oran dönüşümü (clr, alr), varyasyon...", self.geochem_logratio)
        action(drill, "Jeokimya: temel bileşen analizi (PCA), biplot...", self.geochem_pca)
        action(
            drill,
            "Jeokimya: kümeleme ile domain (k-ortalama, Gauss karışımı)...",
            self.geochem_cluster,
        )
        action(drill, "Jeokimya: kümeleri litoloji loguyla karşılaştır...", self.cluster_compare)
        bm = self.menuBar().addMenu("&Blok Modeli")
        action(bm, "Blok modeli oluştur...", self.new_block_model)
        action(bm, "Blok modeli içe aktar (CSV, alt bloklu olabilir)...", self.import_block_model)
        action(bm, "Örnek istatistikleri ve üst kesme (top-cut)...", self.sample_stats)
        action(bm, "Üst kesme seçimi: decile (Parrish), kümülatif CV, kırılma...", self.top_cut)
        action(bm, "Kontak analizi: sert / yumuşak alan sınırı...", self.contact_analysis)
        action(bm, "Keşifsel istatistik: alanlara göre kutu grafiği...", self.domain_boxes)
        action(bm, "Keşifsel istatistik: korelasyon ve regresyon...", self.correlation)
        action(bm, "Keşifsel istatistik: QQ / PP karşılaştırması...", self.qq_plot)
        action(bm, "Variogram analizi...", self.variogram)
        action(bm, "Normal skor dönüşümü ve geri dönüşüm...", self.normal_score)
        action(bm, "Variogram ölçüleri: korelogram, pairwise, madogram, kuyu boyunca...",
               self.variogram_measures)  # fmt: skip
        action(bm, "Variogram haritası ve en sürekli yön...", self.variogram_map)
        action(bm, "İndikatör variogramları...", self.variogram_indicator)
        action(bm, "Doğrudan ve çapraz variogramlar...", self.variogram_cross)
        action(bm, "Ortak bölgeselleşme modeli (LMC) uydurma...", self.variogram_lmc)
        action(bm, "Kriging komşuluk analizi (KNA): KE, SoR, negatif ağırlık...", self.kna)
        action(bm, "Tenör kestirimi (NN / IDW / Kriging)...", self.estimate)
        action(bm, "Kestirim doğrulama (swath, çapraz doğrulama)...", self.validate_estimate)
        action(bm, "Güven kategorileri (mesafe, örnek sayısı, KV)...", self.categorise)
        action(bm, "Hesaplayıcı (ifade ile yeni öznitelik)...", self.calculator)
        action(bm, "Yeniden bloklama (SMU / büyük blok)...", self.reblock_model)
        bm.addSeparator()
        action(bm, "Tenör-tonaj raporu...", self.grade_tonnage)
        action(bm, "Blok modelini CSV olarak dışa aktar...", self.export_block_model)
        surf = self.menuBar().addMenu("&Yüzey")
        action(surf, "Topoğrafya noktalarını içe aktar (x, y, z CSV)...", self.import_surface)
        action(surf, "Kuyu ağızlarından topoğrafya oluştur", self.surface_from_collars)
        action(surf, "Blok modelini topoğrafyayla kes (kaya/hava)...", self.flag_blocks)
        action(surf, "Kontur üret (etiketli DXF)...", self.surface_contours)
        action(surf, "Eğim ve bakı haritası...", self.surface_slope)
        action(surf, "Profil çıkar (bir hat boyunca yüzeyler)...", self.surface_profile)
        action(surf, "Yüzey kesişim çizgisi, yüzey öteleme...", self.surface_intersect)
        action(
            surf,
            "Yüzey birleştir / yama, normal öteleme, yumuşat, incelt, ızgara...",
            self.surface_edit,
        )
        surf.addSeparator()
        action(surf, "Nokta bulutu içe aktar (LAS, LAZ, XYZ)...", self.cloud_import)
        action(surf, "Nokta bulutu: kırp, temizle, seyrelt...", self.cloud_clean)
        action(surf, "Nokta bulutu: zemin ayıkla (araç, bitki, yapı)...", self.cloud_ground)
        action(surf, "Nokta bulutundan yüzey oluştur...", self.cloud_surface)
        action(surf, "Nokta bulutunu tasarımla / yüzeyle karşılaştır...", self.cloud_compare)
        surf.addSeparator()
        action(surf, "Katı model (wireframe) içe aktar: OBJ, STL, DXF...", self.import_solid)
        action(surf, "Çizgileri içe aktar (DXF polyline, kesit yorumları)...", self.import_strings)
        action(surf, "Çizgi düzenleyici (çiz, taşı, sil, kot ver)...", self.edit_strings)
        action(surf, "Kesit çizgilerini bağlayarak katı oluştur...", self.link_strings)
        action(surf, "Blok modelini katı ile işaretle (domen)...", self.flag_solid)
        action(surf, "Katı doğrula, onar; hacim, alan, ağırlık merkezi...", self.solid_tools)
        action(surf, "Katı Boolean (kesin birleşim, kesişim, fark)...", self.solid_boolean)
        action(surf, "Katıyı yüzeyle kes (kesin)...", self.solid_surface_cut)
        action(surf, "Katıyı düzlemle kes, kesit çıkar...", self.solid_plane_cut)
        action(surf, "Taşıma yolu mesafesi (yol ağı)...", self.haul_route)
        action(surf, "Tenör kabuğu katısı oluştur (blok modelinden)...", self.make_grade_shell)
        action(surf, "Örtük (implicit) domen modeli (sondajlardan)...", self.implicit_domain)
        action(surf, "Katı modeli DXF olarak dışa aktar...", self.export_solid)
        pit = self.menuBar().addMenu("&Açık Ocak")
        action(pit, "Ocak optimizasyonu, pushback ve çizelge...", self.optimise_pit)
        action(pit, "Basamak tasarımı (şev açısı, basamak yüksekliği, berm)...", self.bench_design)
        action(pit, "Cut-off optimizasyonu (Lane, yıllara göre)...", self.lane_cutoff)
        action(pit, "Ocağı DXF olarak dışa aktar, ocak yüzeyi oluştur...", self.export_pit)
        action(pit, "Dönem sonu yüzeyleri (çizelgeden), DXF...", self.export_periods)
        action(pit, "Delme-patlatma tasarımı (dilim, aralık, şarj, delik planı)...", self.blast)
        action(pit, "Süreksizlikler: stereonet, eklem takımları, kinematik analiz...", self.geotech)
        action(pit, "Kaya kütlesi: RMR, Q, GSI, SMR, Hoek-Brown...", self.rock_mass)
        action(pit, "Basamak, berm ve genel şev açısı; Q tahkimat...", self.slope_geometry)
        action(pit, "Şev duraylılığı: blok devrilmesi (Goodman-Bray)...", self.toppling)
        action(pit, "Yeraltı: topuk tasarımı (yük, dayanım, FS)...", self.pillar_design)
        action(pit, "Şev duraylılığı: düzlemsel kayma (FS, su, deprem, bulon)...", self.planar)
        action(pit, "Şev izleme: prizma/GNSS hız, ters hız, TARP...", self.slope_monitor)
        action(pit, "İnklinometre: yer değiştirme profilleri, kayma zonları...", self.inclinometer)
        action(
            pit,
            "Patlatma tahmini: parçalanma, titreşim, hava şoku, taş fırlaması...",
            self.blast_predict,
        )
        action(pit, "Döküm sahası tasarımı (kat, şev, berm, kapasite)...", self.dump)
        action(pit, "Taban çizgisinden pit tasarımı (elle, rampalı)...", self.toe_design)
        action(pit, "Tenör kontrolü (patlatma deliklerinden kazı hatları)...", self.grade_control)
        action(pit, "Tasarım rezervi (basamak basamak) ve yüzeyler arası hacim...", self.reserves)
        action(pit, "Ölçme: stok hacmi ve ay sonu ilerleme...", self.survey)
        action(pit, "Ölçme: poligon hesabı (kapanma, dağıtım)...", self.traverse_calc)
        action(
            pit, "Ölçme: en küçük kareler ağ dengelemesi, hata elipsleri...", self.network_adjust
        )
        action(pit, "Ölçme: kodlu saha verisi al, otomatik çizim ve yüzey...", self.field_survey)
        action(pit, "Ölçme: aplikasyon noktaları ve aplikasyon kontrolü...", self.stakeout)
        action(pit, "Ölçme: basamak üst/alt kenarı çıkar, tasarım kontrolü...", self.bench_lines)
        action(pit, "Ölçme: kontrol noktası doğruluğu (drone, lidar, DSM)...", self.accuracy)
        action(pit, "Yeraltı tarama: galeri profili, aşırı/eksik kazı...", self.drive_scan)
        action(pit, "Yeraltı tarama: pano dilüsyonu, ELOS...", self.stope_scan)
        action(
            pit,
            "Ölçülen basamak geometrisi: şev açısı, yükseklik, berm...",
            self.bench_check,
        )
        pit.addSeparator()
        action(pit, "Ruhsat sınırı: köşe koordinatları, alan, sınır kontrolü...", self.licence)
        action(pit, "CBS katmanları: SHP, GPKG, KML, GeoJSON al / ver...", self.gis_layers)
        view = self.menuBar().addMenu("&Görünüm")
        action(
            view,
            "Plan ve kesit paftası (ölçekli, antetli, kesit serisi)...",
            self.drawing_sheet,
        )
        view.addSeparator()
        action(view, "Kırpma kutusu aç / kapat", self.toggle_clip_box, "Ctrl+B")
        action(view, "Kırpma kutusunu veriye sığdır", self.fit_clip_box)
        action(view, "Kutu içi rapor (uzunluk, tenör, blok, alan, hacim)...", self.clip_report)
        action(view, "Nesne tanımla (koordinatla; 3B'de çift tık)...", self.identify_dialog)
        action(view, "Etiketler (kuyu, derinlik, tenör, kot, blok)...", self.edit_labels)
        action(view, "Gizlenen nesneleri göster", self.show_all_objects)
        sel = self.selection_dock.toggleViewAction()
        sel.setText("Seçim paneli")
        view.addAction(sel)
        view.addSeparator()
        toggle = self.command_dock.toggleViewAction()
        toggle.setText("Komut satırı")
        toggle.setShortcut("Ctrl+9")
        view.addAction(toggle)
        focus = QAction("Komut satırına geç", self)
        focus.setShortcut("Ctrl+Shift+K")
        focus.triggered.connect(self.focus_command_line)
        view.addAction(focus)
        self.share_action = QAction("Projeyi dış komutlara aç (yapay zeka, minecore-cli)", self)
        self.share_action.setCheckable(True)
        self.share_action.toggled.connect(self.set_shared)
        view.addAction(self.share_action)
        ug = self.menuBar().addMenu("Yer&altı")
        action(ug, "Pano zarfı (floating stope) ve pano seçimi...", self.stopes)
        action(ug, "Dekline ve kat galerileri...", self.decline)
        help_menu = self.menuBar().addMenu("&Yardım")
        action(help_menu, "Adım adım kullanım kılavuzu", self.guide, "F1")
        action(help_menu, "Örnek sondaj projesini aç", self.open_sample)
        action(help_menu, "Kurulumu sına (örnek veriyle tüm zincir)", self.self_test)
        action(help_menu, "Hakkında", self.about)

    # -- command line --------------------------------------------------------

    def focus_command_line(self) -> None:
        self.command_dock.show()
        self.command.input.setFocus()

    def run_command(self, text: str) -> None:
        """Run a typed command word or headless command (see gui.command_line)."""
        try:
            words = split_words(text, 1)
        except ScriptError as exc:
            self.command.write(f"Hata: {exc}")
            return
        if words and words[0].lower() in ("minecore", "minecore-cli"):
            words = words[1:]
        if not words:
            return
        head = command_line.normalise(words[0])
        if len(words) == 1 and head in ("YARDIM", "?", "HELP"):
            self.command.write(command_line.help_text(self.aliases))
            return
        if len(words) == 1 and head == "TEMIZLE":
            self.command.log.clear()
            return
        if len(words) == 1 and words[0].lower() not in cli.command_names():
            alias, candidates = self.aliases.match(words[0])
            if alias is not None:
                self.command.write(f"{alias.name}: {alias.description}")
                self._guard(alias.slot)
                return
            self.command.write(
                f"Birden çok komut uyuyor: {', '.join(candidates)}"
                if candidates
                else f"Bilinmeyen komut: {words[0]}. Liste için YARDIM yazın."
            )
            return
        self._run_cli(words)

    def _run_cli(self, words: list[str]) -> None:
        argv = list(words)
        path = None if self.project is None else self.project.path
        at = cli.project_argument_position(argv)
        creating = argv[:2] == ["project", "create"]
        if at is not None and not creating:
            given = len(argv) > at and argv[at].lower().endswith(".mcproj")
            if not given:
                if path is None:
                    self.command.write("Hata: önce bir proje oluşturun veya açın (YENI, AC).")
                    return
                argv.insert(at, str(path))
        if argv[0] == "run" and path is not None:
            argv += ["--var", f"PROJE={path}", "--var", f"P={path}"]
        out = io.StringIO()
        code = 1
        reopen = path is not None and "--help" not in argv and "-h" not in argv
        with self._busy("Komut çalışıyor..."):
            if reopen and self.project is not None:
                self.project.close()  # the command takes the project's write lock
                self.project = None
            try:
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                    code = cli.main(argv, out)
            except SystemExit as exc:  # argparse: --help or bad arguments
                code = exc.code if isinstance(exc.code, int) else 1
            except Exception as exc:
                out.write(f"Hata: {type(exc).__name__}: {exc}\n")
                code = 1
            finally:
                if reopen and path is not None:
                    self._set_project(Project.open(path, read_only=self.shared))
                    self._stamp = self._project_stamp()
        self.command.write(out.getvalue() or "(çıktı yok)")
        self.command.write("Tamam." if code == 0 else f"Komut başarısız (kod {code}).")
        self.statusBar().showMessage("Komut tamamlandı." if code == 0 else "Komut başarısız.", 5000)

    # -- sharing the project with external commands ----------------------------

    def set_shared(self, on: bool) -> None:
        """Hold the write lock only while a workbench action runs.

        Between actions the project is open read-only, so ``minecore-cli`` (for
        example driven by an AI agent) can change it; the window reloads when
        the project file changes.
        """
        self.shared = on
        if self.share_action.isChecked() != on:
            self.share_action.setChecked(on)
        if self.project is not None:
            try:
                self._reopen(read_only=on)
            except ProjectLockedError as exc:
                self.shared = True
                self.share_action.setChecked(True)
                self.command.write(f"Proje başka bir komut tarafından kullanılıyor: {exc}")
        if on:
            self._stamp = self._project_stamp()
            self._watch.start()
            self.command.write(
                "Proje dış komutlara açık: minecore-cli ve yapay zeka projeyi değiştirebilir; "
                "değişiklikler burada kendiliğinden görünür."
            )
        else:
            self._watch.stop()
            self.command.write("Proje yalnızca bu pencereden değiştirilebilir.")

    def toggle_shared(self) -> None:
        self.set_shared(not self.shared)

    def _reopen(self, *, read_only: bool) -> None:
        assert self.project is not None
        path = self.project.path
        self.project.close()
        self.project = None
        try:
            self.project = Project.open(path, read_only=read_only)
        except ProjectLockedError:
            self.project = Project.open(path, read_only=True)
            dbs = self.project.objects("drillhole_db")
            self.db = DrillholeDatabase(self.project, dbs[0].object_id) if dbs else None
            raise
        dbs = self.project.objects("drillhole_db")
        self.db = DrillholeDatabase(self.project, dbs[0].object_id) if dbs else None

    def _project_stamp(self) -> tuple[int, int] | None:
        if self.project is None:
            return None
        try:
            st = (Path(self.project.path) / "project.sqlite").stat()
        except OSError:
            return None
        return st.st_mtime_ns, st.st_size

    def _check_external_change(self) -> None:
        if not self.shared or self.project is None or QApplication.activeModalWidget():
            return
        stamp = self._project_stamp()
        if stamp is not None and stamp != self._stamp:
            self._stamp = stamp
            with contextlib.suppress(Exception):
                self._reopen(read_only=True)
                self.refresh()
                self.command.write("Proje dışarıdan değişti; görünüm yenilendi.")

    def _guard(self, slot: Any) -> None:
        if self.shared and self.project is not None:
            try:
                self._reopen(read_only=False)
            except ProjectLockedError:
                QMessageBox.information(
                    self,
                    "MineCore",
                    "Proje şu an bir dış komut (yapay zeka / minecore-cli) tarafından "
                    "değiştiriliyor. Birkaç saniye sonra tekrar deneyin.",
                )
                return
        try:
            self._guarded(slot)
        finally:
            if self.shared and self.project is not None:
                with contextlib.suppress(Exception):
                    self._reopen(read_only=True)
                self._stamp = self._project_stamp()

    def _guarded(self, slot: Any) -> None:
        try:
            slot()
        except Exception as exc:
            if type(exc) is RuntimeError:  # a message raised for the user: no traceback
                QMessageBox.warning(self, "MineCore", str(exc))
            elif "UNIQUE constraint failed: objects.kind, objects.name" in str(exc):
                QMessageBox.warning(
                    self, "MineCore", "Bu adla bir nesne zaten var. Başka bir ad seçin."
                )
            else:
                trace = traceback.format_exc(limit=3)
                QMessageBox.critical(self, "MineCore", f"{exc}\n\n{trace}")

    @contextlib.contextmanager
    def _busy(self, message: str) -> Iterator[None]:
        """Wait cursor and a status line while a long step runs on the GUI thread."""
        self.statusBar().showMessage(message)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()
        try:
            yield
        finally:
            QApplication.restoreOverrideCursor()

    def warm_up(self) -> None:
        """Load the 3D and table libraries once at start-up, not on the first import.

        On Windows the first use of each VTK/Arrow DLL (plus the virus scan of a
        freshly unpacked app) froze the window for seconds after the first import.
        """
        if not hasattr(self.view, "add_mesh"):
            return
        # A failed warm-up only costs speed later, so errors are suppressed.
        with (
            self._busy("Hazırlanıyor (3B ve tablo kütüphaneleri yükleniyor)..."),
            contextlib.suppress(Exception),
        ):
            import pyarrow.parquet  # noqa: F401, PLC0415
            import pyvista as pv  # noqa: PLC0415

            pts = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, -1.0], [2.0, 1.0, -3.0]])
            lines = pv.merge([pv.lines_from_points(pts), pv.lines_from_points(pts + 1.0)])
            self.view.add_mesh(lines, line_width=2)
            tube = lines.tube(radius=0.1)
            self.view.add_mesh(tube, scalars=tube.points[:, 2], cmap="viridis")
            self.view.add_point_labels(pts[:1], ["x"], font_size=10, always_visible=True)
            self.view.add_axes()
            self.view.reset_camera()
            self.view.render()
            self.view.clear()
            self.view.render()
        self.statusBar().showMessage("Hazır", 3000)

    # -- project -------------------------------------------------------------

    def new_project(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Yeni proje: kaydedileceği klasörü seçin")
        if not folder:
            return
        name, ok = QInputDialog.getText(self, "Yeni proje", "Proje adı:", text="Proje")
        if not ok or not name.strip():
            return
        target = new_project_path(Path(folder), name)
        if target.exists():
            raise RuntimeError(f"Bu adla bir proje zaten var: {target}\nProje → Proje aç ile açın.")
        self._set_project(Project.create(target, name.strip()))
        self.statusBar().showMessage(f"Proje oluşturuldu: {target}")

    def open_project(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Proje aç: .mcproj klasörünü ya da onu içeren klasörü seçin"
        )
        if not folder:
            return
        found = find_projects(Path(folder))
        if not found:
            raise RuntimeError(f"Bu klasörde MineCore projesi (.mcproj) yok: {folder}")
        target = found[0]
        if len(found) > 1:
            names = [p.name for p in found]
            choice, ok = QInputDialog.getItem(self, "Proje aç", "Proje:", names, 0, False)
            if not ok:
                return
            target = found[names.index(choice)]
        self._set_project(Project.open(target))

    def _set_project(self, project: Project) -> None:
        if self.project is not None:
            self.project.close()
        self.project = project
        dbs = DrillholeDatabase.__mro__ and project.objects("drillhole_db")
        self.db = DrillholeDatabase(project, dbs[0].object_id) if dbs else None
        self.setWindowTitle(f"MineCore {__version__} - {project.info.name}")
        self.refresh()

    def _need_db(self) -> DrillholeDatabase:
        if self.project is None:
            raise RuntimeError("Önce bir proje oluşturun veya açın.")
        if self.db is None:
            self.db = DrillholeDatabase.create(self.project, "Sondajlar")
        return self.db

    def undo(self) -> None:
        if self.project and self.project.undo():
            self.refresh()

    def redo(self) -> None:
        if self.project and self.project.redo():
            self.refresh()

    # -- drillholes ----------------------------------------------------------

    def import_folder(self) -> None:
        db = self._need_db()
        folder = QFileDialog.getExistingDirectory(self, "Sondaj dosyalarının klasörü")
        if not folder:
            return
        with self._busy("Sondaj dosyaları içe aktarılıyor..."):
            results = import_folder(db, Path(folder))
            self.refresh()
        lines = [
            f"{r.table.name}: {ROLE_TR[r.table.role]}, {r.table.rows} satır, "
            f"ayraç '{r.dialect.delimiter}', ondalık '{r.dialect.decimal}'"
            for r in results
        ]
        QMessageBox.information(self, "İçe aktarıldı", "\n".join(lines))

    def import_file(self) -> None:
        db = self._need_db()
        path, _ = QFileDialog.getOpenFileName(
            self, "Sondaj dosyası", "", "Tablolar (*.csv *.txt *.tsv *.xlsx *.xlsm)"
        )
        if not path:
            return
        if Path(path).suffix.lower() in (".xlsx", ".xlsm"):
            with self._busy("Çalışma kitabı içe aktarılıyor..."):
                results = import_workbook(db, Path(path))
                self.refresh()
            QMessageBox.information(
                self,
                "İçe aktarıldı",
                "\n".join(
                    f"{r.table.name}: {ROLE_TR[r.table.role]}, {r.table.rows} satır"
                    for r in results
                )
                + "\n\nSayfa adları tablo türünü belirler: "
                "collar/kuyu, survey/sapma, diğerleri aralık.",
            )
            return
        roles = [ROLE_TR[r] for r in Role]
        choice, ok = QInputDialog.getItem(self, "Tablo türü", "Bu dosya nedir?", roles, 2, False)
        if not ok:
            return
        role = list(Role)[roles.index(choice)]
        dip = "negative_down"
        if role in (Role.SURVEY, Role.COLLAR):
            conv, ok = QInputDialog.getItem(
                self,
                "Eğim işareti",
                "Aşağı eğimler dosyada nasıl yazılı?",
                ["Negatif (-60 aşağı)", "Pozitif (60 aşağı)"],
                0,
                False,
            )
            if not ok:
                return
            dip = "negative_down" if conv.startswith("Negatif") else "positive_down"
        name, ok = QInputDialog.getText(self, "Tablo adı", "Ad:", text=Path(path).stem)
        if ok and name.strip():
            with self._busy("Tablo içe aktarılıyor..."):
                import_table(db, name.strip(), role, Path(path), ImportOptions(dip_convention=dip))
                self.refresh()

    def revalidate(self) -> None:
        self.refresh()

    def composite(self) -> None:
        db = self._need_db()
        dialog = CompositeDialog(db, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        v = dialog.values()
        result = composite_table(
            db,
            v["table"],
            v["fields"],
            v["length"],
            domain_field=v["domain_field"],
            min_coverage=v["min_coverage"],
            below_detection_factor=v["below_detection_factor"],
            report=self.report,
        )
        name = f"{v['table']}_komp_{v['length']:g}m"
        save_composites(db, name, result, v["table"], v["fields"])
        self.refresh()
        index = self.color_by.findText(f"{name} / {v['fields'][0]}")
        if index >= 0:
            self.color_by.setCurrentIndex(index)
        QMessageBox.information(
            self, "Kompozit", f"{result.table.num_rows} kompozit '{name}' tablosuna yazıldı."
        )

    def export_table(self) -> None:
        db = self._need_db()
        names = list(db.tables())
        name, ok = QInputDialog.getItem(self, "Dışa aktar", "Tablo:", names, len(names) - 1, False)
        if not ok:
            return
        path, _ = QFileDialog.getSaveFileName(self, "CSV kaydet", f"{name}.csv", "CSV (*.csv)")
        if not path:
            return
        table = db.table(name)
        cols = [c for c in table.column_names if not c.endswith("__flag")]
        with Path(path).open("w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.writer(fh, delimiter=";")
            writer.writerow(cols)
            data = {c: table.column(c).to_pylist() for c in cols}
            for i in range(table.num_rows):
                writer.writerow(["" if _blank(data[c][i]) else _fmt(data[c][i]) for c in cols])
        self.statusBar().showMessage(f"{path} yazıldı.")

    # -- block models --------------------------------------------------------

    def _need_project(self) -> Project:
        if self.project is None:
            raise RuntimeError("Önce bir proje oluşturun veya açın.")
        return self.project

    def new_block_model(self) -> None:
        project = self._need_project()
        dialog = BlockModelDialog(self._need_db(), self)
        taken = set(block_models(project))
        dialog.name.setText(free_name("BM", taken))
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        name = dialog.name.text().strip()
        if name in taken:
            raise RuntimeError(f"'{name}' adında bir blok modeli zaten var. Başka bir ad yazın.")
        model = BlockModel.create(project, name, dialog.grid())
        self.refresh()
        QMessageBox.information(
            self, "Blok modeli", f"'{model.name}': {model.grid.blocks:,} blok oluşturuldu."
        )

    def variogram(self) -> None:
        VariogramDialog(self._need_db(), self._need_project(), self).exec()
        self.refresh()

    def estimate(self) -> None:
        project = self._need_project()
        if not block_models(project):
            raise RuntimeError("Önce 'Blok modeli oluştur' ile bir model tanımlayın.")
        dialog = EstimationDialog(self._need_db(), project, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        message = dialog.run()
        attribute = dialog.output.text().strip()
        self.refresh()
        index = self.block_by.findText(f"{dialog.model.currentText()} / {attribute}")
        if index >= 0:
            self.block_by.setCurrentIndex(index)
        QMessageBox.information(self, "Kestirim", message)

    def validate_estimate(self) -> None:
        project = self._need_project()
        if not block_models(project):
            raise RuntimeError("Projede blok modeli yok.")
        ValidationDialog(self._need_db(), project, self).exec()

    def grade_tonnage(self) -> None:
        project = self._need_project()
        if not block_models(project):
            raise RuntimeError("Projede blok modeli yok.")
        GradeTonnageDialog(project, self).exec()

    def export_block_model(self) -> None:
        project = self._need_project()
        names = block_models(project)
        if not names:
            raise RuntimeError("Projede blok modeli yok.")
        name, ok = QInputDialog.getItem(self, "Dışa aktar", "Blok modeli:", names, 0, False)
        if not ok:
            return
        path, _ = QFileDialog.getSaveFileName(self, "CSV kaydet", f"{name}.csv", "CSV (*.csv)")
        if path:
            rows = export_block_model_csv(Path(path), BlockModel.open(project, name))
            self.statusBar().showMessage(f"{rows:,} blok {path} dosyasına yazıldı.")

    def import_surface(self) -> None:
        project = self._need_project()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Topoğrafya noktaları veya DXF",
            "",
            "Yüzey dosyaları (*.csv *.txt *.xyz *.dxf);;DXF (*.dxf);;"
            "Metin tabloları (*.csv *.txt *.xyz)",
        )
        if not path:
            return
        if Path(path).suffix.lower() == ".dxf":
            loaded = self._dxf_surface(Path(path))
            if loaded is None:
                return
            surface, note = loaded
        else:
            surface, note = surfaces.read_points_csv(Path(path)), ""
        name, ok = QInputDialog.getText(self, "Yüzey adı", "Ad:", text=Path(path).stem)
        if ok and name.strip():
            surfaces.save_surface(project, name.strip(), surface)
            self.refresh()
            self.statusBar().showMessage(
                f"{len(surface.points):,} noktalı yüzey kaydedildi. {note}".strip()
            )

    def _dxf_surface(self, path: Path) -> tuple[surfaces.Surface, str] | None:
        """Ask for the boundary layer and the longest edge, then build the surface."""
        layers = read_dxf(path).layers()
        none = "(sınır yok)"
        boundary, ok = QInputDialog.getItem(
            self,
            "DXF sınır katmanı",
            "Kapalı sınır çizgileri (içteki halkalar ada):",
            [none, *layers],
            0,
            False,
        )
        if not ok:
            return None
        edge, ok = QInputDialog.getDouble(
            self,
            "Uzun kenar temizliği",
            "Bu uzunluktan uzun kenarlı üçgenleri sil (m, 0 = silme):",
            0.0,
            0.0,
            1e6,
            2,
        )
        if not ok:
            return None
        surface, report = surfaces.read_dxf_surface(
            path,
            surfaces.DxfSurfaceLayers(boundary=None if boundary == none else boundary),
            max_edge=edge if edge > 0 else None,
        )
        note = (
            f"{report.triangles:,} üçgen; {report.breakline_vertices:,} kırık çizgi köşesi, "
            f"{report.inserted:,} ara nokta eklendi, {report.crossings_split} kesişim bölündü, "
            f"{report.elevation_conflicts} çakışan noktada kot farkı."
        )
        return surface, note

    def surface_from_collars(self) -> None:
        project = self._need_project()
        if self.db is None or self.report is None:
            raise RuntimeError("Önce sondaj verisini içe aktarın.")
        geometry = hole_geometry(self.db, self.report)
        points = np.array([g.collar for g in geometry.values()])
        name = "Topo_kuyu_agizlari"
        index = 1
        while name in surfaces.surface_names(project):
            index += 1
            name = f"Topo_kuyu_agizlari_{index}"
        surfaces.save_surface(project, name, surfaces.Surface(points))
        self.refresh()
        QMessageBox.information(
            self,
            "Yüzey",
            f"'{name}': {len(points)} kuyu ağzından üçgenlenmiş yüzey oluşturuldu. "
            "Gerçek topoğrafya varsa onu içe aktarmanız daha doğrudur.",
        )

    def flag_blocks(self) -> None:
        project = self._need_project()
        names = surfaces.surface_names(project)
        models = block_models(project)
        if not names or not models:
            raise RuntimeError("Önce bir yüzey ve bir blok modeli gerekli.")
        surface, ok = QInputDialog.getItem(self, "Topoğrafya", "Yüzey:", names, 0, False)
        if not ok:
            return
        model_name, ok = QInputDialog.getItem(self, "Topoğrafya", "Blok modeli:", models, 0, False)
        if not ok:
            return
        model = BlockModel.open(project, model_name)
        rock, outside = surfaces.flag_below(model, surfaces.load_surface(project, surface))
        self.refresh()
        QMessageBox.information(
            self,
            "Topoğrafya",
            f"'kaya' özniteliği yazıldı: {rock:,} blok kayada, "
            f"{model.grid.blocks - rock:,} blok havada."
            + (
                f"\n{outside:,} blok sütunu yüzey sınırı dışında; "
                "en yakın noktanın kotu kullanıldı."
                if outside
                else ""
            ),
        )

    def import_solid(self) -> None:
        project = self._need_project()
        path, _ = QFileDialog.getOpenFileName(
            self, "Katı model", "", "Katı modeller (*.obj *.stl *.dxf)"
        )
        if not path:
            return
        solid = solids.read_solid(Path(path))
        name, ok = QInputDialog.getText(self, "Katı adı", "Ad:", text=Path(path).stem)
        if not ok or not name.strip():
            return
        solids.save_solid(project, name.strip(), solid)
        self.refresh()
        open_edges = solid.open_edges()
        QMessageBox.information(
            self,
            "Katı model",
            f"'{name.strip()}': {len(solid.triangles):,} üçgen, hacim {solid.volume():,.0f} m³."
            + (
                f"\nUyarı: {open_edges} açık kenar var; katı kapalı değil, "
                "içeride/dışarıda testi güvenilir olmayabilir."
                if open_edges
                else ""
            ),
        )

    def import_strings(self) -> None:
        project = self._need_project()
        path, _ = QFileDialog.getOpenFileName(self, "Çizgiler", "", "DXF (*.dxf)")
        if not path:
            return
        found = strings.read_dxf_strings(Path(path))
        name, ok = QInputDialog.getText(self, "Çizgi seti", "Ad:", text=Path(path).stem)
        if not ok or not name.strip():
            return
        strings.save_strings(project, name.strip(), found)
        self.refresh()
        closed = sum(1 for s in found if s.closed)
        QMessageBox.information(
            self, "Çizgiler", f"'{name.strip()}': {len(found)} çizgi ({closed} kapalı)."
        )

    def link_strings(self) -> None:
        project = self._need_project()
        names = strings.string_names(project)
        if not names:
            raise RuntimeError("Önce kesit çizgilerini (DXF) içe aktarın.")
        name, ok = QInputDialog.getItem(self, "Katı oluştur", "Çizgi seti:", names, 0, False)
        if not ok:
            return
        ordered = strings.section_order(strings.load_strings(project, name))
        solid = strings.link_sections([s.points for s in ordered])
        target = f"{name}_kati"
        solids.save_solid(project, target, solid)
        self.refresh()
        QMessageBox.information(
            self,
            "Katı oluştur",
            f"'{target}': {len(ordered)} kesit bağlandı, {len(solid.triangles):,} üçgen, "
            f"hacim {solid.volume():,.0f} m³, açık kenar {solid.open_edges()}.",
        )

    def implicit_domain(self) -> None:
        from minecore.gui.geology import ImplicitDialog  # noqa: PLC0415

        project = self._need_project()
        if not block_models(project):
            raise RuntimeError("Önce bir blok modeli oluşturun (çözünürlük için).")
        ImplicitDialog(project, self._need_db(), self).exec()
        self.refresh()

    def flag_solid(self) -> None:
        project = self._need_project()
        names = solids.solid_names(project)
        models = block_models(project)
        if not names or not models:
            raise RuntimeError("Önce bir katı model ve bir blok modeli gerekli.")
        solid, ok = QInputDialog.getItem(self, "Domen", "Katı:", names, 0, False)
        if not ok:
            return
        model_name, ok = QInputDialog.getItem(self, "Domen", "Blok modeli:", models, 0, False)
        if not ok:
            return
        n, ok = QInputDialog.getInt(
            self,
            "Domen",
            "Kısmi blok örneklemesi (her eksende alt hücre; 1 = yalnız blok merkezi):",
            4,
            1,
            10,
        )
        if not ok:
            return
        model = BlockModel.open(project, model_name)
        attribute = f"dom_{solid}"
        count = solids.flag_blocks(model, solids.load_solid(project, solid), attribute, n)
        self.refresh()
        extra = (
            f"\n'{attribute}_pct': blokların katı içindeki hacim oranı (0-1); tenör-tonaj "
            "raporunda 'Kısmi blok oranı' olarak seçin."
            if n > 1
            else ""
        )
        QMessageBox.information(
            self,
            "Domen",
            f"'{attribute}': {count:,} blok merkezi katının içinde (1), diğerleri 0." + extra,
        )

    def make_grade_shell(self) -> None:
        project = self._need_project()
        models = block_models(project)
        if not models:
            raise RuntimeError("Projede blok modeli yok.")
        model_name, ok = QInputDialog.getItem(
            self, "Tenör kabuğu", "Blok modeli:", models, 0, False
        )
        if not ok:
            return
        model = BlockModel.open(project, model_name)
        attrs = [a for a in model.attributes if not a.endswith(("_n", "_dist", "_kv"))]
        attr, ok = QInputDialog.getItem(self, "Tenör kabuğu", "Öznitelik:", attrs, 0, False)
        if not ok:
            return
        cutoff, ok = QInputDialog.getDouble(self, "Tenör kabuğu", "Sınır tenör:", 0.5, -1e9, 1e9, 4)
        if not ok:
            return
        solid = solids.grade_shell(model, attr, cutoff)
        name = f"kabuk_{attr}_{cutoff:g}"
        solids.save_solid(project, name, solid)
        self.refresh()
        QMessageBox.information(
            self,
            "Tenör kabuğu",
            f"'{name}': {len(solid.triangles):,} üçgen, hacim {solid.volume():,.0f} m³.",
        )

    def import_block_model(self) -> None:
        from minecore.blockmodel.importer import import_block_csv, parse_units  # noqa: PLC0415

        project = self._need_project()
        path, _ = QFileDialog.getOpenFileName(
            self, "Blok modeli CSV", "", "Metin tablolar (*.csv *.txt)"
        )
        if not path:
            return
        name, ok = QInputDialog.getText(self, "Blok modeli", "Ad:", text=Path(path).stem)
        if not ok or not name.strip():
            return
        units, ok = QInputDialog.getText(
            self, "Birimler", "Öznitelik birimleri (örn. au=g/t; cu=%; boş bırakılabilir):"
        )
        if not ok:
            return
        azimuth, ok = QInputDialog.getDouble(
            self,
            "Döndürme",
            "Model döndürme açısı (°, satır ekseninin kuzeyden saat yönü açısı;\n"
            "döndürülmemiş model için 0):",
            0.0,
            -359.99,
            359.99,
            2,
        )
        if not ok:
            return
        with self._busy("Blok modeli içe aktarılıyor..."):
            r = import_block_csv(
                project, Path(path), name.strip(), units=parse_units(units), azimuth=azimuth
            )
        self.refresh()
        g = r.model.grid
        lines = [
            f"{r.rows:,} satır; ızgara {g.count[0]} x {g.count[1]} x {g.count[2]} "
            f"({g.size[0]:g} x {g.size[1]:g} x {g.size[2]:g} m); {r.blocks_filled:,} dolu blok.",
            f"Öznitelikler: {', '.join(r.attributes)}",
        ]
        if r.merged_rows:
            lines.append(f"{r.merged_rows:,} alt blok ana bloklarda birleştirildi.")
        if r.skipped_columns:
            lines.append(f"Atlanan metin sütunları: {', '.join(r.skipped_columns)}")
        QMessageBox.information(self, "Blok modeli", "\n".join(lines))

    def reblock_model(self) -> None:
        from minecore.blockmodel.reblock import reblock  # noqa: PLC0415

        project = self._need_project()
        models = block_models(project)
        if not models:
            raise RuntimeError("Projede blok modeli yok.")
        name, ok = QInputDialog.getItem(self, "Yeniden bloklama", "Blok modeli:", models, 0, False)
        if not ok:
            return
        text, ok = QInputDialog.getText(
            self, "Yeniden bloklama", "Birleştirme katsayıları X Y Z (örn. 2 2 1):", text="2 2 1"
        )
        if not ok:
            return
        parts = [int(v) for v in text.replace(",", " ").split()]
        if len(parts) != 3:
            raise RuntimeError("Üç tam sayı girin, örn. 2 2 1.")
        model = BlockModel.open(project, name)
        density: float | str = "yogunluk" if "yogunluk" in model.attributes else 2.7
        target = f"{name}_{parts[0]}x{parts[1]}x{parts[2]}"
        new = reblock(project, model, target, (parts[0], parts[1], parts[2]), density=density)
        self.refresh()
        g = new.grid
        QMessageBox.information(
            self,
            "Yeniden bloklama",
            f"'{target}': {g.count[0]} x {g.count[1]} x {g.count[2]} blok, "
            f"{g.size[0]:g} x {g.size[1]:g} x {g.size[2]:g} m. Tenörler tonaj ağırlıklı "
            f"(yoğunluk: {density}).",
        )

    def sample_stats(self) -> None:
        from minecore.gui.resource import StatisticsDialog  # noqa: PLC0415

        StatisticsDialog(self._need_db(), self).exec()

    def calculator(self) -> None:
        from minecore.gui.resource import CalculatorDialog  # noqa: PLC0415

        project = self._need_project()
        if not block_models(project):
            raise RuntimeError("Projede blok modeli yok.")
        CalculatorDialog(project, self).exec()
        self.refresh()

    def categorise(self) -> None:
        from minecore.gui.resource import ClassificationDialog  # noqa: PLC0415

        project = self._need_project()
        if not block_models(project):
            raise RuntimeError("Önce bir blok modeli oluşturup tenör kestirin.")
        ClassificationDialog(project, self).exec()
        self.refresh()

    def export_solid(self) -> None:
        project = self._need_project()
        names = solids.solid_names(project)
        if not names:
            raise RuntimeError("Projede katı model yok.")
        name, ok = QInputDialog.getItem(self, "DXF", "Katı:", names, 0, False)
        if not ok:
            return
        path, _ = QFileDialog.getSaveFileName(self, "DXF kaydet", f"{name}.dxf", "DXF (*.dxf)")
        if not path:
            return
        solid = solids.load_solid(project, name)
        count = write_dxf(Path(path), faces=[(name, solid.vertices[solid.triangles])])
        self.statusBar().showMessage(f"{count:,} üçgen yazıldı: {path}")

    def export_omf(self) -> None:
        from minecore.io.omf_io import export_omf as write_omf  # noqa: PLC0415

        project = self._need_project()
        path, _ = QFileDialog.getSaveFileName(self, "OMF dışa aktar", "proje.omf", "OMF (*.omf)")
        if not path:
            return
        with self._busy("OMF yazılıyor..."):
            report = write_omf(project, Path(path))
        text = "Yazıldı:\n" + "\n".join(report.written)
        if report.skipped:
            text += "\n\nAtlandı:\n" + "\n".join(report.skipped)
        QMessageBox.information(self, "OMF", text)

    def import_omf(self) -> None:
        from minecore.io.omf_io import import_omf as read_omf  # noqa: PLC0415

        project = self._need_project()
        path, _ = QFileDialog.getOpenFileName(self, "OMF içe aktar", "", "OMF (*.omf)")
        if not path:
            return
        with self._busy("OMF okunuyor..."):
            report = read_omf(project, Path(path))
            self.refresh()
        text = "Eklendi:\n" + "\n".join(report.written)
        if report.skipped:
            text += "\n\nAtlandı:\n" + "\n".join(report.skipped)
        QMessageBox.information(self, "OMF", text)

    def export_periods(self) -> None:
        from minecore.pitopt.design import period_surfaces  # noqa: PLC0415

        project = self._need_project()
        models = [
            m
            for m in block_models(project)
            if "pit_period" in BlockModel.open(project, m).attributes
        ]
        if not models:
            raise RuntimeError("Önce ocak optimizasyonunu çizelgeyle çalıştırıp kaydedin.")
        model_name, ok = QInputDialog.getItem(self, "Dönemler", "Blok modeli:", models, 0, False)
        if not ok:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Dönem çizgileri (DXF)", "donemler.dxf", "DXF (*.dxf)"
        )
        names = [
            n
            for n in surfaces.surface_names(project)
            if not n.startswith(("ocak_", "donem_", "tasarim"))
        ]
        rows = period_surfaces(
            project,
            BlockModel.open(project, model_name),
            topography=names[0] if names else None,
            dxf=Path(path) if path else None,
        )
        self.refresh()
        QMessageBox.information(
            self,
            "Dönemler",
            f"{len(rows)} dönem sonu yüzeyi kaydedildi (donem_1 ... donem_{len(rows)})"
            + (f"; dönem çizgileri: {path}." if path else "."),
        )

    def export_pit(self) -> None:
        project = self._need_project()
        models = [
            m
            for m in block_models(project)
            if "pit_shell" in BlockModel.open(project, m).attributes
        ]
        if not models:
            raise RuntimeError("Önce ocak optimizasyonunu çalıştırın.")
        model_name, ok = QInputDialog.getItem(self, "Ocak", "Blok modeli:", models, 0, False)
        if not ok:
            return
        model = BlockModel.open(project, model_name)
        top = int(np.nanmax(model.values("pit_shell")))
        last, ok = QInputDialog.getInt(self, "Ocak", "Son kabuk (nihai ocak):", top, 1, top)
        if not ok:
            return
        path, _ = QFileDialog.getSaveFileName(self, "DXF kaydet", "ocak.dxf", "DXF (*.dxf)")
        if not path:
            return
        names = [n for n in surfaces.surface_names(project) if not n.startswith("ocak_")]
        topo = names[0] if names else None
        e = export_pit(
            project,
            model,
            Path(path),
            last_shell=last,
            phases=True,
            topography=topo,
            save_surface=f"ocak_{last}",
        )
        self.refresh()
        QMessageBox.information(
            self,
            "Ocak",
            f"Kabuk 1-{e.last_shell}: {e.blocks:,} blok, katı hacmi {e.volume:,.0f} m³.\n"
            f"{e.outlines} basamak çizgisi (üst/alt kot) ve ocak katısı: {path}\n"
            f"Kazı sonrası yüzey 'ocak_{last}' adıyla kaydedildi"
            + (f" (topoğrafya: {topo})." if topo else "."),
        )

    def stopes(self) -> None:
        from minecore.gui.underground import StopeDialog  # noqa: PLC0415

        project = self._need_project()
        if not block_models(project):
            raise RuntimeError("Önce bir blok modeli oluşturun veya içe aktarın.")
        StopeDialog(project, self).exec()
        self.refresh()

    def decline(self) -> None:
        from minecore.gui.underground import DeclineDialog  # noqa: PLC0415

        project = self._need_project()
        if not block_models(project):
            raise RuntimeError("Önce bir blok modeli ve pano seçimi gerekli.")
        DeclineDialog(project, self).exec()
        self.refresh()

    def dump(self) -> None:
        from minecore.gui.dump import DumpDialog  # noqa: PLC0415

        DumpDialog(self._need_project(), self).exec()
        self.refresh()

    def _solid_tools(self, tab: str) -> None:
        from minecore.gui.solidtools import SolidToolsDialog  # noqa: PLC0415

        dialog = SolidToolsDialog(self._need_project(), self, tab)
        dialog.exec()
        if dialog.changed:
            self.refresh()

    def solid_tools(self) -> None:
        self._solid_tools("check")

    def solid_boolean(self) -> None:
        self._solid_tools("boolean")

    def solid_surface_cut(self) -> None:
        self._solid_tools("surface")

    def solid_plane_cut(self) -> None:
        self._solid_tools("plane")

    def haul_route(self) -> None:
        from minecore.gui.haulroads import HaulRouteDialog  # noqa: PLC0415

        HaulRouteDialog(self._need_project(), self).exec()
        self.refresh()

    def edit_strings(self) -> None:
        from minecore.gui.strings_editor import StringEditor  # noqa: PLC0415

        StringEditor(self._need_project(), self).exec()
        self.refresh()

    def toe_design(self) -> None:
        from minecore.gui.toedesign import ToeDesignDialog  # noqa: PLC0415

        ToeDesignDialog(self._need_project(), self).exec()
        self.refresh()

    def grade_control(self) -> None:
        from minecore.gui.gradecontrol import GradeControlDialog  # noqa: PLC0415

        GradeControlDialog(self._need_project(), self).exec()
        self.refresh()

    def drawing_sheet(self) -> None:
        from minecore.gui.sheets import SheetDialog  # noqa: PLC0415

        SheetDialog(self._need_project(), self, self.db).exec()

    def reserves(self) -> None:
        from minecore.gui.reserves import ReservesDialog  # noqa: PLC0415

        ReservesDialog(self._need_project(), self).exec()

    def _surface_tools(self, tab: str) -> None:
        from minecore.gui.surfacetools import SurfaceToolsDialog  # noqa: PLC0415

        dialog = SurfaceToolsDialog(self._need_project(), self, tab)
        dialog.exec()
        if dialog.changed:
            self.refresh()

    def surface_contours(self) -> None:
        self._surface_tools("contours")

    def _cloud_tools(self, tab: str) -> Any:
        from minecore.gui.pointcloud import PointCloudDialog  # noqa: PLC0415

        dialog = PointCloudDialog(self._need_project(), self, tab)
        self.cloud_dialog = dialog
        dialog.exec()
        if dialog.changed:
            self.refresh()
        return dialog

    def cloud_import(self) -> None:
        self._cloud_tools("files")

    def cloud_clean(self) -> None:
        self._cloud_tools("clean")

    def cloud_ground(self) -> None:
        self._cloud_tools("ground")

    def cloud_surface(self) -> None:
        self._cloud_tools("surface")

    def cloud_compare(self) -> None:
        self._cloud_tools("compare")

    def surface_slope(self) -> None:
        self._surface_tools("slope")

    def surface_profile(self) -> None:
        self._surface_tools("profile")

    def surface_intersect(self) -> None:
        self._surface_tools("intersect")

    def surface_edit(self) -> None:
        self._surface_tools("edit")

    def _survey_calc(self, tab: str) -> None:
        from minecore.gui.surveycalc import SurveyCalcDialog  # noqa: PLC0415

        SurveyCalcDialog(self, tab).exec()

    def traverse_calc(self) -> None:
        self._survey_calc("traverse")

    def network_adjust(self) -> None:
        self._survey_calc("adjust")

    def _field_survey(self, tab: str) -> None:
        from minecore.gui.fieldsurvey import FieldSurveyDialog  # noqa: PLC0415

        dialog = FieldSurveyDialog(self._need_project(), self, tab)
        dialog.exec()
        if dialog.changed:
            self.refresh()

    def field_survey(self) -> None:
        self._field_survey("field")

    def stakeout(self) -> None:
        self._field_survey("stakeout")

    def accuracy(self) -> None:
        from minecore.gui.accuracy import AccuracyDialog  # noqa: PLC0415

        AccuracyDialog(self._need_project(), self).exec()

    def bench_lines(self) -> None:
        from minecore.gui.benchlines import BenchLinesDialog  # noqa: PLC0415

        dialog = BenchLinesDialog(self._need_project(), self)
        dialog.exec()
        if dialog.changed:
            self.refresh()

    def _scan_conform(self, tab: str) -> None:
        from minecore.gui.scanconform import ScanConformDialog  # noqa: PLC0415

        dialog = ScanConformDialog(self._need_project(), self, tab)
        dialog.exec()
        if dialog.changed:
            self.refresh()

    def drive_scan(self) -> None:
        self._scan_conform("drive")

    def stope_scan(self) -> None:
        self._scan_conform("stope")

    def bench_check(self) -> None:
        from minecore.gui.benchcheck import BenchCheckDialog  # noqa: PLC0415

        dialog = BenchCheckDialog(self._need_project(), self)
        dialog.exec()
        if dialog.changed:
            self.refresh()

    def _survey_log(self, tab: str) -> None:
        from minecore.gui.surveylog import SurveyLogDialog  # noqa: PLC0415

        SurveyLogDialog(self._need_project(), self, tab).exec()

    def survey_log(self) -> None:
        self._survey_log("log")

    def survey_report(self) -> None:
        self._survey_log("report")

    def _gis_dialog(self, tab: str) -> None:
        from minecore.gui.gis import GisDialog  # noqa: PLC0415

        dialog = GisDialog(self._need_project(), self, tab)
        dialog.exec()
        if dialog.changed:
            self.refresh()

    def licence(self) -> None:
        self._gis_dialog("licence")

    def gis_layers(self) -> None:
        self._gis_dialog("layers")

    def survey(self) -> None:
        from minecore.gui.survey import SurveyDialog  # noqa: PLC0415

        SurveyDialog(self._need_project(), self).exec()

    def geotech(self) -> None:
        from minecore.gui.geotech import GeotechDialog  # noqa: PLC0415

        GeotechDialog(self).exec()

    def qaqc(self) -> None:
        from minecore.gui.qaqc import QaqcDialog  # noqa: PLC0415

        QaqcDialog(self).exec()

    def qaqc_dup(self) -> None:
        from minecore.gui.qaqcpairs import QaqcPairsDialog  # noqa: PLC0415

        QaqcPairsDialog(self, "duplicate").exec()

    def qaqc_umpire(self) -> None:
        from minecore.gui.qaqcpairs import QaqcPairsDialog  # noqa: PLC0415

        QaqcPairsDialog(self, "umpire").exec()

    def top_cut(self) -> None:
        from minecore.gui.gradeanalysis import GradeAnalysisDialog  # noqa: PLC0415

        GradeAnalysisDialog(self, "topcut").exec()

    def contact_analysis(self) -> None:
        from minecore.gui.gradeanalysis import GradeAnalysisDialog  # noqa: PLC0415

        GradeAnalysisDialog(self, "contact").exec()

    def kna(self) -> None:
        from minecore.gui.kna import KnaDialog  # noqa: PLC0415

        KnaDialog(self._need_db(), self._need_project(), self).exec()

    def domain_boxes(self) -> None:
        from minecore.gui.explore import ExploreDialog  # noqa: PLC0415

        ExploreDialog(self, "box").exec()

    def correlation(self) -> None:
        from minecore.gui.explore import ExploreDialog  # noqa: PLC0415

        ExploreDialog(self, "correl").exec()

    def qq_plot(self) -> None:
        from minecore.gui.explore import ExploreDialog  # noqa: PLC0415

        ExploreDialog(self, "qq").exec()

    def geochem_threshold(self) -> None:
        from minecore.gui.geochem import GeochemDialog  # noqa: PLC0415

        GeochemDialog(self, "threshold").exec()

    def geochem_logratio(self) -> None:
        from minecore.gui.geochem import GeochemDialog  # noqa: PLC0415

        GeochemDialog(self, "logratio").exec()

    def geochem_pca(self) -> None:
        from minecore.gui.geochem import GeochemDialog  # noqa: PLC0415

        GeochemDialog(self, "pca").exec()

    def geochem_cluster(self) -> None:
        from minecore.gui.geochem import GeochemDialog  # noqa: PLC0415

        GeochemDialog(self, "cluster").exec()

    def cluster_compare(self) -> None:
        from minecore.gui.geochem import GeochemDialog  # noqa: PLC0415

        GeochemDialog(self, "compare").exec()

    def normal_score(self) -> None:
        from minecore.gui.variotools import VarioToolsDialog  # noqa: PLC0415

        VarioToolsDialog(self, "nscore").exec()

    def variogram_measures(self) -> None:
        from minecore.gui.variotools import VarioToolsDialog  # noqa: PLC0415

        VarioToolsDialog(self, "variogram").exec()

    def variogram_map(self) -> None:
        from minecore.gui.variotools import VarioToolsDialog  # noqa: PLC0415

        VarioToolsDialog(self, "map").exec()

    def variogram_indicator(self) -> None:
        from minecore.gui.variotools import VarioToolsDialog  # noqa: PLC0415

        VarioToolsDialog(self, "indicator").exec()

    def variogram_cross(self) -> None:
        from minecore.gui.variotools import VarioToolsDialog  # noqa: PLC0415

        VarioToolsDialog(self, "cross").exec()

    def variogram_lmc(self) -> None:
        from minecore.gui.variotools import VarioToolsDialog  # noqa: PLC0415

        VarioToolsDialog(self, "lmc").exec()

    def density(self) -> None:
        from minecore.gui.density import DensityDialog  # noqa: PLC0415

        DensityDialog(self, self.project).exec()
        self.refresh()

    def inclinometer(self) -> None:
        from minecore.gui.inclinometer import InclinometerDialog  # noqa: PLC0415

        InclinometerDialog(self).exec()

    def slope_monitor(self) -> None:
        from minecore.gui.slopemonitor import SlopeMonitorDialog  # noqa: PLC0415

        SlopeMonitorDialog(self).exec()

    def planar(self) -> None:
        from minecore.gui.planar import PlanarDialog  # noqa: PLC0415

        PlanarDialog(self).exec()

    def pillar_design(self) -> None:
        from minecore.gui.rockmass import RockMassDialog  # noqa: PLC0415

        d = RockMassDialog(self)
        d.tabs.setCurrentIndex(7)
        d.exec()

    def toppling(self) -> None:
        from minecore.gui.rockmass import RockMassDialog  # noqa: PLC0415

        d = RockMassDialog(self)
        d.tabs.setCurrentIndex(6)
        d.exec()

    def slope_geometry(self) -> None:
        from minecore.gui.rockmass import RockMassDialog  # noqa: PLC0415

        d = RockMassDialog(self)
        d.tabs.setCurrentIndex(5)
        d.exec()

    def rock_mass(self) -> None:
        from minecore.gui.rockmass import RockMassDialog  # noqa: PLC0415

        RockMassDialog(self).exec()

    def blast_predict(self) -> None:
        from minecore.gui.blastpredict import BlastPredictDialog  # noqa: PLC0415

        BlastPredictDialog(self).exec()

    def blast(self) -> None:
        from minecore.gui.blast import BlastDialog  # noqa: PLC0415

        BlastDialog(self._need_project(), self).exec()
        self.refresh()

    def bench_design(self) -> None:
        from minecore.gui.pit import BenchDesignDialog  # noqa: PLC0415

        project = self._need_project()
        dialog = BenchDesignDialog(project, self)
        if dialog.model.count() == 0:
            raise RuntimeError("Önce ocak optimizasyonunu çalıştırıp sonuçları kaydedin.")
        dialog.exec()
        self.refresh()

    def lane_cutoff(self) -> None:
        from minecore.gui.pit import CutoffDialog  # noqa: PLC0415

        dialog = CutoffDialog(self._need_project(), self)
        if dialog.model.count() == 0:
            raise RuntimeError("Önce ocak optimizasyonunu çalıştırıp sonuçları kaydedin.")
        dialog.exec()

    def optimise_pit(self) -> None:
        from minecore.gui.pit import PitDialog  # noqa: PLC0415

        project = self._need_project()
        if not block_models(project):
            raise RuntimeError("Önce bir blok modeli oluşturup tenör kestirin.")
        PitDialog(project, self).exec()
        self.refresh()

    def self_test(self) -> None:
        import tempfile  # noqa: PLC0415

        from minecore.selftest import run_steps  # noqa: PLC0415

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            with tempfile.TemporaryDirectory(prefix="minecore-selftest-") as tmp:
                steps = run_steps(Path(tmp))
        finally:
            QApplication.restoreOverrideCursor()
        failed = [s for s in steps if not s.ok]
        lines = [f"{'✓' if s.ok else '✗'} {s.name} ({s.seconds:.1f} s)" for s in steps]
        if failed:
            lines.append("\nHata ayrıntısı:\n" + failed[0].detail[-1500:])
        box = QMessageBox.warning if failed else QMessageBox.information
        box(
            self,
            "Kurulum sınaması",
            ("Bir adım başarısız oldu." if failed else "Tüm adımlar başarılı.")
            + "\n\n"
            + "\n".join(lines),
        )

    def open_sample(self) -> None:
        """Create a project from the bundled 30-hole sample (with deliberate errors)."""
        folder = QFileDialog.getExistingDirectory(self, "Örnek projenin kaydedileceği klasör")
        if not folder:
            return
        target = Path(folder) / "Ornek.mcproj"
        index = 1
        while target.exists():
            index += 1
            target = Path(folder) / f"Ornek{index}.mcproj"
        with self._busy("Örnek proje oluşturuluyor..."):
            self._set_project(Project.create(target, "Örnek"))
            import_folder(self._need_db(), SAMPLE_DIR)
            self.refresh()
        self.statusBar().showMessage(f"Örnek proje oluşturuldu: {target}")

    def guide(self) -> None:
        from minecore.gui.guide import GuideDialog  # noqa: PLC0415

        GuideDialog(self).exec()

    def about(self) -> None:
        QMessageBox.about(
            self, "MineCore", f"MineCore {__version__}\nMadencilik mühendisliği platformu."
        )

    # -- views ---------------------------------------------------------------

    def refresh(self) -> None:
        self.tree.clear()
        self.report = None
        self._scene_cache = None
        if self.project is None:
            return
        root = QTreeWidgetItem([self.project.info.name, ""])
        self.tree.addTopLevelItem(root)
        if self.db is not None:
            db_item = QTreeWidgetItem([self.db.name, ""])
            root.addChild(db_item)
            for info in self.db.tables().values():
                item = QTreeWidgetItem([f"{info.name} ({ROLE_TR[info.role]})", str(info.rows)])
                item.setData(0, Qt.ItemDataRole.UserRole, info.name)
                db_item.addChild(item)
            if self.db.tables_with_role(Role.COLLAR):
                self.report = validate(self.db)
        for name in block_models(self.project):
            model = BlockModel.open(self.project, name)
            item = QTreeWidgetItem([f"{name} (blok modeli)", f"{model.grid.blocks:,}"])
            for attr in model.attributes:
                item.addChild(QTreeWidgetItem([attr, ""]))
            root.addChild(item)
        self._add_object_items(root)
        self.tree.expandAll()
        self._fill_issues()
        self._fill_color_choices()
        self._fill_block_choices()
        self.redraw()
        if self.report is not None:
            errors = self.report.count(severity=Severity.ERROR)
            warnings = self.report.count(severity=Severity.WARNING)
            self.statusBar().showMessage(
                f"{len(self.report.holes)} kullanılabilir kuyu, {errors} hata, {warnings} uyarı"
            )

    def _add_object_items(self, root: QTreeWidgetItem) -> None:
        assert self.project is not None
        solid_list = solids.solid_names(self.project)
        if solid_list:
            k_item = QTreeWidgetItem(["Katı modeller", str(len(solid_list))])
            for k_name in solid_list:
                k_item.addChild(QTreeWidgetItem([k_name, ""]))
            root.addChild(k_item)
        clouds = pc.cloud_sizes(self.project)
        if clouds:
            c_item = QTreeWidgetItem(["Nokta bulutları", str(len(clouds))])
            for c_name, c_size in clouds.items():
                c_item.addChild(QTreeWidgetItem([c_name, f"{c_size:,}"]))
            root.addChild(c_item)
        surface_list = surfaces.surface_names(self.project)
        if surface_list:
            s_item = QTreeWidgetItem(["Yüzeyler", str(len(surface_list))])
            for s_name in surface_list:
                s_item.addChild(QTreeWidgetItem([s_name, ""]))
            root.addChild(s_item)
        variograms = load_variograms(self.project)
        if variograms:
            vg_item = QTreeWidgetItem(["Variogram modelleri", str(len(variograms))])
            for vg_name, vg in variograms.items():
                s = vg.structures[0] if vg.structures else None
                text = f"C0={vg.nugget:.3g}" + (
                    f", C1={s.sill:.3g}, a={s.ranges.major:.0f}/{s.ranges.semi:.0f}/"
                    f"{s.ranges.minor:.0f} m"
                    if s
                    else ""
                )
                vg_item.addChild(QTreeWidgetItem([vg_name, text]))
            root.addChild(vg_item)

    def _fill_issues(self) -> None:
        self.issues.setSortingEnabled(False)
        report_rows = issue_rows(self.report.issues) if self.report else []
        self.issues.setRowCount(len(report_rows))
        for row, entry in enumerate(report_rows):
            cells = [
                SEVERITY_TR[entry.severity],
                entry.code,
                entry.table,
                entry.hole,
                entry.line,
                entry.text,
            ]
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if col == 0:
                    item.setForeground(QColor(SEVERITY_COLOR[entry.severity]))
                self.issues.setItem(row, col, item)
        self.issues.setSortingEnabled(True)
        self.issues.resizeColumnsToContents()

    def _fill_color_choices(self) -> None:
        self.color_by.blockSignals(True)
        current = self.color_by.currentText()
        self.color_by.clear()
        self.color_by.addItem("(yalnız kuyu izleri)")
        if self.db is not None:
            for info in self.db.tables_with_role(Role.INTERVAL):
                for spec in info.fields:
                    if not spec.name.endswith("_coverage") and not spec.name.startswith("mid_"):
                        self.color_by.addItem(f"{info.name} / {spec.name}")
        index = self.color_by.findText(current)
        self.color_by.setCurrentIndex(max(index, 0))
        self.color_by.blockSignals(False)

    def _fill_block_choices(self) -> None:
        self.block_by.blockSignals(True)
        current = self.block_by.currentText()
        self.block_by.clear()
        self.block_by.addItem("(blok gösterme)")
        if self.project is not None:
            for name in block_models(self.project):
                model = BlockModel.open(self.project, name)
                self.block_by.addItem(f"{name} / (ızgara)")
                for attr in model.attributes:
                    self.block_by.addItem(f"{name} / {attr}")
        index = self.block_by.findText(current)
        self.block_by.setCurrentIndex(max(index, 0))
        self.block_by.blockSignals(False)

    def _show_table_item(self, item: QTreeWidgetItem) -> None:
        name = item.data(0, Qt.ItemDataRole.UserRole)
        if not name or self.db is None:
            return
        table = self.db.table(name)
        cols = [c for c in table.column_names if not c.endswith("__flag")]
        rows = min(table.num_rows, 5000)
        self.data.clear()
        self.data.setColumnCount(len(cols))
        self.data.setRowCount(rows)
        self.data.setHorizontalHeaderLabels(cols)
        for c, col in enumerate(cols):
            values = table.column(col).slice(0, rows).to_pylist()
            for r, value in enumerate(values):
                self.data.setItem(r, c, QTableWidgetItem("" if _blank(value) else _fmt(value)))
        self.tabs.setCurrentWidget(self.data)

    def section(self) -> tuple[int, float, float] | None:
        """(axis, absolute centre, width) of the active section, None in 3D."""
        axis = int(self.section_axis.currentData())
        if axis < 0:
            return None
        return axis, self.section_at.value(), self.section_width.value()

    def _data_centre(self) -> Any:
        model = self._selected_block_model()
        if model is not None:
            lo, hi = model[0].grid.bounds()
            return 0.5 * (lo + hi)
        if self.db is not None and self.report is not None:
            geo = hole_geometry(self.db, self.report)
            if geo:
                return np.mean([g.collar for g in geo.values()], axis=0)
        return None

    def _section_axis_changed(self) -> None:
        axis = int(self.section_axis.currentData())
        centre = self._data_centre()
        if axis >= 0 and centre is not None:
            model = self._selected_block_model()
            if model is not None:
                self.section_width.blockSignals(True)
                self.section_width.setValue(model[0].grid.size[axis])
                self.section_width.blockSignals(False)
            self.section_at.blockSignals(True)
            self.section_at.setValue(float(centre[axis]))
            self.section_at.blockSignals(False)
        self.redraw()

    def print_section(self) -> None:
        from minecore.plots import SectionSpec, section_plot  # noqa: PLC0415

        project = self._need_project()
        sec = self.section()
        if sec is None:
            raise RuntimeError("Önce bir kesit seçin (Kesit: kuzey-güney, doğu-batı veya plan).")
        path, _ = QFileDialog.getSaveFileName(
            self, "Kesiti kaydet", "kesit.pdf", "PDF (*.pdf);;PNG (*.png);;SVG (*.svg)"
        )
        if not path:
            return
        selected = self._selected_block_model()
        choice = self.color_by.currentText()
        drill = tuple(choice.split(" / ", 1)) if " / " in choice else None
        spec = SectionSpec(
            sec[0],
            sec[1],
            sec[2],
            model=selected[0].name if selected else None,
            attribute=selected[1] if selected else None,
            drill=(drill[0], drill[1]) if drill else None,
            surfaces=tuple(surfaces.surface_names(project)),
            solids=tuple(solids.solid_names(project)),
        )
        r = section_plot(project, spec, Path(path), db=self.db)
        QMessageBox.information(
            self,
            "Kesit",
            f"{path} yazıldı: {r.blocks:,} blok, {r.holes} sondaj, {r.samples} örnek.",
        )

    def _step_section(self, direction: int) -> None:
        if self.section() is not None:
            self.section_at.setValue(
                self.section_at.value() + direction * self.section_width.value()
            )

    def _clip(self, mesh: Any, origin: Any) -> Any:
        """Cut a mesh to the section slab (no-op in 3D)."""
        sec = self.section()
        if sec is None:
            return mesh
        axis, centre, width = sec
        normal = np.zeros(3)
        normal[axis] = 1.0
        c = centre - origin[axis]
        lo = np.zeros(3)
        lo[axis] = c - 0.5 * width
        hi = np.zeros(3)
        hi[axis] = c + 0.5 * width
        return mesh.clip(normal=-normal, origin=lo).clip(normal=normal, origin=hi)

    def _section_camera(self) -> None:
        sec = self.section()
        if sec is None:
            self.view.disable_parallel_projection()
            return
        self.view.enable_parallel_projection()
        {0: self.view.view_yz, 1: self.view.view_xz, 2: self.view.view_xy}[sec[0]]()

    # -- 3D view tools (clipping box, identify, labels) -----------------------

    def clip_box(self) -> vt.ClipBox | None:
        return self.clip_bar.box()

    def _lines(self, points: Any) -> list[Any]:
        """World polyline -> pieces inside the clipping box (all of it without a box)."""
        box = self.clip_box()
        pts = np.asarray(points, float)
        return [pts] if box is None else vt.clip_polyline(pts, box)

    def _mesh(self, vertices: Any, triangles: Any) -> tuple[Any, Any]:
        box = self.clip_box()
        if box is None:
            return np.asarray(vertices, float), np.asarray(triangles)
        return vt.clip_mesh(vertices, triangles, box)

    def scene(self) -> vt.Scene:
        """Project objects for picking, labels and the box report (cached; hidden left out)."""
        project = self._need_project()
        selected = self._selected_block_model()
        key = (selected[0].name if selected else None, frozenset(self.hidden))
        if self._scene_cache is None or self._scene_cache[0] != key:
            hidden = self.hidden
            scene = vt.Scene.load(
                project,
                db=self.db,
                report=self.report,
                model=key[0],
                surfaces=[
                    n for n in surfaces.surface_names(project) if ("surface", n) not in hidden
                ],
                solids=[n for n in solids.solid_names(project) if ("solid", n) not in hidden],
                strings=[n for n in strings.string_names(project) if ("string", n) not in hidden],
                drillholes=self.db is not None,
            )
            for kind, name in hidden:
                if kind == "hole":
                    scene.holes.pop(name, None)
            self._scene_cache = (key, scene)
        return self._scene_cache[1]

    def toggle_clip_box(self) -> None:
        bar = self.clip_bar
        if not bar.enabled.isChecked() and all(s.value() == 0.0 for s in bar.centre):
            self.fit_clip_box()
            return
        bar.enabled.setChecked(not bar.enabled.isChecked())

    def fit_clip_box(self) -> None:
        scene = self.scene()
        pts: list[Any] = [np.asarray([g.collar]) for g in scene.holes.values()]
        pts += [g.trace(10.0) for g in scene.holes.values()]
        if scene.model is not None:
            pts.append(scene.model.grid.corners())
        pts += [s.points for s in scene.surfaces.values()]
        pts += [s.vertices for s in scene.solids.values()]
        pts += [st.points for items in scene.strings.values() for st in items]
        box = vt.fit_box(pts, padding=1.0, azimuth=self.clip_bar.azimuth.value())
        self.clip_bar.set_box(box, emit=False)
        if self.clip_bar.enabled.isChecked():
            self.redraw()
        else:
            self.clip_bar.enabled.setChecked(True)

    def _density_choice(self, model: BlockModel) -> tuple[bool, str | float | None]:
        names = ["(tonaj yok)", *model.attributes, "Sabit değer..."]
        item, ok = QInputDialog.getItem(
            self, "Kutu raporu", "Tonaj için yoğunluk (t/m3):", names, 0, False
        )
        if not ok:
            return False, None
        if item == "Sabit değer...":
            value, ok = QInputDialog.getDouble(
                self, "Kutu raporu", "Yoğunluk (t/m3):", 2.7, 0.001, 100.0, 3
            )
            return ok, value
        return True, None if item == "(tonaj yok)" else item

    def clip_report(
        self, density: str | float | None = None, *, ask: bool = True
    ) -> vt.BoxReport | None:
        """Box report of the current box (also when the box is switched off)."""
        scene = self.scene()
        box = self.clip_bar.current()
        drill: list[tuple[str, str]] = []
        choice = self.color_by.currentText()
        if " / " in choice:
            table, fld = choice.split(" / ", 1)
            if table in scene.intervals and fld in scene.intervals[table].numeric:
                drill.append((table, fld))
        selected = self._selected_block_model()
        attribute = selected[1] if selected else None
        if ask and selected is not None and attribute is not None:
            ok, density = self._density_choice(selected[0])
            if not ok:
                return None
        with self._busy("Kutu raporu hesaplanıyor..."):
            report = vt.box_report(scene, box, drill=drill, attribute=attribute, density=density)
        self.box_report_dialog = view3d.BoxReportDialog(scene, report, self)
        self.box_report_dialog.show()
        return report

    def _handles(self, on: bool) -> None:
        if not hasattr(self.view, "add_box_widget"):
            return
        self.view.clear_box_widgets()
        if not on:
            return
        if self.clip_bar.azimuth.value() != 0.0:
            self.clip_bar.azimuth.setValue(0.0)
        if not self.clip_bar.enabled.isChecked():
            self.fit_clip_box()
        corners = self.clip_bar.current().corners() - self._origin
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        bounds = [lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]]

        def moved(box_mesh: Any) -> None:
            b = np.asarray(box_mesh.bounds, float)
            world_lo = np.array([b[0], b[2], b[4]]) + self._origin
            world_hi = np.array([b[1], b[3], b[5]]) + self._origin
            self.clip_bar.set_box(vt.ClipBox.from_bounds(world_lo, world_hi))

        self.view.add_box_widget(
            moved, bounds=bounds, factor=1.0, rotation_enabled=False, color="#ffffff"
        )

    def _picked(self, point: Any) -> None:
        if point is None or self.project is None:
            return
        world = np.asarray(point, float) + self._origin
        self._guard(lambda: self.identify_point(world))

    def identify_point(self, world: Any) -> list[vt.Hit]:
        """Show every object near a world point in the selection panel."""
        p = np.asarray(world, float).reshape(3)
        hits = vt.identify(self.scene(), p, self.selection.tolerance.value())
        self.selection.show_hits((float(p[0]), float(p[1]), float(p[2])), hits)
        self.selection_dock.show()
        if hasattr(self.view, "add_mesh"):
            import pyvista as pv  # noqa: PLC0415

            marker = pv.PolyData((p - self._origin)[None, :])
            self.view.add_mesh(
                marker, color="#ff4081", point_size=14, render_points_as_spheres=True, name="pick"
            )
            self.view.render()
        first = f"{view3d.KIND_TR.get(hits[0].kind, hits[0].kind)} {hits[0].name}" if hits else "-"
        self.statusBar().showMessage(f"{len(hits)} nesne bulundu; en yakın: {first}")
        return hits

    def identify_dialog(self) -> None:
        self._need_project()
        text, ok = QInputDialog.getText(
            self, "Nesne tanımla", "Nokta X Y Z (3B görünümde çift tıklamak da olur):"
        )
        if not ok or not text.strip():
            return
        values = [float(v.replace(",", ".")) for v in text.replace(";", " ").split()]
        if len(values) != 3:
            raise ValueError("Üç değer girin: X Y Z")
        self.identify_point(values)

    def _centre_box_on_pick(self) -> None:
        if self.selection.point is None:
            return
        cur = self.clip_bar.current()
        self.clip_bar.set_box(vt.ClipBox(self.selection.point, cur.size, cur.azimuth), emit=False)
        if self.clip_bar.enabled.isChecked():
            self.redraw()
        else:
            self.clip_bar.enabled.setChecked(True)

    def hide_object(self, kind: str, name: str) -> None:
        if kind == "block":
            self.block_by.setCurrentIndex(0)
            return
        self.hidden.add((kind, name))
        self.statusBar().showMessage(f"{view3d.KIND_TR.get(kind, kind)} {name} gizlendi.")
        self.redraw()

    def show_all_objects(self) -> None:
        self.hidden.clear()
        self.redraw()

    def edit_labels(self) -> None:
        self._need_project()
        selected = self._selected_block_model()
        attrs = list(selected[0].attributes) if selected is not None else []
        dialog = view3d.LabelDialog(view3d.interval_choices(self), attrs, self.label_options, self)
        self.label_dialog = dialog

        def write() -> None:
            path, _ = QFileDialog.getSaveFileName(
                dialog, "Etiketleri kaydet", "etiketler.dxf", "DXF (*.dxf);;CSV (*.csv)"
            )
            if path:
                opts, height = dialog.options(), dialog.text_height.value()
                self._guard(lambda: self.write_labels(opts, Path(path), height))

        dialog.write_button.clicked.connect(write)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self.label_options = None if dialog.cleared else dialog.options()
        self.redraw()

    def current_labels(self, options: vt.LabelOptions) -> tuple[list[vt.Label], list[str]]:
        """Labels as the view shows them: inside the clipping box and the section slab."""
        keep = self._shown_blocks if options.block_attribute else None
        labels, notes = vt.make_labels(self.scene(), options, self.clip_box(), keep)
        sec = self.section()
        if sec is not None and labels:
            near = in_slab(np.array([lb.position for lb in labels]), *sec)
            labels = [lb for lb, k in zip(labels, near, strict=True) if k]
        return labels, notes

    def write_labels(self, options: vt.LabelOptions, path: Path, height: float = 2.5) -> int:
        labels, _ = self.current_labels(options)
        view3d.write_labels(labels, path, height)
        self.statusBar().showMessage(f"{path}: {len(labels)} etiket yazıldı.")
        return len(labels)

    def _draw_labels(self) -> None:
        if self.label_options is None or self.project is None:
            return
        labels, notes = self.current_labels(self.label_options)
        for layer, colour in LABEL_COLOURS.items():
            group = [lb for lb in labels if lb.layer == layer]
            if not group:
                continue
            self.view.add_point_labels(
                np.array([lb.position for lb in group]) - self._origin,
                [lb.text for lb in group],
                font_size=10 if layer in ("hole", "object") else 9,
                point_size=4,
                show_points=layer in ("hole", "depth"),
                text_color=colour,
                shape_opacity=0.0,
                always_visible=True,
                name=f"labels_{layer}",
            )
        if notes:
            self.statusBar().showMessage("; ".join(notes))

    def _draw_box(self) -> None:
        import pyvista as pv  # noqa: PLC0415

        box = self.clip_box()
        if box is None:
            return
        edges = [pv.lines_from_points(e - self._origin) for e in box.edges()]
        self.view.add_mesh(pv.merge(edges), color="#ffffff", line_width=1, opacity=0.6)

    def redraw(self) -> None:
        if not hasattr(self.view, "add_mesh"):
            return
        self.view.clear()
        self.view.add_axes()
        self._shown_blocks = None
        geometry = (
            hole_geometry(self.db, self.report)
            if self.db is not None and self.report is not None
            else {}
        )
        geometry = {h: g for h, g in geometry.items() if ("hole", h) not in self.hidden}
        model = self._selected_block_model()
        if geometry:
            origin = np.mean([g.collar for g in geometry.values()], axis=0)
        elif model is not None:
            origin = np.asarray(model[0].grid.origin)
        elif self.project is not None and self._has_objects():
            origin = self._object_origin()
        else:
            self.view.render()
            return
        self._origin = np.asarray(origin, float)
        if model is not None:
            self._draw_blocks(model[0], model[1], origin)
        self._draw_surfaces(origin)
        self._draw_box()
        if geometry:
            self._draw_holes(geometry, origin)
        self._draw_labels()
        self._section_camera()
        self.view.reset_camera()
        self.view.render()

    def _draw_holes(self, geometry: dict[str, Any], origin: Any) -> None:
        import pyvista as pv  # noqa: PLC0415

        traces = [
            pv.lines_from_points(piece - origin)
            for g in geometry.values()
            for piece in self._lines(g.trace())
        ]
        if traces:
            trace_mesh = self._clip(pv.merge(traces), origin)
            if trace_mesh.n_points:
                self.view.add_mesh(trace_mesh, color="#9e9e9e", line_width=2)
        collars = np.array([g.collar for g in geometry.values()])
        names = list(geometry)
        near = np.ones(len(collars), bool)
        sec = self.section()
        if sec is not None:
            near &= in_slab(collars, *sec)
        box = self.clip_box()
        if box is not None:
            near &= box.contains(collars)
        collars, names = collars[near], [n for n, k in zip(names, near, strict=True) if k]
        if len(collars) and self.label_options is None:
            self.view.add_point_labels(
                collars - origin,
                names,
                font_size=10,
                point_size=6,
                text_color="white",
                shape_opacity=0.0,
                always_visible=True,
            )
        elif len(collars) and not self.label_options.hole_names:  # type: ignore[union-attr]
            self.view.add_points(collars - origin, color="white", point_size=6)
        choice = self.color_by.currentText()
        if " / " in choice:
            table_name, field_name = choice.split(" / ", 1)
            self._draw_intervals(geometry, table_name, field_name, origin)

    def _has_objects(self) -> bool:
        assert self.project is not None
        return bool(
            pc.cloud_names(self.project)
            or surfaces.surface_names(self.project)
            or solids.solid_names(self.project)
            or strings.string_names(self.project)
        )

    def _object_origin(self) -> Any:
        assert self.project is not None
        for name in surfaces.surface_names(self.project):
            return surfaces.load_surface(self.project, name).points.mean(axis=0)
        for name in solids.solid_names(self.project):
            return solids.load_solid(self.project, name).vertices.mean(axis=0)
        for name in pc.cloud_names(self.project):
            return pc.load_cloud(self.project, name).xyz.mean(axis=0)
        for name in strings.string_names(self.project):
            return strings.load_strings(self.project, name)[0].points.mean(axis=0)
        return np.zeros(3)

    def _draw_surfaces(self, origin: Any) -> None:  # noqa: PLR0912 - one pass per layer
        import pyvista as pv  # noqa: PLC0415

        if self.project is None:
            return
        for name in surfaces.surface_names(self.project):
            if ("surface", name) in self.hidden:
                continue
            surface = surfaces.load_surface(self.project, name)
            v, tri = self._mesh(surface.points, surface.triangles())
            if not len(tri):
                continue
            faces = np.column_stack([np.full(len(tri), 3), tri]).ravel()
            mesh = pv.PolyData(v - origin, faces=faces)
            self._add_surface_mesh(mesh, origin, color="#8d6e63", opacity=0.45, show_edges=False)
        for name in strings.string_names(self.project):
            if ("string", name) in self.hidden:
                continue
            for st in strings.load_strings(self.project, name):
                pts = st.points
                if st.closed:
                    pts = np.vstack([pts, pts[:1]])
                for piece in self._lines(pts):
                    line = self._clip(pv.lines_from_points(piece - origin), origin)
                    if line.n_points:
                        self.view.add_mesh(line, color="#ffeb3b", line_width=2)
        for name in solids.solid_names(self.project):
            if ("solid", name) in self.hidden:
                continue
            solid = solids.load_solid(self.project, name)
            v, tri = self._mesh(solid.vertices, solid.triangles)
            if not len(tri):
                continue
            faces = np.column_stack([np.full(len(tri), 3), tri]).ravel()
            mesh = pv.PolyData(v - origin, faces=faces)
            self._add_surface_mesh(
                mesh, origin, color="#26a69a", opacity=0.35, show_edges=True, edge_color="#004d40"
            )
        for name in pc.cloud_names(self.project):
            if ("cloud", name) not in self.hidden:
                self._draw_cloud(name, origin)

    def _draw_cloud(self, name: str, origin: Any) -> None:
        """Points coloured by deviation (dz), colour (RGB) or elevation; at most
        CLOUD_DRAW_LIMIT points are drawn (an even random sample)."""
        import pyvista as pv  # noqa: PLC0415

        assert self.project is not None
        cloud = pc.load_cloud(self.project, name)
        keep = np.ones(len(cloud), bool)
        sec = self.section()
        if sec is not None:
            keep &= in_slab(cloud.xyz, *sec)
        box = self.clip_box()
        if box is not None:
            keep &= box.contains(cloud.xyz)
        idx = np.flatnonzero(keep)
        if len(idx) > CLOUD_DRAW_LIMIT:
            idx = np.sort(np.random.default_rng(0).choice(idx, CLOUD_DRAW_LIMIT, replace=False))
        if not len(idx):
            return
        mesh = pv.PolyData(cloud.xyz[idx] - origin)
        style: dict[str, Any] = {"point_size": 3, "name": f"cloud_{name}"}
        if "dz" in cloud.attributes:
            dz = np.asarray(cloud.attributes["dz"], float)[idx]
            mesh["sapma dz (m)"] = dz
            finite = np.abs(dz[np.isfinite(dz)])
            lim = float(np.percentile(finite, 98)) if len(finite) else 1.0
            style.update(scalars="sapma dz (m)", cmap="RdBu_r", clim=(-lim, lim), nan_color="gray")
        elif cloud.has_rgb:
            rgb = np.column_stack(
                [np.asarray(cloud.attributes[c], float)[idx] for c in ["red", "green", "blue"]]
            )
            rgb = rgb / (65535.0 if rgb.max() > 255 else 255.0)
            mesh["rgb"] = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
            style.update(scalars="rgb", rgb=True)
        else:
            mesh["kot (m)"] = cloud.xyz[idx, 2]
            style.update(scalars="kot (m)", cmap="gist_earth")
        self.view.add_mesh(mesh, **style)

    def _add_surface_mesh(self, mesh: Any, origin: Any, **style: Any) -> None:
        """Whole mesh in 3D; in a section, its intersection line with the section plane."""
        sec = self.section()
        if sec is None:
            self.view.add_mesh(mesh, **style)
            return
        axis, centre, _ = sec
        normal = np.zeros(3)
        normal[axis] = 1.0
        at = np.zeros(3)
        at[axis] = centre - origin[axis]
        line = mesh.slice(normal=normal, origin=at)
        if line.n_points:
            self.view.add_mesh(line, color=style.get("color", "white"), line_width=3)

    def _selected_block_model(self) -> tuple[BlockModel, str | None] | None:
        choice = self.block_by.currentText()
        if self.project is None or " / " not in choice:
            return None
        name, attr = choice.split(" / ", 1)
        try:
            model = BlockModel.open(self.project, name)
        except Exception:
            return None
        return model, (None if attr == "(ızgara)" else attr)

    def _draw_blocks(self, model: BlockModel, attr: str | None, origin: Any) -> None:
        grid = model.grid
        image = block_mesh(grid, origin)
        if attr is None:
            self.view.add_mesh(image.outline(), color="#ffca28", line_width=2)
            return
        # Cell order of ImageData is i fastest, then j, then k: same as the model.
        values = model.values(attr)
        image.cell_data[attr] = values
        cutoff = self.block_cutoff.value()
        keep = np.isfinite(values) & (values >= cutoff)
        sec = self.section()
        if sec is not None:
            keep &= in_slab(grid.centroids(), *sec)
        box = self.clip_box()
        if box is not None:
            keep &= box.contains(grid.centroids())
        self._shown_blocks = keep
        self.view.add_mesh(image.outline(), color="#757575", line_width=1)
        if not keep.any():
            self.statusBar().showMessage(f"{attr}: sınır tenör üstünde blok yok.")
            return
        shown = image.extract_cells(keep)
        if sec is not None:
            # Flat section through the block centres so drillholes are not hidden.
            normal = np.zeros(3)
            normal[sec[0]] = 1.0
            at = np.zeros(3)
            at[sec[0]] = sec[1] - origin[sec[0]]
            flat = shown.slice(normal=normal, origin=at)
            shown = flat if flat.n_cells else shown
        finite = values[np.isfinite(values)]
        lo = max(float(np.nanpercentile(finite, 2)), cutoff)
        hi = float(np.nanpercentile(finite, 98))
        self.view.add_mesh(
            shown,
            scalars=attr,
            cmap="turbo",
            clim=(lo, hi if hi > lo else lo + 1.0),
            show_edges=grid.blocks <= 200_000,
            edge_color="#202020",
            scalar_bar_args={"title": attr},
        )
        self.statusBar().showMessage(f"{attr}: {int(keep.sum()):,} blok ≥ {cutoff:g} gösteriliyor.")

    def _draw_intervals(
        self, geometry: dict[str, Any], table_name: str, field_name: str, origin: Any
    ) -> None:
        import pyvista as pv  # noqa: PLC0415

        assert self.db is not None
        assert self.report is not None
        info = self.db.table_info(table_name)
        table = self.db.table(table_name)
        usable = self.report.usable[table_name]
        ids = table.column("hole_id").to_pylist()
        start = table.column("from").to_numpy()
        end = table.column("to").to_numpy()
        spec = next(f for f in info.fields if f.name == field_name)
        raw = table.column(field_name)
        numeric = spec.type is FieldType.NUMERIC
        values = (
            np.asarray(raw.to_numpy(zero_copy_only=False), float)
            if numeric
            else raw.cast("string").to_pylist()
        )
        points: list[Any] = []
        lines: list[int] = []
        scalars: list[Any] = []
        sec = self.section()
        for i, hole in enumerate(ids):
            if not usable[i] or hole not in geometry:
                continue
            ends = geometry[hole].at(np.array([start[i], end[i]]))
            if sec is not None and not in_slab(ends.mean(axis=0, keepdims=True), *sec)[0]:
                continue
            for piece in self._lines(ends):
                local = piece[[0, -1]] - origin
                base = len(points)
                points.extend(local)
                lines.extend([2, base, base + 1])
                scalars.append(values[i])
        if not points:
            return
        mesh = pv.PolyData(np.array(points), lines=np.array(lines))
        if numeric:
            mesh.cell_data[field_name] = np.array(scalars, float)
            finite = np.isfinite(mesh.cell_data[field_name])
            hi = (
                float(np.nanpercentile(mesh.cell_data[field_name][finite], 97))
                if finite.any()
                else 1.0
            )
            self.view.add_mesh(
                mesh,
                scalars=field_name,
                cmap="turbo",
                clim=(0, hi or 1.0),
                line_width=8,
                nan_color="#555555",
                scalar_bar_args={"title": field_name},
            )
        else:
            codes = sorted({str(v) for v in scalars})
            mesh.cell_data[field_name] = np.array([codes.index(str(v)) for v in scalars])
            self.view.add_mesh(
                mesh,
                scalars=field_name,
                cmap="tab20",
                line_width=8,
                categories=True,
                annotations=dict(enumerate(codes)),
                scalar_bar_args={"title": field_name},
            )

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        self._watch.stop()
        if self.project is not None:
            self.project.close()
            self.project = None
        if hasattr(self.view, "close"):
            self.view.close()
        super().closeEvent(event)


def _blank(value: object) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _windows_taskbar_identity() -> None:
    """Give the process its own taskbar identity so Windows shows the MineCore icon."""
    if sys.platform == "win32":
        import ctypes  # noqa: PLC0415

        with contextlib.suppress(Exception):
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MineCore.Workbench")


def main() -> int:
    _windows_taskbar_identity()
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("MineCore")
    QApplication.setWindowIcon(QIcon(str(ICON_PATH)))
    window = MainWindow()
    window.show()
    QTimer.singleShot(0, window.warm_up)
    if len(sys.argv) > 1 and sys.argv[1].endswith(".mcproj"):
        window._guard(lambda: window._set_project(Project.open(sys.argv[1])))
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
