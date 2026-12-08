"""GIS layers and licence boundary dialog (OC17, OC18).

Tab "CBS katmanları": import a Shapefile / GeoPackage / KML / GeoJSON layer as
a string set, export string sets, drillholes and surface outlines.
Tab "Ruhsat": licence from corner coordinates (ED50 UTM or ITRF96 TM) or a GIS
polygon, its areas, the corners in another CRS, and the boundary check.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from minecore import gis, solids, strings, surfaces
from minecore import licence as lc
from minecore.cli_gis import licence_from_file
from minecore.gui.layout import fit_to_screen
from minecore.gui.resource import _row, _spin
from minecore.io.dxf import Polyline, write_dxf
from minecore.project import Project

GIS_FILTER = "CBS katmanı (*.shp *.gpkg *.kml *.geojson *.json)"
# Common licence systems in Turkey; any EPSG code or PROJ text may be typed.
CRS_CHOICES = [
    "EPSG:23035  ED50 / UTM 35N (6°)",
    "EPSG:23036  ED50 / UTM 36N (6°)",
    "EPSG:23037  ED50 / UTM 37N (6°)",
    "EPSG:23038  ED50 / UTM 38N (6°)",
    "EPSG:5253  TUREF (ITRF96) / TM27 (3°)",
    "EPSG:5254  TUREF (ITRF96) / TM30 (3°)",
    "EPSG:5255  TUREF (ITRF96) / TM33 (3°)",
    "EPSG:5256  TUREF (ITRF96) / TM36 (3°)",
    "EPSG:5257  TUREF (ITRF96) / TM39 (3°)",
    "EPSG:5258  TUREF (ITRF96) / TM42 (3°)",
    "EPSG:5259  TUREF (ITRF96) / TM45 (3°)",
    "EPSG:4326  WGS 84 enlem/boylam",
]
ORDERS = {
    "Otomatik (değerlerden anlaşılıyorsa)": "auto",
    "Y (sağa) önce, X (yukarı) sonra": "yx",
    "X (yukarı) önce, Y (sağa) sonra": "xy",
}
HEADERS = [
    "Tür",
    "Nesne",
    "Durum",
    "Sınıra mesafe m",
    "Dışarıdaki uzunluk m",
    "Dışarıdaki alan m²",
    "Dışarıdaki hacim m³",
    "Dışarıdaki adet",
    "Yakın adet",
    "Dışarıdaki ton",
    "Not",
]


def _crs_box(default: str = "", allow_project: bool = True) -> QComboBox:
    box = QComboBox()
    box.setEditable(True)
    if allow_project:
        box.addItem("")
    box.addItems(CRS_CHOICES)
    box.setCurrentText(default)
    return box


def _crs_text(box: QComboBox) -> str | None:
    text = box.currentText().strip()
    return text.split()[0] if text else None


def _checklist(names: list[str], checked: bool = False) -> QListWidget:
    from PySide6.QtCore import Qt  # noqa: PLC0415

    w = QListWidget()
    for n in names:
        w.addItem(n)
        item = w.item(w.count() - 1)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
    w.setMaximumHeight(110)
    return w


def _checked(w: QListWidget) -> list[str]:
    from PySide6.QtCore import Qt  # noqa: PLC0415

    return [
        w.item(i).text()
        for i in range(w.count())
        if w.item(i).checkState() == Qt.CheckState.Checked
    ]


class GisDialog(QDialog):
    def __init__(self, project: Project, parent: QWidget, tab: str = "layers") -> None:
        super().__init__(parent)
        self.setWindowTitle("CBS katmanları ve ruhsat sınırı")
        fit_to_screen(self, 1000, 720)
        self.project = project
        self.changed = False
        self.tabs = QTabWidget()
        QVBoxLayout(self).addWidget(self.tabs)
        self.tabs.addTab(self._layers_tab(), "CBS katmanları")
        self.tabs.addTab(self._licence_tab(), "Ruhsat")
        self.tabs.setCurrentIndex(1 if tab == "licence" else 0)

    def _guard(self, slot: Callable[[], None]) -> Callable[[], None]:
        def run() -> None:
            try:
                slot()
            except Exception as exc:
                QMessageBox.critical(self, "CBS ve ruhsat", str(exc))

        return run

    # -- layers -------------------------------------------------------------------------

    def _layers_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(QLabel("<b>İçe aktar</b> (çizgiler ve poligonlar çizgi seti olur)"))
        form = QFormLayout()
        lay.addLayout(form)
        self.i_file = QLineEdit()
        pick = QPushButton("Seç...")
        pick.clicked.connect(self._pick_input)
        self.i_layer = QComboBox()
        self.i_crs = _crs_box()
        self.i_crs.setToolTip("Boş: dosyanın kendi koordinat sistemi (.prj, GeoPackage, KML)")
        self.i_asis = QCheckBox("Koordinatlar zaten proje koordinatı (dönüşüm yok)")
        self.i_field = QComboBox()
        self.i_name = QLineEdit("cbs")
        form.addRow("Dosya", _row(self.i_file, pick))
        form.addRow("GeoPackage katmanı", self.i_layer)
        form.addRow("Dosyanın koordinat sistemi", self.i_crs)
        form.addRow("", self.i_asis)
        form.addRow("Katman adı alanı", self.i_field)
        form.addRow("Çizgi seti adı", self.i_name)
        run = QPushButton("İçe aktar")
        run.clicked.connect(self._guard(self.import_layer))
        lay.addWidget(run)

        lay.addWidget(QLabel("<b>Dışa aktar</b>"))
        form2 = QFormLayout()
        lay.addLayout(form2)
        self.e_strings = _checklist(strings.string_names(self.project))
        self.e_surfaces = _checklist(surfaces.surface_names(self.project))
        self.e_collars = QCheckBox("Kuyu ağızları (nokta)")
        self.e_traces = QCheckBox("Kuyu izleri (çizgi)")
        self.e_crs = _crs_box()
        self.e_crs.setToolTip("Boş: proje koordinat sistemi. KML her zaman WGS 84 yazılır.")
        self.e_poly = QCheckBox("Kapalı çizgiler poligon olsun (iç içe olanlar delik)")
        self.e_poly.setChecked(True)
        form2.addRow("Çizgi setleri", self.e_strings)
        form2.addRow("Yüzey sınırları", self.e_surfaces)
        form2.addRow("Sondaj", _row(self.e_collars, self.e_traces))
        form2.addRow("Çıktı koordinat sistemi", self.e_crs)
        form2.addRow("", self.e_poly)
        exp = QPushButton("Dışa aktar (SHP, GPKG, KML, GeoJSON)...")
        exp.clicked.connect(self._guard(self.export_layer))
        lay.addWidget(exp)
        self.l_result = QPlainTextEdit()
        self.l_result.setReadOnly(True)
        lay.addWidget(self.l_result)
        return w

    def _pick_input(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "CBS katmanı", "", GIS_FILTER)
        if not path:
            return
        self.i_file.setText(path)
        self.i_name.setText(Path(path).stem)
        self.i_layer.clear()
        self.i_field.clear()
        self.i_field.addItem("")
        try:
            from minecore.io import gis as g  # noqa: PLC0415

            if g.file_format(path) == "gpkg":
                self.i_layer.addItems(g.gpkg_layers(Path(path)))
            layer = g.read_layer(path, self.i_layer.currentText() or None)
            fields = sorted({k for f in layer.features for k in f.attributes})
            self.i_field.addItems(fields)
            crs = "yok" if layer.crs is None else gis.file_crs(layer, None).describe()  # type: ignore[union-attr]
            self.l_result.setPlainText(
                f"{len(layer.features)} nesne, koordinat sistemi: {crs}\nAlanlar: "
                + ", ".join(fields)
            )
        except Exception as exc:
            self.l_result.setPlainText(str(exc))

    def import_layer(self) -> None:
        r = gis.import_layer(
            self.project,
            self.i_file.text(),
            self.i_name.text().strip() or "cbs",
            layer=self.i_layer.currentText() or None,
            crs=_crs_text(self.i_crs),
            as_is=self.i_asis.isChecked(),
            layer_field=self.i_field.currentText() or None,
        )
        self.changed = True
        lines = [f"{r.name}: {r.strings} çizgi ({r.lines} açık, {r.rings} kapalı)", *r.operation]
        lines += [f"not: {n}" for n in r.notes]
        self.l_result.setPlainText("\n".join(lines))

    def export_layer(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "CBS katmanı",
            "",
            "Shapefile (*.shp);;GeoPackage (*.gpkg);;KML (*.kml);;GeoJSON (*.geojson)",
        )
        if not path:
            return
        lines = gis.export_layer(
            self.project,
            path,
            string_sets=_checked(self.e_strings),
            collars=self.e_collars.isChecked(),
            traces=self.e_traces.isChecked(),
            surfaces=_checked(self.e_surfaces),
            crs=_crs_text(self.e_crs),
            polygons=self.e_poly.isChecked(),
        )
        self.l_result.setPlainText("\n".join(lines))

    # -- licence ------------------------------------------------------------------------

    def _licence_tab(self) -> QWidget:  # noqa: PLR0915 - one widget per line
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(
            QLabel(
                "<b>Ruhsat sınırı</b>: köşe koordinatları (nokta, Y, X) veya "
                "CBS dosyasındaki poligon"
            )
        )
        form = QFormLayout()
        lay.addLayout(form)
        self.r_name = QLineEdit("ruhsat")
        self.r_number = QLineEdit()
        self.r_file = QLineEdit()
        pick = QPushButton("Seç...")
        pick.clicked.connect(self._pick_corners)
        self.r_crs = _crs_box("EPSG:23036  ED50 / UTM 36N (6°)")
        self.r_order = QComboBox()
        self.r_order.addItems(list(ORDERS))
        self.r_step = _spin(10.0, 0.1, 1000.0, 1.0, 1)
        form.addRow("Ruhsat adı / numarası", _row(self.r_name, self.r_number))
        form.addRow("Köşe listesi veya CBS dosyası", _row(self.r_file, pick))
        form.addRow("Köşelerin koordinat sistemi", self.r_crs)
        form.addRow("Sütun sırası", self.r_order)
        form.addRow("Kenar sıklaştırma aralığı (m)", self.r_step)
        imp = QPushButton("Ruhsatı kaydet ve alanını hesapla")
        imp.clicked.connect(self._guard(self.import_licence))
        lay.addWidget(imp)

        lay.addWidget(QLabel("<b>Kontrol</b>: tasarım, kazı, kuyu ve bloklar ruhsat içinde mi?"))
        form2 = QFormLayout()
        lay.addLayout(form2)
        self.k_licence = QComboBox()
        self.k_licence.addItems(lc.licence_names(self.project))
        self.k_safety = _spin(0.0, 0.0, 10000.0, 1.0, 2)
        self.k_safety.setToolTip("Sınıra en az bu kadar uzak olmalı (kullanıcı değeri).")
        self.k_strings = _checklist(strings.string_names(self.project), checked=True)
        self.k_surfaces = _checklist(surfaces.surface_names(self.project))
        self.k_solids = _checklist(solids.solid_names(self.project), checked=True)
        self.k_holes = QCheckBox("Kuyular (ağız ve sapmalı iz)")
        self.k_holes.setChecked(True)
        self.k_model = QComboBox()
        self.k_model.addItem("")
        self.k_model.addItems([r.name for r in self.project.objects("block_model")])
        self.k_select = QLineEdit()
        self.k_select.setPlaceholderText("ör. pit (sıfır olmayan bloklar)")
        self.k_density = QLineEdit()
        self.k_density.setPlaceholderText("öznitelik adı veya sabit, ör. 2.7")
        convert = QPushButton("Köşeleri başka sistemde göster...")
        convert.clicked.connect(self._guard(self.show_corners))
        form2.addRow("Ruhsat", _row(self.k_licence, convert))
        form2.addRow("Sınır emniyet mesafesi (m)", self.k_safety)
        form2.addRow("Çizgi setleri", self.k_strings)
        form2.addRow("Yüzeyler (sınır çizgisi)", self.k_surfaces)
        form2.addRow("Katılar", self.k_solids)
        form2.addRow("", self.k_holes)
        form2.addRow(
            "Blok modeli / seçim / yoğunluk", _row(self.k_model, self.k_select, self.k_density)
        )
        run = QPushButton("Kontrol et")
        run.clicked.connect(self._guard(self.run_check))
        dxf = QPushButton("Ruhsatı ve dışarı taşan parçaları DXF yaz...")
        dxf.clicked.connect(self._guard(self.write_check_dxf))
        lay.addLayout(_row(run, dxf))
        self.k_summary = QLabel("")
        self.k_summary.setWordWrap(True)
        lay.addWidget(self.k_summary)
        self.k_table = QTableWidget(0, len(HEADERS))
        self.k_table.setHorizontalHeaderLabels(HEADERS)
        lay.addWidget(self.k_table, 1)
        self._last: lc.CheckResult | None = None
        return w

    def _pick_corners(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Ruhsat köşeleri", "", f"Köşe listesi (*.txt *.csv);;{GIS_FILTER}"
        )
        if path:
            self.r_file.setText(path)

    def import_licence(self) -> None:
        path = self.r_file.text().strip()
        if not path:
            raise ValueError("Köşe listesi veya CBS dosyası seçin.")
        crs = _crs_text(self.r_crs)
        labels = None
        if Path(path).suffix.lower() in (".shp", ".gpkg", ".kml", ".geojson", ".json"):
            corners, crs = licence_from_file(self.project, path, crs, None, 1)
        else:
            labels, values = lc.read_corners(path)
            corners = lc.east_north(values, ORDERS[self.r_order.currentText()])  # type: ignore[arg-type]
        lic = lc.make_licence(
            self.project,
            self.r_name.text(),
            np.asarray(corners),
            crs=crs,
            labels=labels,
            number=self.r_number.text(),
            step=self.r_step.value(),
        )
        lc.save_licence(self.project, lic)
        self.changed = True
        if self.k_licence.findText(lic.name) < 0:
            self.k_licence.addItem(lic.name)
        self.k_licence.setCurrentText(lic.name)
        self.k_summary.setText("<br>".join(lic.describe()))

    def show_corners(self) -> None:
        lic = lc.load_licence(self.project, self.k_licence.currentText())
        target = "EPSG:5254" if lic.crs and "ED50" in lic.crs.name else "EPSG:23036"
        from PySide6.QtWidgets import QInputDialog  # noqa: PLC0415

        text, ok = QInputDialog.getItem(
            self,
            "Köşeler",
            "Koordinat sistemi",
            CRS_CHOICES,
            CRS_CHOICES.index(next(c for c in CRS_CHOICES if c.startswith(target))),
            True,
        )
        if not ok:
            return
        pts, op = lc.corners_in(lic, text.split()[0])
        rows = [
            f"{lab}\tY={e:,.3f}\tX={n:,.3f}" for lab, (e, n) in zip(lic.labels, pts, strict=True)
        ]
        QMessageBox.information(self, "Köşeler", "\n".join([*op, "", *rows]))

    def run_check(self) -> None:
        text = self.k_density.text().strip()
        density: str | float | None = text or None
        if text:
            with contextlib.suppress(ValueError):
                density = float(text.replace(",", "."))
        r = lc.check(
            self.project,
            self.k_licence.currentText(),
            safety=self.k_safety.value(),
            model=self.k_model.currentText() or None,
            select=self.k_select.text().strip() or None,
            density=density,
            surfaces=_checked(self.k_surfaces),
            solids=_checked(self.k_solids),
            strings=_checked(self.k_strings),
            drillholes=self.k_holes.isChecked(),
        )
        self._last = r
        out = sum(i.status == "outside" for i in r.items)
        near = sum(i.status == "near" for i in r.items)
        self.k_summary.setText(
            f"{len(r.items)} nesne denetlendi: <b>{out} dışarıda</b>, {near} sınıra yakın "
            f"(emniyet mesafesi {r.safety:g} m)." + "".join(f"<br>not: {n}" for n in r.notes)
        )
        self.k_table.setRowCount(len(r.items))
        for k, i in enumerate(r.items):
            vals = [
                lc.KIND_TR.get(i.kind, i.kind),
                i.name,
                lc.STATUS_TR[i.status],
                f"{i.clearance:,.2f}",
                f"{i.length_outside:,.2f}",
                f"{i.area_outside:,.1f}",
                f"{i.volume_outside:,.1f}",
                str(i.count_outside),
                str(i.count_near),
                f"{i.tonnes_outside:,.0f}",
                i.detail,
            ]
            for j, v in enumerate(vals):
                self.k_table.setItem(k, j, QTableWidgetItem(v))
        self.k_table.resizeColumnsToContents()

    def write_check_dxf(self) -> None:
        if self._last is None:
            self.run_check()
        assert self._last is not None
        path, _ = QFileDialog.getSaveFileName(self, "DXF", "", "DXF (*.dxf)")
        if not path:
            return
        lic = lc.load_licence(self.project, self._last.licence)
        z = np.zeros((len(lic.ring), 1))
        polys = [Polyline("RUHSAT", np.hstack([lic.ring, z]), closed=True)]
        polys += [Polyline("RUHSAT_DISI", p, closed=False) for p in self._last.outside_pieces]
        write_dxf(Path(path), polylines=polys)
        self.k_summary.setText(self.k_summary.text() + f"<br>{path}: {len(polys)} çizgi")
