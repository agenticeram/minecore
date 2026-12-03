"""Point cloud dialog: LAS/LAZ/XYZ in and out, crop, outliers, thinning,
ground filter, surface from the cloud and deviation from a design (OC11, OC14)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from minecore import cli_pointcloud, strings, surfaces
from minecore import pointcloud as pc
from minecore.gui.layout import fit_to_screen
from minecore.gui.resource import _row, _spin
from minecore.project import Project

TABS = ("files", "clean", "ground", "surface", "compare")
THIN_TR = {
    "En alçak nokta (zemin için)": "lowest",
    "En yüksek nokta": "highest",
    "Medyan kot": "median",
    "Hücre merkezine en yakın": "centre",
}
READ_THIN_TR = {k: v for k, v in THIN_TR.items() if v != "median"}


class PointCloudDialog(QDialog):
    def __init__(self, project: Project, parent: QWidget, tab: str = "files") -> None:
        super().__init__(parent)
        self.setWindowTitle(
            "Nokta bulutu: LAS/LAZ, temizleme, zemin ayıklama, yüzey, tasarım karşılaştırma"
        )
        fit_to_screen(self, 980, 680)
        self.project = project
        self.changed = False
        self.tabs = QTabWidget()
        QVBoxLayout(self).addWidget(self.tabs)
        self.tabs.addTab(self._files_tab(), "İçe / dışa aktar")
        self.tabs.addTab(self._clean_tab(), "Kırp, temizle, seyrelt")
        self.tabs.addTab(self._ground_tab(), "Zemin ayıkla")
        self.tabs.addTab(self._surface_tab(), "Buluttan yüzey")
        self.tabs.addTab(self._compare_tab(), "Tasarımla karşılaştır")
        self.tabs.setCurrentIndex(TABS.index(tab))

    # -- helpers ---------------------------------------------------------------------

    def _guard(self, slot: Callable[[], object]) -> Callable[[], None]:
        def run() -> None:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                slot()
            except Exception as exc:
                QApplication.restoreOverrideCursor()
                QMessageBox.critical(self, "Nokta bulutu", str(exc))
                return
            QApplication.restoreOverrideCursor()

        return run

    def _cloud_boxes(self) -> list[QComboBox]:
        return [self.e_cloud, self.k_cloud, self.g_cloud, self.y_cloud, self.d_cloud]

    def _refresh_clouds(self) -> None:
        names = pc.cloud_names(self.project)
        for box in self._cloud_boxes():
            current = box.currentText()
            box.clear()
            box.addItems(names)
            if current in names:
                box.setCurrentText(current)

    def _cloud_box(self) -> QComboBox:
        box = QComboBox()
        box.addItems(pc.cloud_names(self.project))
        return box

    def _surface_box(self) -> QComboBox:
        box = QComboBox()
        box.addItems(surfaces.surface_names(self.project))
        return box

    def _saved(self, name: str, cloud: pc.PointCloud) -> None:
        pc.save_cloud(self.project, name, cloud)
        self.changed = True
        self._refresh_clouds()

    @staticmethod
    def _name(edit: QLineEdit) -> str:
        name = edit.text().strip()
        if not name:
            raise ValueError("Yeni bulut / yüzey için bir ad yazın.")
        return name

    # -- files -----------------------------------------------------------------------

    def _files_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        form = QFormLayout()
        lay.addLayout(form)
        self.f_thin = QCheckBox("Okurken seyrelt (büyük drone bulutları için)")
        self.f_cell = _spin(0.5, 0.01, 100.0, 0.1, 2)
        self.f_mode = QComboBox()
        self.f_mode.addItems(list(READ_THIN_TR))
        form.addRow(self.f_thin)
        form.addRow("Hücre (m) / seçilecek nokta", _row(self.f_cell, self.f_mode))
        imp = QPushButton("LAS / LAZ / XYZ / CSV dosyası içe aktar...")
        imp.clicked.connect(self._guard(self.import_file))
        lay.addWidget(imp)
        form2 = QFormLayout()
        lay.addLayout(form2)
        self.e_cloud = self._cloud_box()
        self.e_scale = _spin(0.001, 0.0001, 1.0, 0.001, 4)
        form2.addRow("Bulut", self.e_cloud)
        form2.addRow("LAS koordinat çözünürlüğü (m)", self.e_scale)
        info = QPushButton("Bilgi: nokta sayısı, sınırlar, yoğunluk, sınıflar")
        info.clicked.connect(self._guard(self.show_info))
        exp = QPushButton("Dışa aktar (.las, .laz, .csv, .xyz)...")
        exp.clicked.connect(self._guard(self.export_file))
        lay.addWidget(info)
        lay.addWidget(exp)
        self.f_result = QLabel("")
        self.f_result.setWordWrap(True)
        self.f_result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.f_result)
        lay.addStretch(1)
        return w

    def import_file(self, path: str | None = None, name: str | None = None) -> None:
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Nokta bulutu",
                "",
                "Nokta bulutu (*.las *.laz *.xyz *.csv *.txt);;LAS/LAZ (*.las *.laz);;"
                "Metin (*.xyz *.csv *.txt)",
            )
        if not path:
            return
        file = Path(path)
        cell = self.f_cell.value() if self.f_thin.isChecked() else None
        cloud, info = pc.read_cloud(
            file, thin_cell=cell, thin_mode=READ_THIN_TR[self.f_mode.currentText()]
        )
        name = name or file.stem
        self._saved(name, cloud)
        head = (
            f"LAS {info.version}, nokta biçimi {info.point_format}, dosyada "
            f"{info.points_in_file:,} nokta"
            + (f", koordinat sistemi {info.crs}" if info.crs else "")
            if info
            else "Metin dosyası"
        )
        self.f_result.setText(f"{head}. '{name}' olarak {len(cloud):,} nokta kaydedildi.")
        self.e_cloud.setCurrentText(name)

    def show_info(self) -> None:
        s = pc.summary(pc.load_cloud(self.project, self.e_cloud.currentText()))
        lines = [
            f"Nokta sayısı: {s.points:,}",
            f"X {s.lower[0]:.2f} - {s.upper[0]:.2f}, Y {s.lower[1]:.2f} - {s.upper[1]:.2f}, "
            f"Z {s.lower[2]:.2f} - {s.upper[2]:.2f}",
            f"Dolu alan {s.occupied_area:,.0f} m² (1 m hücre), yoğunluk {s.density:.2f} nokta/m²",
        ]
        lines += [
            f"Sınıf {k} ({cli_pointcloud.CLASS_TR.get(k, '-')}): {v:,}"
            for k, v in s.classes.items()
        ]
        if s.attributes:
            lines.append("Öznitelikler: " + ", ".join(s.attributes))
        self.f_result.setText("\n".join(lines))

    def export_file(self, path: str | None = None) -> None:
        if path is None:
            path, _ = QFileDialog.getSaveFileName(
                self,
                "Bulutu dışa aktar",
                f"{self.e_cloud.currentText()}.laz",
                "LAZ (*.laz);;LAS (*.las);;CSV (*.csv);;XYZ (*.xyz)",
            )
        if not path:
            return
        cloud = pc.load_cloud(self.project, self.e_cloud.currentText())
        pc.write_cloud(Path(path), cloud, scale=self.e_scale.value())
        self.f_result.setText(f"{path}: {len(cloud):,} nokta yazıldı.")

    # -- crop / clean / thin --------------------------------------------------------------

    def _clean_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        form = QFormLayout()
        lay.addLayout(form)
        self.k_cloud = self._cloud_box()
        self.k_out = QLineEdit("")
        self.k_out.setPlaceholderText("yeni bulut adı")
        form.addRow("Bulut", self.k_cloud)
        form.addRow("Sonuç adı", self.k_out)
        form.addRow(QLabel("<b>Kırp</b>"))
        self.k_boundary = QComboBox()
        self.k_boundary.addItem("(sınır yok)")
        self.k_boundary.addItems(strings.string_names(self.project))
        self.k_use_z = QCheckBox("Kot aralığı")
        self.k_zmin = _spin(0.0, -1e5, 1e5, 10.0, 2)
        self.k_zmax = _spin(5000.0, -1e5, 1e5, 10.0, 2)
        self.k_outside = QCheckBox("Sınırın dışında kalanları tut")
        form.addRow("Sınır (kapalı çizgiler)", self.k_boundary)
        form.addRow(self.k_use_z, _row(self.k_zmin, self.k_zmax))
        form.addRow(self.k_outside)
        crop = QPushButton("Kırp")
        crop.clicked.connect(self._guard(self.crop))
        form.addRow(crop)
        form.addRow(QLabel("<b>Aykırı nokta temizle</b> (kuş, toz, yansıma, zemin altı hata)"))
        self.k_k = QSpinBox(minimum=1, maximum=100, value=8)
        self.k_std = _spin(3.0, 0.1, 20.0, 0.5, 2)
        form.addRow("Komşu sayısı / sınır (ort. + N x std)", _row(self.k_k, self.k_std))
        clean = QPushButton("Aykırı noktaları çıkar")
        clean.clicked.connect(self._guard(self.clean))
        form.addRow(clean)
        form.addRow(QLabel("<b>Seyrelt</b>"))
        self.k_cell = _spin(1.0, 0.01, 100.0, 0.1, 2)
        self.k_mode = QComboBox()
        self.k_mode.addItems(list(THIN_TR))
        self.k_voxel = QCheckBox("3B voksel (yeraltı taraması; merkeze en yakın)")
        form.addRow("Hücre (m) / seçilecek nokta", _row(self.k_cell, self.k_mode))
        form.addRow(self.k_voxel)
        thin = QPushButton("Seyrelt")
        thin.clicked.connect(self._guard(self.thin))
        form.addRow(thin)
        self.k_result = QLabel("")
        self.k_result.setWordWrap(True)
        lay.addWidget(self.k_result)
        lay.addStretch(1)
        return w

    def crop(self) -> None:
        cloud = pc.load_cloud(self.project, self.k_cloud.currentText())
        rings = []
        if self.k_boundary.currentIndex() > 0:
            rings = cli_pointcloud._rings(self.project, self.k_boundary.currentText())
        use_z = self.k_use_z.isChecked()
        res = pc.crop(
            cloud,
            rings,
            zmin=self.k_zmin.value() if use_z else None,
            zmax=self.k_zmax.value() if use_z else None,
            outside=self.k_outside.isChecked(),
        )
        name = self._name(self.k_out)
        self._saved(name, res)
        self.k_result.setText(f"{len(cloud):,} noktadan {len(res):,} nokta '{name}' olarak kaldı.")

    def clean(self) -> None:
        cloud = pc.load_cloud(self.project, self.k_cloud.currentText())
        bad = pc.outliers(cloud, self.k_k.value(), self.k_std.value())
        name = self._name(self.k_out)
        self._saved(name, cloud.subset(~bad))
        self.k_result.setText(
            f"{int(bad.sum()):,} aykırı nokta çıkarıldı; '{name}' {len(cloud) - int(bad.sum()):,} "
            "nokta."
        )

    def thin(self) -> None:
        cloud = pc.load_cloud(self.project, self.k_cloud.currentText())
        res = pc.thin(
            cloud,
            self.k_cell.value(),
            THIN_TR[self.k_mode.currentText()],
            three_d=self.k_voxel.isChecked(),
        )
        name = self._name(self.k_out)
        self._saved(name, res)
        self.k_result.setText(f"{len(cloud):,} -> {len(res):,} nokta, '{name}' kaydedildi.")

    # -- ground ---------------------------------------------------------------------------

    def _ground_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        note = QLabel(
            "Basit Morfolojik Filtre (SMRF, Pingel ve diğ. 2013): araç, iş makinesi, bitki ve "
            "yapıları ayırır; zemin noktaları sınıf 2 olur. Düz arazide eğim 0,15; açık ocak "
            "basamaklarında 0,5-0,7 kullanın. Pencere, ayrılacak en büyük nesneden büyük olmalı."
        )
        note.setWordWrap(True)
        lay.addWidget(note)
        form = QFormLayout()
        lay.addLayout(form)
        d = pc.GroundParameters()
        self.g_cloud = self._cloud_box()
        self.g_cell = _spin(d.cell, 0.05, 50.0, 0.25, 2)
        self.g_slope = _spin(d.slope, 0.0, 10.0, 0.05, 2)
        self.g_window = _spin(d.window, 0.5, 500.0, 1.0, 1)
        self.g_threshold = _spin(d.threshold, 0.0, 50.0, 0.1, 2)
        self.g_scalar = _spin(d.scalar, 0.0, 20.0, 0.25, 2)
        self.g_only = QCheckBox("Yalnız zemin noktalarını kaydet")
        self.g_out = QLineEdit("")
        self.g_out.setPlaceholderText("yeni bulut adı")
        form.addRow("Bulut", self.g_cloud)
        form.addRow("Izgara hücresi (m)", self.g_cell)
        form.addRow("Eğim (yükseklik / yatay)", self.g_slope)
        form.addRow("En büyük nesne penceresi (m)", self.g_window)
        form.addRow("Yükseklik eşiği (m)", self.g_threshold)
        form.addRow("Eğim çarpanı (m)", self.g_scalar)
        form.addRow(self.g_only)
        form.addRow("Sonuç adı", self.g_out)
        run = QPushButton("Zemini ayıkla")
        run.clicked.connect(self._guard(self.ground))
        lay.addWidget(run)
        self.g_result = QLabel("")
        self.g_result.setWordWrap(True)
        lay.addWidget(self.g_result)
        lay.addStretch(1)
        return w

    def ground(self) -> None:
        cloud = pc.load_cloud(self.project, self.g_cloud.currentText())
        params = pc.GroundParameters(
            self.g_cell.value(),
            self.g_slope.value(),
            self.g_window.value(),
            self.g_threshold.value(),
            self.g_scalar.value(),
        )
        r = pc.classify_ground(cloud, params)
        res = pc.set_ground(cloud, r.ground)
        if self.g_only.isChecked():
            res = res.subset(r.ground)
        name = self._name(self.g_out)
        self._saved(name, res)
        self.g_result.setText(
            f"Zemin: {r.ground_count:,} / {len(cloud):,} nokta "
            f"(%{100 * r.ground_count / len(cloud):.1f}); nesne hücresi {r.object_cells:,}. "
            f"'{name}' kaydedildi."
        )

    # -- surface --------------------------------------------------------------------------

    def _surface_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        form = QFormLayout()
        lay.addLayout(form)
        self.y_cloud = self._cloud_box()
        self.y_cell = _spin(1.0, 0.05, 100.0, 0.5, 2)
        self.y_mode = QComboBox()
        self.y_mode.addItems(list(THIN_TR))
        self.y_all = QCheckBox("Tüm sınıfları kullan (bulut sınıflı olsa da)")
        self.y_edge = _spin(10.0, 0.0, 10000.0, 1.0, 1)
        self.y_edge.setSpecialValueText("sınır yok")
        self.y_out = QLineEdit("")
        self.y_out.setPlaceholderText("yeni yüzey adı")
        form.addRow("Bulut", self.y_cloud)
        form.addRow("Hücre (m) / seçilecek nokta", _row(self.y_cell, self.y_mode))
        form.addRow(self.y_all)
        form.addRow("En uzun üçgen kenarı (m; boşluklar)", self.y_edge)
        form.addRow("Yüzey adı", self.y_out)
        run = QPushButton("Yüzey oluştur")
        run.clicked.connect(self._guard(self.make_surface))
        lay.addWidget(run)
        self.y_result = QLabel("")
        self.y_result.setWordWrap(True)
        lay.addWidget(self.y_result)
        lay.addStretch(1)
        return w

    def make_surface(self) -> None:
        cloud = pc.load_cloud(self.project, self.y_cloud.currentText())
        surf = pc.cloud_surface(
            cloud,
            self.y_cell.value(),
            mode=THIN_TR[self.y_mode.currentText()],
            ground_only=not self.y_all.isChecked(),
            max_edge=self.y_edge.value() or None,
        )
        name = self._name(self.y_out)
        surfaces.save_surface(self.project, name, surf)
        self.changed = True
        self.d_surface.clear()
        self.d_surface.addItems(surfaces.surface_names(self.project))
        self.y_result.setText(
            f"'{name}' yüzeyi: {len(surf.points):,} nokta, {len(surf.triangles()):,} üçgen. "
            "Hacim, kontur ve profil araçlarında kullanılabilir."
        )

    # -- compare --------------------------------------------------------------------------

    def _compare_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        form = QFormLayout()
        lay.addLayout(form)
        self.d_cloud = self._cloud_box()
        self.d_surface = self._surface_box()
        self.d_tol = _spin(0.2, 0.0, 100.0, 0.05, 3)
        self.d_limits = QLineEdit("-1 -0.3 0.3 1")
        self.d_limits.setToolTip("Sapma sınıf sınırları, m, boşlukla ayrılmış")
        self.d_cell = _spin(2.0, 0.0, 1000.0, 0.5, 2)
        self.d_cell.setSpecialValueText("ızgara yok")
        self.d_out = QLineEdit("")
        self.d_out.setPlaceholderText("sapmalı bulut adı (3B'de renkli)")
        form.addRow("Bulut (ölçülen)", self.d_cloud)
        form.addRow("Yüzey (tasarım / önceki ölçüm)", self.d_surface)
        form.addRow("Uyum toleransı ± (m)", self.d_tol)
        form.addRow("Sınıf sınırları (m)", self.d_limits)
        form.addRow("Izgara hücresi (m; hacim ve .asc)", self.d_cell)
        form.addRow("Sapmalı bulutu kaydet", self.d_out)
        run = QPushButton("Karşılaştır")
        run.clicked.connect(self._guard(self.compare))
        asc = QPushButton("Sapma ızgarasını (ESRI ASCII .asc) kaydet...")
        asc.clicked.connect(self._guard(self.export_asc))
        lay.addWidget(run)
        lay.addWidget(asc)
        self.d_summary = QLabel("")
        self.d_summary.setWordWrap(True)
        self.d_summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.d_summary)
        self.d_table = QTableWidget(0, 3)
        self.d_table.setHorizontalHeaderLabels(["Sapma sınıfı (m)", "Nokta", "Pay %"])
        lay.addWidget(self.d_table)
        self.last: pc.Deviation | None = None
        return w

    def compare(self) -> pc.Deviation:
        cloud = pc.load_cloud(self.project, self.d_cloud.currentText())
        surf = surfaces.load_surface(self.project, self.d_surface.currentText())
        limits = [float(v) for v in self.d_limits.text().replace(",", " ").split()] or None
        d = pc.deviation(
            cloud,
            surf,
            tolerance=self.d_tol.value(),
            limits=limits,
            cell=self.d_cell.value() or None,
        )
        self.last = d
        lines = [
            f"Karşılaştırılan {d.inside:,} nokta (yüzey dışında {d.outside:,}). "
            "Artı sapma: nokta yüzeyin üstünde (eksik kazı / dolgu), eksi: altında "
            "(fazla kazı).",
            f"Ortalama {d.mean:+.3f} m, std {d.std:.3f}, RMS {d.rms:.3f}, "
            f"en küçük {d.minimum:+.3f}, en büyük {d.maximum:+.3f}; "
            f"%5 {d.p05:+.3f}, medyan {d.p50:+.3f}, %95 {d.p95:+.3f} m.",
            f"±{d.tolerance:g} m içinde: %{100 * d.within:.1f}.",
        ]
        if d.grid is not None:
            lines.append(
                f"Izgara ({d.grid.cell:g} m): yüzeyin üstünde {d.above_volume:,.1f} m³ "
                f"({d.above_area:,.0f} m²), altında {d.below_volume:,.1f} m³ "
                f"({d.below_area:,.0f} m²)."
            )
        name = self.d_out.text().strip()
        if name:
            self._saved(name, cloud.with_attribute("dz", d.dz))
            lines.append(f"'{name}' sapma (dz) ile kaydedildi; 3B görünümde renkli gösterilir.")
        self.d_summary.setText("\n".join(lines))
        self.d_table.setRowCount(len(d.classes))
        for i, r in enumerate(d.classes):
            for j, v in enumerate([r.label, f"{r.count:,}", f"{100 * r.share:.1f}"]):
                self.d_table.setItem(i, j, QTableWidgetItem(v))
        return d

    def export_asc(self, path: str | None = None) -> None:
        d = self.last or self.compare()
        if d.grid is None:
            raise ValueError("Izgara hücresi seçin ve yeniden karşılaştırın.")
        if path is None:
            path, _ = QFileDialog.getSaveFileName(self, "Sapma ızgarası", "sapma.asc", "*.asc")
        if not path:
            return
        d.grid.write_asc(Path(path))
        n = int(np.isfinite(d.grid.values).sum())
        self.d_summary.setText(self.d_summary.text() + f"\n{path}: {n:,} hücre yazıldı.")
