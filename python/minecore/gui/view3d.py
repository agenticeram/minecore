"""3D view helpers of the workbench (E-CD-04): clipping box bar, selection panel, labels.

The geometry is ``minecore.viewtools`` (also behind ``minecore view``); these
widgets only collect the user's values and show the results.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from minecore import viewtools as vt

KIND_TR = {
    "block": "Blok",
    "hole": "Sondaj",
    "surface": "Yüzey",
    "solid": "Katı",
    "string": "Çizgi",
}


def _spin(value: float, lo: float = -1e8, hi: float = 1e8, decimals: int = 2) -> QDoubleSpinBox:
    s = QDoubleSpinBox(minimum=lo, maximum=hi, value=value, decimals=decimals)
    s.setKeyboardTracking(False)
    return s


class ClipBar(QWidget):
    """One row: clipping box on/off, centre, size, azimuth, fit, handles, report."""

    changed = Signal()
    fit_requested = Signal()
    report_requested = Signal()
    handles_toggled = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.enabled = QCheckBox("Kırpma kutusu")
        self.enabled.setToolTip("Yalnız kutunun içindekileri göster (tam kesim)")
        self.enabled.toggled.connect(self.changed)
        row.addWidget(self.enabled)
        row.addWidget(QLabel("Merkez X/Y/Z:"))
        self.centre = [_spin(0.0) for _ in range(3)]
        for s in self.centre:
            row.addWidget(s)
        row.addWidget(QLabel("Boy/En/Yükseklik (m):"))
        self.sizes = [_spin(100.0, 0.01, 1e6, 1) for _ in range(3)]
        for s in self.sizes:
            row.addWidget(s)
        row.addWidget(QLabel("Azimut:"))
        self.azimuth = _spin(0.0, -359.99, 359.99, 2)
        row.addWidget(self.azimuth)
        for s in (*self.centre, *self.sizes, self.azimuth):
            s.valueChanged.connect(self._value_changed)
        fit = QPushButton("Veriye sığdır")
        fit.clicked.connect(self.fit_requested)
        row.addWidget(fit)
        self.handles = QPushButton("Tutamaç")
        self.handles.setCheckable(True)
        self.handles.setToolTip("Kutuyu 3B görünümde fareyle boyutlandır / taşı (azimut 0)")
        self.handles.toggled.connect(self.handles_toggled)
        row.addWidget(self.handles)
        report = QPushButton("Kutu raporu...")
        report.clicked.connect(self.report_requested)
        row.addWidget(report)
        row.addStretch(1)
        self._quiet = False

    def _value_changed(self) -> None:
        if not self._quiet and self.enabled.isChecked():
            self.changed.emit()

    def box(self) -> vt.ClipBox | None:
        if not self.enabled.isChecked():
            return None
        return self.current()

    def current(self) -> vt.ClipBox:
        c = tuple(s.value() for s in self.centre)
        z = tuple(s.value() for s in self.sizes)
        return vt.ClipBox((c[0], c[1], c[2]), (z[0], z[1], z[2]), self.azimuth.value())

    def set_box(self, box: vt.ClipBox, *, emit: bool = True) -> None:
        self._quiet = True
        for s, v in zip(self.centre, box.centre, strict=True):
            s.setValue(v)
        for s, v in zip(self.sizes, box.size, strict=True):
            s.setValue(v)
        self.azimuth.setValue(box.azimuth)
        self._quiet = False
        if emit and self.enabled.isChecked():
            self.changed.emit()


class SelectionPanel(QWidget):
    """Objects found at the last picked point, nearest first."""

    hide_requested = Signal(str, str)  # kind, name
    show_all_requested = Signal()
    centre_box_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        self.where = QLabel("3B görünümde bir noktaya çift tıklayın.")
        self.where.setWordWrap(True)
        layout.addWidget(self.where)
        form = QHBoxLayout()
        form.addWidget(QLabel("Arama mesafesi (m):"))
        self.tolerance = _spin(5.0, 0.0, 1e5, 2)
        form.addWidget(self.tolerance)
        form.addStretch(1)
        layout.addLayout(form)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Nesne", "Değer"])
        self.tree.setColumnWidth(0, 200)
        layout.addWidget(self.tree, 1)
        buttons = QHBoxLayout()
        hide = QPushButton("Seçileni gizle")
        hide.clicked.connect(self._hide)
        show = QPushButton("Tümünü göster")
        show.clicked.connect(self.show_all_requested)
        centre = QPushButton("Kutuyu buraya taşı")
        centre.clicked.connect(self.centre_box_requested)
        for b in (hide, show, centre):
            buttons.addWidget(b)
        layout.addLayout(buttons)
        self.hits: list[vt.Hit] = []
        self.point: tuple[float, float, float] | None = None

    def show_hits(self, point: tuple[float, float, float], hits: list[vt.Hit]) -> None:
        self.point = point
        self.hits = hits
        self.where.setText(
            f"Nokta: X {point[0]:.2f}  Y {point[1]:.2f}  Z {point[2]:.2f} — {len(hits)} nesne"
        )
        self.tree.clear()
        for h in hits:
            top = QTreeWidgetItem(
                [f"{KIND_TR.get(h.kind, h.kind)} {h.name}", f"{h.distance:.3f} m"]
            )
            top.setData(0, 256, (h.kind, h.name))
            for key, value in h.info.items():
                top.addChild(QTreeWidgetItem([key, vt._fmt(value)]))
            self.tree.addTopLevelItem(top)
        first = self.tree.topLevelItem(0)
        if first is not None:
            first.setExpanded(True)
            self.tree.setCurrentItem(first)

    def _hide(self) -> None:
        item = self.tree.currentItem()
        while item is not None and item.parent() is not None:
            item = item.parent()
        if item is not None:
            kind, name = item.data(0, 256)
            self.hide_requested.emit(kind, name)


class LabelDialog(QDialog):
    """Label choices for the 3D view, also written to DXF / CSV."""

    def __init__(
        self,
        interval_fields: list[str],
        block_attributes: list[str],
        current: vt.LabelOptions | None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("3B etiketler")
        o = current or vt.LabelOptions()
        form = QFormLayout(self)
        self.hole_names = QCheckBox("Kuyu adları (ağızda)")
        self.hole_names.setChecked(o.hole_names)
        self.hole_depth = QCheckBox("Kuyu sonu derinliği (dipte)")
        self.hole_depth.setChecked(o.hole_depth)
        form.addRow(self.hole_names)
        form.addRow(self.hole_depth)
        self.ticks = _spin(o.depth_ticks, 0.0, 1e4, 1)
        form.addRow("Derinlik işaretleri, her (m; 0 = yok):", self.ticks)
        self.interval = QComboBox()
        self.interval.addItem("(yok)")
        self.interval.addItems(interval_fields)
        if o.interval is not None:
            self.interval.setCurrentText(f"{o.interval[0]} / {o.interval[1]}")
        form.addRow("Aralık değeri (aralık ortasında):", self.interval)
        self.use_minimum = QCheckBox("Yalnız bu değer ve üstü:")
        self.minimum = _spin(o.interval_minimum or 0.0, -1e9, 1e9, 4)
        self.use_minimum.setChecked(o.interval_minimum is not None)
        form.addRow(self.use_minimum, self.minimum)
        self.decimals = QSpinBox(minimum=0, maximum=8, value=o.decimals)
        form.addRow("Ondalık basamak:", self.decimals)
        self.string_names = QCheckBox("Çizgi adları")
        self.string_names.setChecked(o.string_names)
        form.addRow(self.string_names)
        self.string_z = QSpinBox(minimum=0, maximum=10000, value=o.string_z_every)
        form.addRow("Çizgi köşe kotları, her N köşede (0 = yok):", self.string_z)
        self.object_names = QCheckBox("Yüzey ve katı adları")
        self.object_names.setChecked(o.object_names)
        form.addRow(self.object_names)
        self.block = QComboBox()
        self.block.addItem("(yok)")
        self.block.addItems(block_attributes)
        if o.block_attribute:
            self.block.setCurrentText(o.block_attribute)
        form.addRow("Blok değerleri (gösterilen bloklar):", self.block)
        self.block_limit = QSpinBox(minimum=1, maximum=1_000_000, value=o.block_limit)
        form.addRow("En çok blok etiketi:", self.block_limit)
        self.text_height = _spin(2.5, 0.01, 1000.0, 2)
        form.addRow("DXF yazı yüksekliği (m):", self.text_height)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.write_button = buttons.addButton(
            "DXF / CSV yaz...", QDialogButtonBox.ButtonRole.ActionRole
        )
        self.clear_button = buttons.addButton(
            "Etiketleri kaldır", QDialogButtonBox.ButtonRole.ResetRole
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.clear_button.clicked.connect(self._clear)
        form.addRow(buttons)
        self.cleared = False

    def _clear(self) -> None:
        self.cleared = True
        self.accept()

    def options(self) -> vt.LabelOptions:
        interval = None
        if " / " in self.interval.currentText():
            table, fld = self.interval.currentText().split(" / ", 1)
            interval = (table, fld)
        block = self.block.currentText()
        return vt.LabelOptions(
            hole_names=self.hole_names.isChecked(),
            hole_depth=self.hole_depth.isChecked(),
            depth_ticks=self.ticks.value(),
            interval=interval,
            decimals=self.decimals.value(),
            interval_minimum=self.minimum.value() if self.use_minimum.isChecked() else None,
            string_names=self.string_names.isChecked(),
            string_z_every=self.string_z.value(),
            object_names=self.object_names.isChecked(),
            block_attribute=None if block == "(yok)" else block,
            block_limit=self.block_limit.value(),
        )


def write_labels(labels: list[vt.Label], path: Path, height: float) -> None:
    """Labels to DXF TEXT (layer ETIKET_<kind>) or CSV, by the file suffix."""
    import csv  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    from minecore.io.dxf import Text, write_dxf  # noqa: PLC0415

    if path.suffix.lower() == ".csv":
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["x", "y", "z", "text", "layer"])
            for lb in labels:
                w.writerow([f"{v:.3f}" for v in lb.position] + [lb.text, lb.layer])
        return
    write_dxf(
        path,
        texts=[
            Text(f"ETIKET_{lb.layer}", np.asarray(lb.position), lb.text, height) for lb in labels
        ],
    )


class BoxReportDialog(QDialog):
    """The box report text with a DXF export of the clipped geometry."""

    def __init__(self, scene: vt.Scene, report: vt.BoxReport, parent: QWidget | None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Kırpma kutusu raporu")
        self.scene = scene
        self.report = report
        layout = QVBoxLayout(self)
        self.text = QPlainTextEdit("\n".join(vt.report_lines(scene, report)))
        self.text.setReadOnly(True)
        self.text.setMinimumSize(620, 300)
        layout.addWidget(self.text)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        dxf = buttons.addButton("Kutu içini DXF yaz...", QDialogButtonBox.ButtonRole.ActionRole)
        dxf.clicked.connect(self._dxf)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def write_dxf(self, path: str) -> int:
        return vt.write_clipped_dxf(self.scene, self.report.box, Path(path))

    def _dxf(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "DXF kaydet", "kutu.dxf", "DXF (*.dxf)")
        if path:
            n = self.write_dxf(path)
            self.text.appendPlainText(f"{path}: {n} nesne yazıldı")


def interval_choices(window: Any) -> list[str]:
    """``table / field`` items of the open drillhole database."""
    out: list[str] = []
    if window.db is None:
        return out
    from minecore.drillholes import Role  # noqa: PLC0415

    for info in window.db.tables_with_role(Role.INTERVAL):
        for spec in info.fields:
            if not spec.name.endswith("_coverage") and not spec.name.startswith("mid_"):
                out.append(f"{info.name} / {spec.name}")
    return out
