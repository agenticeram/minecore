"""Blast prediction dialog (DP06-DP09): fragmentation, ground vibration,
airblast and flyrock. Runs ``minecore blast-predict``; every site constant,
limit and safety factor is typed by the user."""

from __future__ import annotations

import argparse
import io
from collections.abc import Callable

from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import (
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

from minecore import cli_blastperf
from minecore.gui.layout import fit_to_screen
from minecore.gui.resource import _spin


class BlastPredictDialog(QDialog):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Patlatma tahmini: parçalanma, titreşim, hava şoku, taş fırlaması")
        fit_to_screen(self, 860, 760)
        box = QVBoxLayout(self)
        self.tabs = QTabWidget()
        box.addWidget(self.tabs)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.out.setFont(font)
        box.addWidget(self.out)
        self.tabs.addTab(self._frag_tab(), "Parçalanma (Kuz-Ram)")
        self.tabs.addTab(self._vib_tab(), "Yer titreşimi")
        self.tabs.addTab(self._air_tab(), "Hava şoku")
        self.tabs.addTab(self._fly_tab(), "Taş fırlaması")

    def _run(self, action: str, **kw: object) -> None:
        def go() -> None:
            try:
                buf = io.StringIO()
                vals = {k: (v() if callable(v) else v) for k, v in kw.items()}
                cli_blastperf.blast_predict_command(
                    argparse.Namespace(bp_command=action, **vals), buf
                )
                self.out.setPlainText(buf.getvalue())
            except Exception as exc:
                QMessageBox.critical(self, "Patlatma tahmini", str(exc))

        go()

    def _button(self, form: QFormLayout, text: str, slot: Callable[[], None]) -> None:
        b = QPushButton(text)
        b.clicked.connect(slot)
        form.addRow(b)

    def _frag_tab(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.f_a = _spin(0.0, 0.0, 30.0, 0.5)
        self.f_pf = _spin(0.0, 0.0, 5.0, 0.05, 3)
        self.f_q = _spin(0.0, 0.0, 5000.0, 10.0, 1)
        self.f_rws = _spin(100.0, 10.0, 300.0, 5.0, 0)
        self.f_b = _spin(0.0, 0.0, 20.0, 0.1)
        self.f_s = _spin(0.0, 0.0, 30.0, 0.1)
        self.f_d = _spin(0.0, 0.0, 500.0, 1.0, 0)
        self.f_w = _spin(0.0, 0.0, 5.0, 0.05)
        self.f_bcl = _spin(0.0, 0.0, 50.0, 0.1)
        self.f_ccl = _spin(0.0, 0.0, 50.0, 0.1)
        self.f_h = _spin(0.0, 0.0, 50.0, 0.5)
        self.f_xmax = _spin(0.0, 0.0, 1000.0, 10.0, 0)
        self.f_sizes = QLineEdit("5,10,20,30,50,75,100")
        for label, box in (
            ("Kaya faktörü A", self.f_a), ("Patlayıcı tüketimi, kg/m3", self.f_pf),
            ("Delik başı şarj, kg", self.f_q), ("Ağırlık gücü (ANFO=100)", self.f_rws),
            ("Dilim, m", self.f_b), ("Delikler arası, m", self.f_s),
            ("Delik çapı, mm", self.f_d), ("Delme sapması, m", self.f_w),
            ("Dip şarj boyu, m", self.f_bcl), ("Kolon şarj boyu, m", self.f_ccl),
            ("Basamak yüksekliği, m", self.f_h), ("En büyük blok, cm (0: yok)", self.f_xmax),
            ("Elek boyutları, cm", self.f_sizes),
        ):  # fmt: skip
            f.addRow(label, box)
        self._button(f, "Parçalanmayı hesapla", self.fragmentation)
        return w

    def fragmentation(self) -> None:
        self._run(
            "frag", rock_factor=self.f_a.value(), rmd=None, jf=None, rdi=None, hf=None,
            powder_factor=self.f_pf.value(), charge=self.f_q.value(), rws=self.f_rws.value(),
            burden=self.f_b.value(), spacing=self.f_s.value(), diameter=self.f_d.value(),
            deviation=self.f_w.value(), bottom=self.f_bcl.value(), column=self.f_ccl.value(),
            bench=self.f_h.value(), xmax=self.f_xmax.value() or None,
            sizes=self.f_sizes.text(), csv=None,
        )  # fmt: skip

    def _vib_tab(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.v_k = _spin(0.0, 0.0, 1e5, 10.0, 1)
        self.v_alpha = _spin(0.0, 0.0, 5.0, 0.05, 3)
        self.v_beta = _spin(0.5, 0.1, 1.0, 0.05, 3)
        self.v_charge = _spin(0.0, 0.0, 1e5, 10.0, 1)
        self.v_dist = QLineEdit("100,200,300,500,1000")
        self.v_limit = _spin(0.0, 0.0, 500.0, 1.0, 1)
        self.v_file = QLineEdit()
        self.v_conf = _spin(0.95, 0.5, 0.999, 0.01, 3)
        pick = QPushButton("İzleme kayıtları (mesafe,şarj,PPV)...")
        pick.clicked.connect(self._pick)
        for label, box in (
            ("Saha sabiti K", self.v_k), ("Sönüm üssü alfa", self.v_alpha),
            ("Ölçekli mesafe üssü (0.5 karekök)", self.v_beta),
            ("Gecikme başı şarj, kg", self.v_charge), ("Mesafeler, m", self.v_dist),
            ("PPV sınırı, mm/s (0: yok)", self.v_limit),
        ):  # fmt: skip
            f.addRow(label, box)
        self._button(f, "PPV ve en büyük şarjı hesapla", self.vibration)
        f.addRow(pick, self.v_file)
        f.addRow("Güven düzeyi", self.v_conf)
        self._button(f, "K ve alfayı kayıtlardan bul", self.vibration_fit)
        return w

    def _pick(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Kayıtlar", "", "CSV (*.csv *.txt)")
        if path:
            self.v_file.setText(path)

    def vibration(self) -> None:
        self._run(
            "vibration", k=self.v_k.value(), alpha=self.v_alpha.value(),
            beta=self.v_beta.value(), charge=self.v_charge.value() or None,
            distance=self.v_dist.text(), limit=self.v_limit.value() or None,
        )  # fmt: skip

    def vibration_fit(self) -> None:
        self._run(
            "vibration-fit", file=self.v_file.text(), beta=self.v_beta.value(),
            confidence=self.v_conf.value(), limit=self.v_limit.value() or None,
            distance=self.v_dist.text(),
        )  # fmt: skip

    def _air_tab(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.a_k = _spin(0.0, 0.0, 1e5, 10.0, 1)
        self.a_alpha = _spin(0.0, 0.0, 5.0, 0.05, 3)
        self.a_charge = _spin(0.0, 0.0, 1e5, 10.0, 1)
        self.a_dist = QLineEdit("200,500,1000")
        self.a_limit = _spin(0.0, 0.0, 200.0, 1.0, 1)
        for label, box in (
            ("Saha sabiti K, Pa", self.a_k), ("Sönüm üssü", self.a_alpha),
            ("Gecikme başı şarj, kg", self.a_charge), ("Mesafeler, m", self.a_dist),
            ("Sınır, dB(L) (0: yok)", self.a_limit),
        ):  # fmt: skip
            f.addRow(label, box)
        self._button(f, "Hava şokunu hesapla", self.airblast)
        return w

    def airblast(self) -> None:
        self._run(
            "airblast", k=self.a_k.value(), alpha=self.a_alpha.value(),
            charge=self.a_charge.value(), distance=self.a_dist.text(),
            limit_db=self.a_limit.value() or None,
        )  # fmt: skip

    def _fly_tab(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.l_k = _spin(0.0, 0.0, 100.0, 0.5, 2)
        self.l_d = _spin(0.0, 0.0, 500.0, 1.0, 0)
        self.l_rho = _spin(0.0, 0.0, 2.0, 0.05, 2)
        self.l_b = _spin(0.0, 0.0, 20.0, 0.1)
        self.l_sh = _spin(0.0, 0.0, 20.0, 0.1)
        self.l_angle = _spin(90.0, 0.0, 90.0, 1.0, 1)
        self.l_sf = _spin(0.0, 0.0, 10.0, 0.5, 1)
        for label, box in (
            ("Saha sabiti k", self.l_k), ("Delik çapı, mm", self.l_d),
            ("Patlayıcı yoğunluğu, g/cm3", self.l_rho), ("Dilim, m", self.l_b),
            ("Sıkılama boyu, m", self.l_sh), ("Delik açısı (yataydan), derece", self.l_angle),
            ("Emniyet katsayısı", self.l_sf),
        ):  # fmt: skip
            f.addRow(label, box)
        self._button(f, "Taş fırlamasını hesapla", self.flyrock)
        return w

    def flyrock(self) -> None:
        self._run(
            "flyrock", k=self.l_k.value(), charge_per_m=None, diameter=self.l_d.value(),
            density=self.l_rho.value(), burden=self.l_b.value(), stemming=self.l_sh.value(),
            angle=self.l_angle.value(), safety=self.l_sf.value(),
        )  # fmt: skip
