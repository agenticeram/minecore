"""Rock mass classification dialog (JT07/JT08/JT10): RMR89, Q, GSI, SMR and
Hoek-Brown strength. Runs ``minecore geotech rmr|q|smr|hoek-brown``; every input
is typed by the user and nothing is defaulted to a site value."""

from __future__ import annotations

import argparse
import io
from collections.abc import Callable

from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from minecore import cli_geotech
from minecore.geotech import rockmass as rm
from minecore.gui.layout import fit_to_screen
from minecore.gui.resource import _spin

PILLAR_METHODS = {
    "Üstel: K w^a / h^b (Hedley-Grant vb.)": "power",
    "Doğrusal: s1 (A + B w/h) (Obert-Duvall, Bieniawski)": "linear",
    "Lunder-Pakalnis": "lunder-pakalnis",
}


def _combo(items: object) -> QComboBox:
    c = QComboBox()
    c.addItems(list(items))  # type: ignore[call-overload]
    return c


class RockMassDialog(QDialog):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Kaya kütlesi sınıflaması: RMR, Q, GSI, SMR, Hoek-Brown")
        fit_to_screen(self, 820, 760)
        box = QVBoxLayout(self)
        self.tabs = QTabWidget()
        box.addWidget(self.tabs)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.out.setFont(font)
        box.addWidget(self.out)
        self.tabs.addTab(self._rmr_tab(), "RMR89")
        self.tabs.addTab(self._q_tab(), "Q (Barton)")
        self.tabs.addTab(self._smr_tab(), "SMR (şev)")
        self.tabs.addTab(self._hb_tab(), "Hoek-Brown")
        self.tabs.addTab(self._qs_tab(), "Q tahkimat")
        self.tabs.addTab(self._sg_tab(), "Şev geometrisi")
        self.tabs.addTab(self._tp_tab(), "Devrilme (Goodman-Bray)")
        self.tabs.addTab(self._pi_tab(), "Topuk tasarımı")

    def _run(self, action: str, **kw: object) -> None:
        try:
            buf = io.StringIO()
            cli_geotech.geotech_command(argparse.Namespace(gt_command=action, **kw), buf)
            self.out.setPlainText(buf.getvalue())
        except Exception as exc:
            QMessageBox.critical(self, "Kaya kütlesi", str(exc))

    @staticmethod
    def _button(form: QFormLayout, text: str, slot: Callable[[], None]) -> None:
        b = QPushButton(text)
        b.clicked.connect(slot)
        form.addRow(b)

    def _rmr_tab(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.r_ucs = _spin(0.0, 0.0, 400.0, 5.0, 1)
        self.r_rqd = _spin(0.0, 0.0, 100.0, 5.0, 0)
        self.r_sp = _spin(0.0, 0.0, 10.0, 0.05, 3)
        self.r_pers = _spin(0.0, 0.0, 100.0, 0.5, 1)
        self.r_ap = _spin(0.0, 0.0, 100.0, 0.1, 2)
        self.r_rough = _combo(rm.ROUGHNESS)
        self.r_inf = _combo(rm.INFILLING)
        self.r_wea = _combo(rm.WEATHERING)
        self.r_gw = _combo(rm.GROUNDWATER)
        self.r_adj = _spin(0.0, -60.0, 0.0, 1.0, 0)
        for label, wdg in (
            ("Tek eksenli basınç dayanımı, MPa", self.r_ucs), ("RQD, %", self.r_rqd),
            ("Süreksizlik aralığı, m", self.r_sp), ("Süreklilik, m", self.r_pers),
            ("Açıklık, mm", self.r_ap), ("Pürüzlülük", self.r_rough),
            ("Dolgu", self.r_inf), ("Bozunma", self.r_wea), ("Yeraltı suyu", self.r_gw),
            ("Yönelim düzeltmesi (<= 0)", self.r_adj),
        ):  # fmt: skip
            f.addRow(label, wdg)
        self._button(f, "RMR hesapla", self.rmr)
        return w

    def rmr(self) -> None:
        self._run(
            "rmr", ucs=self.r_ucs.value(), rqd=self.r_rqd.value(), spacing=self.r_sp.value(),
            condition=None, persistence=self.r_pers.value(), aperture=self.r_ap.value(),
            roughness=self.r_rough.currentText(), infilling=self.r_inf.currentText(),
            weathering=self.r_wea.currentText(), groundwater=self.r_gw.currentText(),
            adjustment=self.r_adj.value(),
        )  # fmt: skip

    def _q_tab(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.q_rqd = _spin(0.0, 0.0, 100.0, 5.0, 0)
        self.q_jn = _spin(0.0, 0.0, 20.0, 0.5, 1)
        self.q_jr = _spin(0.0, 0.0, 4.0, 0.5, 1)
        self.q_ja = _spin(0.0, 0.0, 20.0, 0.25, 2)
        self.q_jw = _spin(0.0, 0.0, 1.0, 0.05, 2)
        self.q_srf = _spin(0.0, 0.0, 400.0, 0.5, 1)
        for label, wdg in (
            ("RQD, %", self.q_rqd), ("Jn (takım sayısı)", self.q_jn),
            ("Jr (pürüzlülük)", self.q_jr), ("Ja (alterasyon)", self.q_ja),
            ("Jw (su)", self.q_jw), ("SRF (gerilme)", self.q_srf),
        ):  # fmt: skip
            f.addRow(label, wdg)
        self._button(f, "Q ve GSI hesapla", self.q)
        return w

    def q(self) -> None:
        self._run(
            "q", rqd=self.q_rqd.value(), jn=self.q_jn.value(), jr=self.q_jr.value(),
            ja=self.q_ja.value(), jw=self.q_jw.value(), srf=self.q_srf.value(),
        )  # fmt: skip

    def _smr_tab(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.s_rmr = _spin(0.0, 0.0, 100.0, 1.0, 0)
        self.s_joint = QLineEdit()
        self.s_joint.setPlaceholderText("eğim/eğim yönü, ör. 40/100")
        self.s_slope = QLineEdit()
        self.s_slope.setPlaceholderText("eğim/eğim yönü, ör. 60/110")
        self.s_mode = _combo(["planar", "toppling"])
        self.s_method = _combo(rm.F4)
        for label, wdg in (
            ("Temel RMR89", self.s_rmr), ("Süreksizlik", self.s_joint), ("Şev", self.s_slope),
            ("Kayma türü", self.s_mode), ("Kazı yöntemi", self.s_method),
        ):  # fmt: skip
            f.addRow(label, wdg)
        self._button(f, "SMR hesapla", self.smr)
        return w

    def smr(self) -> None:
        self._run(
            "smr", rmr_basic=self.s_rmr.value(), joint=self.s_joint.text(),
            slope=self.s_slope.text(), mode=self.s_mode.currentText(),
            method=self.s_method.currentText(),
        )  # fmt: skip

    def _hb_tab(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.h_sci = _spin(0.0, 0.0, 400.0, 5.0, 1)
        self.h_gsi = _spin(0.0, 0.0, 100.0, 1.0, 0)
        self.h_mi = _spin(0.0, 0.0, 40.0, 1.0, 1)
        self.h_d = _spin(0.0, 0.0, 1.0, 0.1, 2)
        self.h_s3 = _spin(0.0, 0.0, 200.0, 0.5, 3)
        self.h_ei = _spin(0.0, 0.0, 200000.0, 1000.0, 0)
        for label, wdg in (
            ("Sağlam kaya UCS, MPa", self.h_sci), ("GSI", self.h_gsi), ("mi", self.h_mi),
            ("Örselenme faktörü D", self.h_d), ("sigma3max, MPa", self.h_s3),
            ("Sağlam kaya modülü Ei, MPa (0: yok)", self.h_ei),
        ):  # fmt: skip
            f.addRow(label, wdg)
        self._button(f, "Hoek-Brown hesapla", self.hoek_brown)
        return w

    def hoek_brown(self) -> None:
        self._run(
            "hoek-brown", sigma_ci=self.h_sci.value(), gsi=self.h_gsi.value(),
            mi=self.h_mi.value(), d=self.h_d.value(), sigma3_max=self.h_s3.value(),
            application=None, unit_weight=None, depth=None, ei=self.h_ei.value() or None,
        )  # fmt: skip

    def _qs_tab(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.qs_q = _spin(0.0, 0.0, 1000.0, 0.1, 3)
        self.qs_esr = _spin(0.0, 0.0, 10.0, 0.1, 2)
        self.qs_span = _spin(0.0, 0.0, 100.0, 0.5, 1)
        self.qs_jr = _spin(0.0, 0.0, 4.0, 0.5, 1)
        self.qs_jn = _spin(0.0, 0.0, 20.0, 0.5, 1)
        self.qs_wall = _spin(0.0, 0.0, 100.0, 0.5, 1)
        for label, wdg in (
            ("Q", self.qs_q), ("ESR (kazı destek oranı)", self.qs_esr),
            ("Açıklık, m", self.qs_span), ("Jr", self.qs_jr), ("Jn (0: kullanma)", self.qs_jn),
            ("Duvar yüksekliği, m (0: yok)", self.qs_wall),
        ):  # fmt: skip
            f.addRow(label, wdg)
        self._button(f, "Açıklık, bulon boyu, tahkimat basıncı", self.q_support)
        return w

    def q_support(self) -> None:
        self._run(
            "q-support", q=self.qs_q.value(), esr=self.qs_esr.value(), span=self.qs_span.value(),
            jr=self.qs_jr.value(), jn=self.qs_jn.value() or None,
            wall_height=self.qs_wall.value() or None,
        )  # fmt: skip

    def _sg_tab(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.sg_h = _spin(0.0, 0.0, 100.0, 1.0, 1)
        self.sg_face = _spin(0.0, 0.0, 90.0, 1.0, 1)
        self.sg_berm = _spin(0.0, 0.0, 100.0, 0.5, 2)
        self.sg_n = _spin(1.0, 1.0, 200.0, 1.0, 0)
        self.sg_ramps = QLineEdit()
        self.sg_ramps.setPlaceholderText("rampa genişlikleri, ör. 30,30 (boş: yok)")
        self.sg_min = _spin(0.0, 0.0, 100.0, 0.5, 2)
        self.sg_ira = _spin(0.0, 0.0, 90.0, 1.0, 1)
        self.sg_solve = _combo(["hesapla", "berm genişliğini bul", "şev yüzü açısını bul"])
        for label, wdg in (
            ("Basamak yüksekliği, m", self.sg_h), ("Basamak yüzü açısı, derece", self.sg_face),
            ("Berm genişliği, m", self.sg_berm), ("Basamak sayısı", self.sg_n),
            ("Rampalar", self.sg_ramps), ("En küçük berm, m (0: yok)", self.sg_min),
            ("Hedef rampalar arası açı, derece", self.sg_ira), ("İşlem", self.sg_solve),
        ):  # fmt: skip
            f.addRow(label, wdg)
        self._button(f, "Şev açılarını hesapla", self.slope_geometry)
        return w

    def slope_geometry(self) -> None:
        mode = self.sg_solve.currentIndex()
        self._run(
            "slope-geometry", bench_height=self.sg_h.value(),
            face=None if mode == 2 else self.sg_face.value(),
            berm=None if mode == 1 else self.sg_berm.value(), benches=int(self.sg_n.value()),
            ramps=self.sg_ramps.text(), min_berm=self.sg_min.value() or None,
            target_ira=self.sg_ira.value() if mode else None, csv=None,
        )  # fmt: skip

    def _tp_tab(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.tp_h = _spin(0.0, 0.0, 2000.0, 1.0, 1)
        self.tp_face = _spin(0.0, 0.0, 90.0, 1.0, 1)
        self.tp_upper = _spin(0.0, 0.0, 89.0, 1.0, 1)
        self.tp_base = _spin(0.0, 0.0, 89.0, 1.0, 1)
        self.tp_dx = _spin(0.0, 0.0, 100.0, 0.5, 2)
        self.tp_n = _spin(0.0, 0.0, 10000.0, 1.0, 0)
        self.tp_gamma = _spin(0.0, 0.0, 40.0, 0.5, 2)
        self.tp_phid = _spin(0.0, 0.0, 70.0, 1.0, 1)
        self.tp_phib = _spin(0.0, 0.0, 70.0, 1.0, 1)
        for label, wdg in (
            ("Şev yüksekliği, m", self.tp_h), ("Şev yüzü açısı, derece", self.tp_face),
            ("Üst şev açısı, derece", self.tp_upper), ("Blok tabanı eğimi, derece", self.tp_base),
            ("Blok genişliği, m", self.tp_dx), ("Blok sayısı (0: otomatik)", self.tp_n),
            ("Birim hacim ağırlık, kN/m3", self.tp_gamma),
            ("Blok yüzleri sürtünme açısı, derece", self.tp_phid),
            ("Taban sürtünme açısı, derece", self.tp_phib),
        ):  # fmt: skip
            f.addRow(label, wdg)
        self._button(f, "Devrilme analizini yap", self.toppling)
        return w

    def toppling(self) -> None:
        self._run(
            "toppling", height=self.tp_h.value(), face=self.tp_face.value(),
            upper=self.tp_upper.value(), base=self.tp_base.value(), dx=self.tp_dx.value(),
            blocks=int(self.tp_n.value()) or None, unit_weight=self.tp_gamma.value(),
            side_friction=self.tp_phid.value(), base_friction=self.tp_phib.value(),
        )  # fmt: skip

    def _pi_tab(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.pi_w = _spin(0.0, 0.0, 200.0, 0.5, 2)
        self.pi_l = _spin(0.0, 0.0, 1000.0, 0.5, 2)
        self.pi_room = _spin(0.0, 0.0, 100.0, 0.5, 2)
        self.pi_cc = _spin(0.0, 0.0, 100.0, 0.5, 2)
        self.pi_h = _spin(0.0, 0.0, 100.0, 0.5, 2)
        self.pi_depth = _spin(0.0, 0.0, 5000.0, 10.0, 1)
        self.pi_gamma = _spin(0.0, 0.0, 0.05, 0.001, 4)
        self.pi_method = _combo(PILLAR_METHODS)
        self.pi_k = _spin(0.0, 0.0, 1000.0, 1.0, 3)
        self.pi_a = _spin(0.0, 0.0, 10.0, 0.01, 3)
        self.pi_b = _spin(0.0, 0.0, 10.0, 0.01, 3)
        self.pi_size = _spin(1.0, 0.0, 1.0, 0.01, 3)
        self.pi_fs = _spin(0.0, 0.0, 10.0, 0.1, 2)
        for label, wdg in (
            ("Topuk genişliği w, m", self.pi_w), ("Topuk boyu l, m (0: şerit topuk)", self.pi_l),
            ("Oda genişliği, m", self.pi_room), ("Ara galeri genişliği, m", self.pi_cc),
            ("Topuk yüksekliği h, m", self.pi_h), ("Derinlik, m", self.pi_depth),
            ("Birim hacim ağırlık, MN/m3", self.pi_gamma), ("Dayanım bağıntısı", self.pi_method),
            ("K / s1 / UCS, MPa", self.pi_k), ("a / A / C1", self.pi_a), ("b / B / C2", self.pi_b),
            ("Lunder-Pakalnis boyut katsayısı", self.pi_size),
            ("Hedef FS (0: yok)", self.pi_fs),
        ):  # fmt: skip
            f.addRow(label, wdg)
        self._button(f, "Topuk yükü, dayanımı ve FS", self.pillar)
        return w

    def pillar(self) -> None:
        self._run(
            "pillar", width=self.pi_w.value(), length=self.pi_l.value() or None,
            room=self.pi_room.value(), crosscut=self.pi_cc.value(), height=self.pi_h.value(),
            depth=self.pi_depth.value(), unit_weight=self.pi_gamma.value(),
            method=PILLAR_METHODS[self.pi_method.currentText()], k=self.pi_k.value(),
            a=self.pi_a.value(), b=self.pi_b.value(), size_factor=self.pi_size.value(),
            target_fs=self.pi_fs.value() or None,
        )  # fmt: skip
