"""Rock mass classification dialog (offscreen Qt)."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget

from minecore.gui.rockmass import RockMassDialog


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_q_and_hoek_brown(qapp: QApplication) -> None:
    parent = QWidget()
    d = RockMassDialog(parent)
    for box, v in ((d.q_rqd, 80), (d.q_jn, 9), (d.q_jr, 3), (d.q_ja, 1), (d.q_jw, 1),
                   (d.q_srf, 1)):  # fmt: skip
        box.setValue(v)
    d.q()
    assert "Q = 26.7: good" in d.out.toPlainText()
    d.h_sci.setValue(50)
    d.h_gsi.setValue(50)
    d.h_mi.setValue(10)
    d.h_s3.setValue(5)
    d.hoek_brown()
    assert "phi'" in d.out.toPlainText()
    d.s_rmr.setValue(60)
    d.s_joint.setText("40/100")
    d.s_slope.setText("60/110")
    d.s_method.setCurrentText("presplit")
    d.smr()
    assert "SMR = 41.2" in d.out.toPlainText()


def test_q_support_and_slope_geometry(qapp: QApplication) -> None:
    parent = QWidget()
    d = RockMassDialog(parent)
    d.qs_q.setValue(4)
    d.qs_esr.setValue(1.6)
    d.qs_span.setValue(10)
    d.qs_jr.setValue(1.5)
    d.q_support()
    assert "roof bolt length 2.94 m" in d.out.toPlainText()
    d.sg_h.setValue(15)
    d.sg_face.setValue(70)
    d.sg_n.setValue(4)
    d.sg_ira.setValue(50)
    d.sg_solve.setCurrentIndex(1)
    d.slope_geometry()
    assert "inter-ramp angle 50.00 deg" in d.out.toPlainText()


def test_toppling_tab(qapp: QApplication) -> None:
    parent = QWidget()
    d = RockMassDialog(parent)
    for box, v in ((d.tp_h, 40), (d.tp_face, 70), (d.tp_upper, 5), (d.tp_base, 15),
                   (d.tp_dx, 4), (d.tp_gamma, 26), (d.tp_phid, 30), (d.tp_phib, 35)):  # fmt: skip
        box.setValue(v)
    d.toppling()
    assert "toe force" in d.out.toPlainText()


def test_pillar_tab(qapp: QApplication) -> None:
    parent = QWidget()
    d = RockMassDialog(parent)
    for box, v in ((d.pi_w, 10), (d.pi_l, 10), (d.pi_room, 6), (d.pi_cc, 6), (d.pi_h, 5),
                   (d.pi_depth, 500), (d.pi_gamma, 0.027), (d.pi_k, 133), (d.pi_a, 0.5),
                   (d.pi_b, 0.75)):  # fmt: skip
        box.setValue(v)
    d.pillar()
    assert "extraction ratio 60.9%" in d.out.toPlainText()
