"""Underground scan conformance: known answers (OC16)."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pytest

from minecore import pointcloud, solids, strings
from minecore.cli import main
from minecore.project import Project
from minecore.solids import Solid
from minecore.strings import String
from minecore.survey import excavation as ex

LINE = np.array([[0.0, 0.0, 100.0], [30.0, 0.0, 100.0]])


def _box_perimeter(x: np.ndarray, half: float, height: float) -> np.ndarray:
    us = np.arange(-half, half + 1e-9, 0.05)
    vs = np.arange(0.0, height + 1e-9, 0.05)
    ring = np.vstack(
        [np.column_stack([us, np.full_like(us, height)]),
         np.column_stack([np.full_like(vs, half), vs]),
         np.column_stack([np.full_like(vs, -half), vs]),
         np.column_stack([us, np.zeros_like(us)])]
    )  # fmt: skip
    pts = [np.column_stack([np.full(len(ring), xi), -ring[:, 0], 100 + ring[:, 1]]) for xi in x]
    return np.vstack(pts)


def test_arched_profile_area() -> None:
    p = ex.arched_profile(5.0, 4.0, 0.0)
    assert len(p) == 4
    a = ex.arched_profile(5.0, 4.0, 1.0, step_deg=0.5)
    r = (2.5**2 + 1) / 2  # arch radius
    seg = r * r * math.asin(2.5 / r) - 2.5 * (r - 1)  # circular segment
    area = 0.5 * abs(np.sum(a[:, 0] * np.roll(a[:, 1], -1) - np.roll(a[:, 0], -1) * a[:, 1]))
    assert area == pytest.approx(20 + seg, rel=1e-4)


def test_box_drive_overbreak_floor_left_out() -> None:
    scan = _box_perimeter(np.arange(0, 30.01, 0.25), 2.7, 4.2)
    r = ex.drive_conformance(
        scan, LINE, ex.arched_profile(5.0, 4.0), interval=10, slice_width=0.5, search=1.0
    )
    assert [s.chainage for s in r.sections] == [0, 10, 20, 30]
    s = r.sections[1]
    assert s.design_area == pytest.approx(20.0, rel=0.005)
    # 5.4 x 4.2 minus the two thin corner triangles under the corner rays.
    expect = 5.4 * 4.2 - 20 - 2 * 0.5 * 0.2 * (2 - 2 * 2.5 / 2.7)
    assert s.overbreak == pytest.approx(expect, rel=0.02)
    assert s.underbreak == pytest.approx(0.0, abs=0.02)
    # Largest radial gap: the ray through the scan's roof corner (2.7, 4.2).
    r_s = math.hypot(2.7, 2.2)
    assert s.max_over == pytest.approx(r_s - 2 / 2.2 * r_s, rel=0.06)
    assert r.overbreak_volume == pytest.approx(30 * expect, rel=0.02)
    assert len(ex.drive_strings(r)) == 4


def test_circular_profile_exact_ring() -> None:
    t = np.linspace(0, 2 * np.pi, 361)[:-1]
    design = np.column_stack([2 * np.cos(t), 2 + 2 * np.sin(t)])
    x = np.arange(0, 10.01, 0.25)
    ring = np.column_stack([1.8 * np.cos(t), 2 + 1.8 * np.sin(t)])
    scan = np.vstack([np.column_stack([np.full(len(ring), xi), -ring[:, 0], 100 + ring[:, 1]])
                      for xi in x])  # fmt: skip
    r = ex.drive_conformance(
        scan, LINE[:, :] * [1 / 3, 1, 1], design, interval=5, slice_width=0.5, search=1.0,
        include_floor=True,
    )  # fmt: skip
    s = r.sections[1]
    assert s.underbreak == pytest.approx(math.pi * (4 - 1.8**2), rel=0.01)
    assert s.overbreak == pytest.approx(0.0, abs=1e-9)
    assert s.coverage == 1.0


def test_not_star_shaped_refused() -> None:
    u_shape = np.array([[2, 0], [2, 4], [1, 4], [1, 1], [-1, 1], [-1, 4], [-2, 4], [-2, 0.0]])
    with pytest.raises(ex.ExcavationError, match="star-shaped"):
        ex.drive_conformance(np.zeros((0, 3)), LINE, u_shape, interval=5, slice_width=1,
                             search=1)  # fmt: skip


def _box(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> Solid:
    v = np.array([[(hi if b & 1 else lo)[0], (hi if b & 2 else lo)[1], (hi if b & 4 else lo)[2]]
                  for b in range(8)], np.float64)  # fmt: skip
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    tri = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    return Solid(v, np.array(tri, np.int64))


def test_stope_dilution_and_elos_by_wall() -> None:
    design = _box((0, 0, 0), (10, 10, 20))
    scan = _box((0.3, 0, 0), (10.5, 10, 20))  # 0.5 m slough on the east (hangingwall)
    r = ex.reconcile_stope(design, scan, hw_dip_direction=90.0, cell=0.1)
    assert r.design_volume == pytest.approx(2000)
    assert r.overbreak == pytest.approx(100, rel=1e-6)
    assert r.underbreak == pytest.approx(60, rel=1e-6)
    assert r.dilution_percent == pytest.approx(5.0)
    assert r.ore_loss_percent == pytest.approx(3.0)
    assert r.elos == pytest.approx(0.1)
    assert r.wall_areas["hangingwall"] == pytest.approx(200)
    assert r.wall_elos("hangingwall") == pytest.approx(0.5, rel=0.02)
    assert r.wall_elos("footwall") == pytest.approx(0.0, abs=0.01)
    assert "ELOS" in "\n".join(ex.stope_lines(r, density=2.7))


def test_cli_drive_and_stope(tmp_path: Path) -> None:
    proj = tmp_path / "u.mcproj"
    with Project.create(proj, "u") as project:
        scan = _box_perimeter(np.arange(0, 30.01, 0.25), 2.7, 4.2)
        pointcloud.save_cloud(project, "tarama", pointcloud.PointCloud(scan))
        strings.save_strings(project, "eksen", [String(LINE, False, "EKSEN")])
        solids.save_solid(project, "tasarim", _box((0, 0, 0), (10, 10, 20)))
        solids.save_solid(project, "cms", _box((0.3, 0, 0), (10.5, 10, 20)))
    out = io.StringIO()
    rc = main(
        ["survey", "drive-scan", str(proj), "tarama", "eksen", "--width", "5", "--wall", "4",
         "--interval", "10", "--slice", "0.5", "--search", "1", "--save", "profil",
         "--csv", str(tmp_path / "d.csv")],
        out=out,
    )  # fmt: skip
    assert rc == 0, out.getvalue()
    assert "4 scanned profiles saved" in out.getvalue()
    assert (tmp_path / "d.csv").read_text().startswith("chainage,")
    out = io.StringIO()
    rc = main(
        ["survey", "stope-scan", str(proj), "tasarim", "cms", "--hw-dip-dir", "90",
         "--cell", "0.2"],
        out=out,
    )  # fmt: skip
    assert rc == 0
    assert "unplanned dilution 5.0 %" in out.getvalue()
