"""Bench crest/toe extraction (OC15 part) on synthetic pits with known lines."""

from __future__ import annotations

import argparse
import io
import math
from pathlib import Path

import numpy as np
import pytest

from minecore import benchlines as bl
from minecore import cli_surfacetools, strings, surfaces
from minecore.project import Project
from minecore.strings import String
from minecore.surfaces import Surface

# Profile across a straight wall: (x, z) break points. Toe at x=10 (z 0),
# crest x=13 (z 10), toe x=23 (z 10), crest x=26 (z 20). Faces 73.3 deg.
BREAKS = [(0.0, 0.0), (10.0, 0.0), (13.0, 10.0), (23.0, 10.0), (26.0, 20.0), (40.0, 20.0)]


def _wall(origin: tuple[float, float] = (0.0, 0.0)) -> Surface:
    bx = np.array([p[0] for p in BREAKS])
    bz = np.array([p[1] for p in BREAKS])
    xs = np.unique(np.r_[np.arange(0.0, 40.0 + 1e-9, 1.0), bx])
    ys = np.arange(0.0, 20.0 + 1e-9, 1.0)
    gx, gy = np.meshgrid(xs, ys)
    z = np.interp(gx, bx, bz)
    pts = np.column_stack([gx.ravel() + origin[0], gy.ravel() + origin[1], z.ravel()])
    return Surface(pts)


def test_straight_wall_exact_lines() -> None:
    ex = bl.extract(_wall(), face_angle=45.0, min_length=1.0)
    crests, toes = ex.of(bl.CREST), ex.of(bl.TOE)
    assert len(crests) == 2
    assert len(toes) == 2
    assert [round(c.mean_z, 9) for c in crests] == [20.0, 10.0]
    assert [round(t.mean_z, 9) for t in toes] == [10.0, 0.0]
    for line, x in ((crests[0], 26.0), (crests[1], 13.0), (toes[0], 23.0), (toes[1], 10.0)):
        assert not line.closed
        np.testing.assert_allclose(line.points[:, 0], x, atol=1e-9)
        assert line.length == pytest.approx(20.0)
    # Face plan area: two faces 3 m wide x 20 m long.
    assert ex.face_plan_area == pytest.approx(120.0)


def test_utm_coordinates_and_simplify() -> None:
    ex = bl.extract(_wall((500000.0, 4500000.0)), 45.0, 1.0, simplify=0.01)
    assert len(ex.lines) == 4
    for line in ex.lines:
        assert len(line.points) == 2  # straight lines thin to their end points
        assert line.length == pytest.approx(20.0)


def test_face_angle_above_faces_finds_nothing() -> None:
    ex = bl.extract(_wall(), face_angle=80.0, min_length=0.0)
    assert ex.lines == []
    assert ex.face_triangles == 0


def _pit(n: int = 240) -> Surface:
    # Conical pit: floor r < 20 at z 0; toe r 20, crest r 24 (z 10); bench to
    # toe r 34, crest r 38 (z 20); rim to r 50. Rings carry every break.
    rings = [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0), (21.0, 2.5), (22.0, 5.0), (23.0, 7.5)]
    rings += [(24.0, 10.0), (27.0, 10.0), (31.0, 10.0), (34.0, 10.0)]
    rings += [(35.0, 12.5), (36.0, 15.0), (37.0, 17.5), (38.0, 20.0), (42.0, 20.0)]
    rings += [(46.0, 20.0), (50.0, 20.0)]
    pts = [[0.0, 0.0, 0.0]]
    for r, z in rings[1:]:
        t = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
        pts += np.column_stack([r * np.cos(t), r * np.sin(t), np.full(n, z)]).tolist()
    return Surface(np.asarray(pts))


def test_closed_pit_loops() -> None:
    ex = bl.extract(_pit(), face_angle=45.0, min_length=5.0)
    crests, toes = ex.of(bl.CREST), ex.of(bl.TOE)
    assert len(crests) == 2
    assert len(toes) == 2
    for line, r, z in (
        (crests[0], 38, 20),
        (crests[1], 24, 10),
        (toes[0], 34, 10),
        (toes[1], 20, 0),
    ):
        assert line.closed
        np.testing.assert_allclose(np.hypot(line.points[:, 0], line.points[:, 1]), r, rtol=1e-12)
        np.testing.assert_allclose(line.points[:, 2], z)
        # Perimeter of the regular 240-gon.
        assert line.length == pytest.approx(2 * 240 * r * math.sin(math.pi / 240))


def test_design_check_offset_known() -> None:
    ex = bl.extract(_wall(), 45.0, 1.0)
    design = [
        String(np.array([[26.5, -5.0, 20.0], [26.5, 25.0, 20.0]]), False, "TEPE"),
        String(np.array([[13.5, -5.0, 10.0], [13.5, 25.0, 10.0]]), False, "TEPE"),
        String(np.array([[10.0, -5.0, 0.0], [10.0, 25.0, 0.0]]), False, "TOPUK"),
    ]
    rows = bl.check_against_design(ex, design, {"TEPE": "crest", "TOPUK": "toe"}, 0.3, 1.0)
    crest = [r for r in rows if r.kind == "crest"]
    assert len(crest) == 2
    for r in crest:
        assert r.mean == pytest.approx(0.5)
        assert r.max == pytest.approx(0.5)
        assert r.within == 0.0
        assert r.samples == 21
    toe = [r for r in rows if r.kind == "toe"]
    # Upper toe (x 23) is 13 m from the only design toe; lower toe is on it.
    assert toe[0].mean == pytest.approx(13.0)
    assert toe[1].mean == pytest.approx(0.0)
    assert toe[1].within == 1.0


def test_invalid_inputs() -> None:
    with pytest.raises(bl.BenchLineError):
        bl.extract(_wall(), 0.0, 1.0)
    with pytest.raises(bl.BenchLineError):
        bl.extract(_wall(), 45.0, -1.0)
    ex = bl.extract(_wall(), 45.0, 1.0)
    with pytest.raises(bl.BenchLineError):
        bl.check_against_design(ex, [], {"A": "berm"}, 0.1, 1.0)
    with pytest.raises(bl.BenchLineError):
        bl.check_against_design(ex, [], {}, 0.1, 0.0)


def test_cli_crest_toe(tmp_path: Path) -> None:
    dxf = tmp_path / "kenar.dxf"
    csv = tmp_path / "kontrol.csv"
    with Project.create(tmp_path / "p.mcproj", "p") as project:
        surfaces.save_surface(project, "TARAMA", _wall())
        strings.save_strings(
            project,
            "tasarim",
            [String(np.array([[13.5, 0.0, 10.0], [13.5, 20.0, 10.0]]), False, "TEPE")],
        )
        args = argparse.Namespace(
            sf_command="crest-toe",
            surface="TARAMA",
            face_angle=45.0,
            min_length=1.0,
            simplify=0.0,
            save="kenarlar",
            dxf=str(dxf),
            design="tasarim",
            crest_layers=["TEPE"],
            toe_layers=[],
            tolerance=0.3,
            spacing=1.0,
            csv=str(csv),
        )
        out = io.StringIO()
        assert cli_surfacetools.run(project, args, out)
        text = out.getvalue()
        assert "2 crest and 2 toe lines" in text
        saved = strings.load_strings(project, "kenarlar")
        assert len(saved) == 4
        assert {s.layer for s in saved} == {"BASAMAK_UST_KENAR", "BASAMAK_ALT_KENAR"}
    assert dxf.exists()
    rows = csv.read_text(encoding="utf-8").splitlines()
    assert rows[0].startswith("kind,")
    assert len(rows) == 3
