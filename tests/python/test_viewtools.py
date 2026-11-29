"""3D view tools (E-CD-04): exact clipping box, identification and labels on known answers."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pytest

from minecore.blockmodel import BlockModel, Grid
from minecore.cli import main
from minecore.drillholes import DrillholeDatabase
from minecore.drillholes.importer import import_folder
from minecore.project import Project
from minecore.solids import Solid, save_solid
from minecore.strings import String, save_strings
from minecore.surfaces import Surface, save_surface
from minecore.viewtools import (
    ClipBox,
    LabelOptions,
    Scene,
    box_report,
    clip_mesh,
    clip_polyline,
    closest_on_triangles,
    fit_box,
    identify,
    make_labels,
    triangle_areas,
)


def _cube(lo: float, hi: float) -> Solid:
    return ClipBox.from_bounds((lo, lo, lo), (hi, hi, hi)).solid()


def test_box_solid_is_closed_and_outward() -> None:
    s = ClipBox((1.0, 2.0, 3.0), (2.0, 4.0, 6.0), 30.0).solid()
    assert s.open_edges() == 0
    assert s.volume() == pytest.approx(48.0)
    from minecore.solidtools import verify  # noqa: PLC0415

    assert verify(s).valid


def test_clip_polyline_axis_and_rotated() -> None:
    line = np.array([[-10.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    pieces = clip_polyline(line, ClipBox((0.0, 0.0, 0.0), (4.0, 4.0, 4.0)))
    assert len(pieces) == 1
    assert pieces[0][:, 0] == pytest.approx([-2.0, 2.0])
    # square turned 45 degrees: the x axis crosses it along the diagonal
    pieces = clip_polyline(line, ClipBox((0.0, 0.0, 0.0), (4.0, 4.0, 4.0), 45.0))
    assert np.linalg.norm(pieces[0][1] - pieces[0][0]) == pytest.approx(4.0 * math.sqrt(2))
    # a polyline leaving and re-entering gives two pieces; vertices inside are kept
    zig = np.array([[-1.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 1.0, 0.0], [-1.0, 1.0, 0.0]])
    pieces = clip_polyline(zig, ClipBox((0.0, 0.0, 0.0), (4.0, 4.0, 4.0)))
    assert len(pieces) == 2
    assert sum(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in pieces) == 6.0
    inner = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    pieces = clip_polyline(inner, ClipBox((0.0, 0.0, 0.0), (4.0, 4.0, 4.0)))
    assert len(pieces) == 1
    assert len(pieces[0]) == 3


def test_clip_mesh_areas() -> None:
    plane = np.array([[-50.0, -50.0, 0.0], [50.0, -50.0, 0.0], [50.0, 50.0, 0.0],
                      [-50.0, 50.0, 0.0]])  # fmt: skip
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    for az in (0.0, 30.0, 77.0):
        v, t = clip_mesh(plane, tris, ClipBox((3.0, -4.0, 0.0), (10.0, 20.0, 5.0), az))
        true, plan = triangle_areas(v, t)
        assert true.sum() == pytest.approx(200.0)
        assert plan.sum() == pytest.approx(200.0)
    tilted = plane.copy()
    tilted[:, 2] = tilted[:, 0]  # 45 degree plane z = x
    v, t = clip_mesh(tilted, tris, ClipBox((0.0, 0.0, 0.0), (10.0, 10.0, 100.0)))
    true, plan = triangle_areas(v, t)
    assert plan.sum() == pytest.approx(100.0)
    assert true.sum() == pytest.approx(100.0 * math.sqrt(2))
    # a thin box cuts the tilted plane by its z faces: plan strip 2 m wide
    v, t = clip_mesh(tilted, tris, ClipBox((0.0, 0.0, 0.0), (100.0, 10.0, 2.0)))
    assert triangle_areas(v, t)[1].sum() == pytest.approx(20.0)


def test_closest_point_on_triangle_regions() -> None:
    a, b, c = np.array([[0.0, 0, 0]]), np.array([[10.0, 0, 0]]), np.array([[0.0, 10, 0]])
    cases = {
        (2.0, 2.0, 5.0): (2.0, 2.0, 0.0),  # face
        (-3.0, -3.0, 1.0): (0.0, 0.0, 0.0),  # vertex a
        (14.0, -1.0, 0.0): (10.0, 0.0, 0.0),  # vertex b
        (5.0, -2.0, 0.0): (5.0, 0.0, 0.0),  # edge ab
        (-2.0, 5.0, 0.0): (0.0, 5.0, 0.0),  # edge ac
        (6.0, 6.0, 0.0): (5.0, 5.0, 0.0),  # edge bc
    }
    for p, q in cases.items():
        assert closest_on_triangles(np.array(p), a, b, c)[0] == pytest.approx(q)


def _holes(tmp_path: Path) -> Path:
    folder = tmp_path / "dh"
    folder.mkdir()
    (folder / "collar.csv").write_text("hole_id,x,y,z,depth\nV1,0,0,100,100\nV2,50,0,100,100\n")
    rows = ["hole_id,from,to,au"]
    for hole in ("V1", "V2"):
        rows += [f"{hole},{d},{d + 10},{d // 10}" for d in range(0, 100, 10)]
    (folder / "assay.csv").write_text("\n".join(rows) + "\n")
    return folder


def _project(tmp_path: Path) -> Project:
    project = Project.create(tmp_path / "v.mcproj", "v")
    db = DrillholeDatabase.create(project, "DH")
    import_folder(db, _holes(tmp_path))
    grid = Grid((-5.0, -5.0, 0.0), (1.0, 1.0, 1.0), (10, 10, 100))
    c = grid.centroids()
    BlockModel.create(project, "BM", grid).set_attributes(
        {"au": c[:, 2] / 100.0, "sg": np.full(grid.blocks, 2.5)}, {}, "au"
    )
    xx, yy = np.meshgrid(np.linspace(-100, 100, 5), np.linspace(-100, 100, 5))
    save_surface(project, "topo", Surface(np.column_stack([xx.ravel(), yy.ravel(),
                                                          100 + 0 * xx.ravel()])))  # fmt: skip
    save_solid(project, "ore", _cube(0.0, 10.0))
    ring = np.array([[0.0, 0, 90], [20, 0, 90], [20, 20, 90], [0, 20, 90]])
    save_strings(project, "toe", [String(ring, True)])
    return project


def test_box_report_known_answers(tmp_path: Path) -> None:
    project = _project(tmp_path)
    scene = Scene.load(project, model="BM")
    # around V1 only, z 45..75 = depth 25..55
    box = ClipBox((0.0, 0.0, 60.0), (8.0, 8.0, 30.0))
    r = box_report(scene, box, drill=[("assay", "au")], attribute="au", density="sg")
    assert r.holes == 1
    assert r.hole_length == pytest.approx(30.0)
    s = r.samples[0]
    assert s.intervals == 4
    assert s.length == pytest.approx(30.0)
    assert s.mean == pytest.approx((2 * 5 + 3 * 10 + 4 * 10 + 5 * 5) / 30.0)
    assert (s.minimum, s.maximum) == (2.0, 5.0)
    # block centroids x, y in -4.5..4.5 (8 of 10 inside |x| <= 4), z 45.5..74.5
    assert r.blocks == 8 * 8 * 30
    assert r.block_tonnes == pytest.approx(r.blocks * 2.5)
    assert r.block_mean == pytest.approx(0.6)
    # solid cube 0..10 against box x, y -4..4, z 45..75: no overlap
    assert r.solids["ore"][0] == 0.0
    box2 = ClipBox((10.0, 10.0, 10.0), (10.0, 10.0, 10.0))
    r2 = box_report(scene, box2)
    assert r2.solids["ore"][0] == pytest.approx(125.0)
    assert r2.solids["ore"][1] == pytest.approx(3 * 25.0)  # three faces inside
    box3 = ClipBox((0.0, 0.0, 90.0), (20.0, 10.0, 30.0))
    r3 = box_report(scene, box3)
    assert r3.surfaces["topo"] == pytest.approx((200.0, 200.0))
    assert r3.strings["toe"][0] == 2
    assert r3.strings["toe"][1] == pytest.approx(15.0)  # 10 along x, 5 along y
    project.close()


def test_identify_and_labels(tmp_path: Path) -> None:
    project = _project(tmp_path)
    scene = Scene.load(project, model="BM")
    hits = identify(scene, (0.5, 0.2, 63.0), tolerance=2.0)
    kinds = [h.kind for h in hits]
    assert kinds[0] == "block"
    assert hits[0].info["k"] == 63
    assert hits[0].info["au"] == pytest.approx(0.635)
    hole = next(h for h in hits if h.kind == "hole")
    assert hole.name == "V1"
    assert hole.info["depth"] == pytest.approx(37.0, abs=0.05)
    assert hole.distance == pytest.approx(math.hypot(0.5, 0.2), abs=1e-3)
    assert hole.info["assay.au"] == 3.0
    hits = identify(scene, (5.0, 5.0, 5.0), tolerance=0.5)
    solid = next(h for h in hits if h.kind == "solid")
    assert solid.info["inside"]
    assert solid.info["shell_distance"] == pytest.approx(5.0)
    hits = identify(scene, (10.0, -1.0, 92.0), tolerance=9.0)
    st = next(h for h in hits if h.kind == "string")
    assert st.distance == pytest.approx(math.hypot(1.0, 2.0))
    assert st.info["chainage"] == pytest.approx(10.0)
    surf = next(h for h in hits if h.kind == "surface")
    assert surf.info["dz"] == pytest.approx(-8.0)
    labels, _ = make_labels(
        scene,
        LabelOptions(
            hole_depth=True,
            depth_ticks=25,
            interval=("assay", "au"),
            decimals=1,
            interval_minimum=5,
            string_z_every=2,
            object_names=True,
        ),
    )
    texts = [lb.text for lb in labels]
    assert {"V1", "V2", "V1 100.0 m", "25", "100"} <= set(texts)
    assert texts.count("5.0") == 2
    assert "4.0" not in texts
    assert texts.count("90.0") == 2  # vertices 1 and 3 of the toe
    assert {"topo", "ore"} <= set(texts)
    box = ClipBox((0.0, 0.0, 50.0), (10.0, 10.0, 100.0))
    labels, notes = make_labels(scene, LabelOptions(block_attribute="au", block_limit=10), box)
    assert notes
    assert not any(lb.layer == "block" for lb in labels)
    assert all(lb.text != "V2" for lb in labels)
    fit = fit_box([np.array([[0.0, 0, 0], [10, 20, 30]])], padding=1.0)
    assert fit.size == pytest.approx((12.0, 22.0, 32.0))
    project.close()


def test_cli_view(tmp_path: Path) -> None:
    project = _project(tmp_path)
    path = str(project.path)
    project.close()
    buf = io.StringIO()
    dxf = tmp_path / "box.dxf"
    code = main(["view", "box-report", path, "--box", "0", "0", "60", "8", "8", "30",
                 "--model", "BM", "--attribute", "au", "--density", "sg",
                 "--drill", "assay/au", "--dxf", str(dxf)], buf)  # fmt: skip
    assert code == 0, buf.getvalue()
    text = buf.getvalue()
    assert "holes 1, length 30.00 m" in text
    assert "assay/au: 4 intervals, 30.00 m, mean 3.5" in text
    assert "blocks 1,920" in text
    assert "POLYLINE" in dxf.read_text()
    buf = io.StringIO()
    code = main(["view", "identify", path, "--at", "0.5", "0.2", "63", "--tolerance", "2",
                 "--model", "BM"], buf)  # fmt: skip
    assert code == 0, buf.getvalue()
    assert "block BM" in buf.getvalue()
    assert "hole V1" in buf.getvalue()
    buf = io.StringIO()
    out = tmp_path / "lab.csv"
    code = main(["view", "labels", path, "--interval", "assay/au", "--decimals", "1",
                 "--bounds", "-5", "-5", "0", "5", "5", "100", "--out", str(out)], buf)  # fmt: skip
    assert code == 0, buf.getvalue()
    rows = out.read_text().splitlines()
    assert rows[0] == "x,y,z,text,layer"
    assert len(rows) == 1 + 1 + 10  # header, V1 name, 10 values
    code = main(["view", "labels", path, "--out", str(tmp_path / "lab.dxf")], io.StringIO())
    assert code == 0
    assert "TEXT" in (tmp_path / "lab.dxf").read_text()
