"""Drawing sheets: true scale, oblique section geometry, batch sections, CLI."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from minecore.blockmodel import BlockModel, Grid
from minecore.cli import main
from minecore.project import Project
from minecore.sheets import (
    Layers,
    PlanView,
    SectionLine,
    SheetError,
    SheetSpec,
    TitleBlock,
    View,
    block_polygons,
    clip_to_slab,
    draw_sheets,
    fit_scale,
    layout,
    scale_bar_length,
    section_series,
    solid_outline,
)
from minecore.solids import Solid, save_solid
from minecore.strings import String, save_strings
from minecore.surfaces import Surface, save_surface


def _box(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> Solid:
    v = np.array(
        [[(hi if b & 1 else lo)[0], (hi if b & 2 else lo)[1], (hi if b & 4 else lo)[2]]
         for b in range(8)]
    )  # fmt: skip
    quads = ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))
    tris = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    return Solid(v.astype(float), np.array(tris, np.int64))


def _project(tmp_path: Path) -> Project:
    project = Project.create(tmp_path / "p.mcproj", "Deneme")
    grid = Grid((1000.0, 2000.0, 0.0), (10.0, 10.0, 10.0), (10, 10, 5))
    model = BlockModel.create(project, "BM", grid)
    model.set_attributes({"au": grid.centroids()[:, 2] / 10.0}, {"au": {"unit": "g/t"}}, "au")
    xx, yy = np.meshgrid(np.linspace(990, 1110, 13), np.linspace(1990, 2110, 13))
    topo = np.column_stack([xx.ravel(), yy.ravel(), 45.0 + 0.05 * (xx.ravel() - 1000)])
    save_surface(project, "topo", Surface(topo))
    save_solid(project, "ore", _box((1020.0, 2020.0, 10.0), (1060.0, 2050.0, 40.0)))
    ring = np.array([[1010, 2010, 30], [1090, 2010, 30], [1090, 2090, 30], [1010, 2090, 30.0]])
    save_strings(project, "bench", [String(ring, True)])
    return project


def test_line_frame_and_series() -> None:
    line = SectionLine.through((0.0, 0.0), (100.0, 0.0), "A")
    assert line.azimuth == pytest.approx(90.0)
    assert line.length == pytest.approx(100.0)
    assert line.look_azimuth == pytest.approx(0.0)  # east-west section looking north
    assert line.distance(np.array([[50.0, -5.0]]))[0] == pytest.approx(5.0)  # viewer side
    series = section_series(line, 25.0, 4)
    assert [s.name for s in series] == ["S-01", "S-02", "S-03", "S-04"]
    assert [s.y for s in series] == pytest.approx([0.0, 25.0, 50.0, 75.0])  # away from viewer
    with pytest.raises(SheetError):
        section_series(line, 0.0, 3)


def test_scale_choice_and_bar() -> None:
    vp = layout(SheetSpec()).viewport  # A3 landscape
    assert fit_scale(700.0, 100.0, (vp[2], vp[3]), 1.0) == 2500  # 700 m on 295 mm
    assert fit_scale(800.0, 100.0, (vp[2], vp[3]), 1.0) == 5000
    assert fit_scale(80.0, 10.0, (vp[2], vp[3]), 1.0) == 500
    ground, n = scale_bar_length(77.0, 1000)
    assert n == 5
    assert ground * 1000 / 1000 <= 77.0 * 0.9  # fits the column
    assert ground == pytest.approx(50.0)


def test_oblique_block_section_is_exact() -> None:
    grid = Grid((0.0, 0.0, 0.0), (10.0, 10.0, 10.0), (10, 10, 2))
    # Diagonal through block corners: every diagonal block over 10*sqrt(2) m.
    diag = SectionLine.through((0.0, 0.0), (100.0, 100.0))
    flat, polys = block_polygons(grid, diag)
    width = polys[:, 1, 0] - polys[:, 0, 0]
    assert len(flat) == 20
    assert width == pytest.approx(np.full(20, 10 * math.sqrt(2)))
    # 30 degrees from north: the line leaves the grid at y = 100.
    line = SectionLine(0.0, 0.0, 30.0, 200.0)
    flat, polys = block_polygons(grid, line)
    per_level = (polys[:, 1, 0] - polys[:, 0, 0]).sum() / 2
    assert per_level == pytest.approx(100.0 / math.cos(math.radians(30.0)))
    # Rotated model: same answer in the model frame.
    # Rotated model (y axis at azimuth 30): its own diagonal runs at azimuth 75.
    rot = Grid((0.0, 0.0, 0.0), (10.0, 10.0, 10.0), (10, 10, 2), azimuth=30.0)
    _, polys = block_polygons(rot, SectionLine(0.0, 0.0, 75.0, 500.0))
    assert (polys[:, 1, 0] - polys[:, 0, 0]).sum() / 2 == pytest.approx(100 * math.sqrt(2))


def test_oblique_solid_cut_perimeter() -> None:
    box = _box((0.0, 0.0, 0.0), (100.0, 100.0, 50.0))
    segs = solid_outline(box, SectionLine.through((-10.0, -10.0), (110.0, 110.0)))
    length = np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1).sum()
    assert length == pytest.approx(2 * (100 * math.sqrt(2) + 50.0))
    plan = solid_outline(box, PlanView(25.0))
    assert np.linalg.norm(plan[:, 1] - plan[:, 0], axis=1).sum() == pytest.approx(400.0)


def test_slab_clipping_is_exact() -> None:
    pts = np.array([[0.0, -10.0], [0.0, 10.0], [5.0, 10.0]])
    d = pts[:, 1]
    pieces = clip_to_slab(pts, d, 2.0)
    assert len(pieces) == 1
    assert pieces[0] == pytest.approx(np.array([[0.0, -2.0], [0.0, 2.0]]))
    zig = np.array([[0.0, 0.0], [1.0, 5.0], [2.0, 0.0], [3.0, 1.0]])
    pieces = clip_to_slab(zig, zig[:, 1], 1.0)
    assert len(pieces) == 2
    assert pieces[1] == pytest.approx(np.array([[1.8, 1.0], [2.0, 0.0], [3.0, 1.0]]))


@pytest.mark.parametrize("paper", ["A4", "A3", "A1"])
def test_plan_sheet_is_at_true_scale(tmp_path: Path, paper: str) -> None:
    project = _project(tmp_path)
    spec = SheetSpec(paper=paper, scale=500, title=TitleBlock(title="Basamak 30"))
    layers = Layers(model="BM", attribute="au", classes=(1.0, 2.0, 3.0), surfaces=("topo",),
                    contour_interval=1.0, solids=("ore",), strings=("bench",))  # fmt: skip
    out = tmp_path / "plan.pdf"
    index = tuple(section_series(SectionLine.through((1000, 2030), (1100, 2030)), 20.0, 3))
    r = draw_sheets(project, [PlanView(25.0, index)], layers, spec, out)
    page = r.pages[0]
    _, _, vw, vh = page.viewport_mm
    h0, v0, h1, v1 = page.window
    # 1 mm on paper is 0.5 m on the ground (1:500), both ways.
    assert (h1 - h0) == pytest.approx(vw * 500 / 1000)
    assert (v1 - v0) == pytest.approx(vh * 500 / 1000)
    assert out.read_bytes().count(b"/Type /Page\n") + out.read_bytes().count(b"/Type /Page ") >= 1
    assert page.counts["blocks"] == 100
    assert page.counts["solid:ore"] > 0
    assert page.counts["strings:bench"] == 1
    assert page.counts["index_lines"] == 3
    assert page.counts["surface:topo"] > 5
    project.close()


def test_figure_axes_match_the_scale(tmp_path: Path) -> None:
    # Check the drawn figure itself, not only the page record.
    from minecore import sheets  # noqa: PLC0415

    project = _project(tmp_path)
    spec = SheetSpec(paper="A3", scale=1000)
    data = sheets._Data(project, Layers(model="BM", attribute="au"), None)
    lay = sheets.layout(spec)
    window = sheets._window(spec, data.extent(PlanView(25.0), Layers()), (lay.viewport[2],
                            lay.viewport[3]), 1000, 1.0)  # fmt: skip
    fig, _ = sheets._draw_page(data, PlanView(25.0), Layers(model="BM", attribute="au"), spec,
                               TitleBlock(), lay, 1000, window, [])  # fmt: skip
    map_ax = fig.axes[1]
    pos = map_ax.get_position()
    width_mm = pos.width * fig.get_figwidth() * 25.4
    height_mm = pos.height * fig.get_figheight() * 25.4
    x0, x1 = map_ax.get_xlim()
    y0, y1 = map_ax.get_ylim()
    assert (x1 - x0) / width_mm * 1000 == pytest.approx(1000.0)
    assert (y1 - y0) / height_mm * 1000 == pytest.approx(1000.0)
    project.close()


def test_section_series_pdf_and_png(tmp_path: Path) -> None:
    project = _project(tmp_path)
    first = SectionLine(1000.0, 2010.0, 90.0, 100.0)
    sections = section_series(first, 25.0, 3)
    layers = Layers(model="BM", attribute="au", surfaces=("topo",), solids=("ore",),
                    strings=("bench",), width=10.0)  # fmt: skip
    spec = SheetSpec(exaggeration=2.0)
    views: list[View] = [PlanView(index=tuple(sections)), *sections]
    r = draw_sheets(project, views, layers, spec, tmp_path / "seri.pdf")
    assert len(r.pages) == 4
    assert {p.scale for p in r.pages[1:]} == {r.pages[1].scale}  # one scale for all sections
    pdf = (tmp_path / "seri.pdf").read_bytes()
    assert pdf.count(b"/Type /Page\n") + pdf.count(b"/Type /Page ") + pdf.count(b"/Type/Page") >= 4
    s1, s2 = r.pages[1], r.pages[2]
    assert s1.counts["blocks"] == 10 * 5  # one row of columns, five levels
    assert s2.counts["solid:ore"] > 0  # y = 2035 crosses the ore box
    assert s1.counts["solid:ore"] == 0
    assert s1.counts["surface:topo"] > 10
    # Vertical exaggeration: the vertical ground span is half the horizontal per mm.
    h0, v0, h1, v1 = s1.window
    vw, vh = s1.viewport_mm[2:]
    assert (v1 - v0) / vh == pytest.approx((h1 - h0) / vw / 2.0)
    pngs = draw_sheets(project, sections[:2], layers, SheetSpec(dpi=60), tmp_path / "k.png")
    assert [p.name for p in pngs.files] == ["k_01.png", "k_02.png"]
    assert all(p.stat().st_size > 1000 for p in pngs.files)
    project.close()


def test_drillholes_on_a_section(tmp_path: Path) -> None:
    from minecore.drillholes import DrillholeDatabase  # noqa: PLC0415
    from minecore.drillholes.importer import import_folder  # noqa: PLC0415
    from minecore.drillholes.workflow import hole_geometry  # noqa: PLC0415
    from minecore.selftest import SAMPLE_DIR  # noqa: PLC0415

    project = Project.create(tmp_path / "d.mcproj", "d")
    db = DrillholeDatabase.create(project, "Sondajlar")
    import_folder(db, SAMPLE_DIR)
    assay = next(n for n in db.tables() if "assay" in n.lower())
    field = next(f.name for f in db.table_info(assay).fields if f.type.name == "NUMERIC")
    collars = np.array([g.collar for g in hole_geometry(db).values()])
    c = collars.mean(axis=0)
    line = SectionLine(float(c[0] - 300), float(c[1]), 90.0, 600.0)
    r = draw_sheets(project, [line, PlanView()], Layers(drill=(assay, field), width=50.0),
                    SheetSpec(), tmp_path / "s.svg", db=db)  # fmt: skip
    assert r.pages[0].counts["holes"] > 0
    assert r.pages[0].counts["samples"] > 0
    assert r.pages[1].counts["holes"] == len(collars)
    project.close()


def test_cli_sheet(tmp_path: Path) -> None:
    project = _project(tmp_path)
    path = str(project.path)
    project.close()
    out = tmp_path / "cli.pdf"
    import io  # noqa: PLC0415

    buf = io.StringIO()
    code = main(["sheet", "sections", path, "--start", "1000", "2010", "--azimuth", "90",
                 "--length", "100", "--spacing", "25", "--count", "3", "--index",
                 "--model", "BM", "--attribute", "au", "--surface", "topo", "--solid", "ore",
                 "--strings", "bench", "--width", "10", "--scale", "1000", "--title", "Kesitler",
                 "--drawn-by", "MK", "--out", str(out)], buf)  # fmt: skip
    assert code == 0, buf.getvalue()
    assert "4 pages" in buf.getvalue()
    assert "1:1000" in buf.getvalue()
    buf = io.StringIO()
    code = main(["sheet", "plan", path, "--z", "25", "--model", "BM", "--attribute", "au",
                 "--surface", "topo", "--contour-interval", "2", "--paper", "A4",
                 "--grid-style", "crosses", "--out", str(tmp_path / "plan.png")], buf)  # fmt: skip
    assert code == 0, buf.getvalue()
    assert (tmp_path / "plan.png").stat().st_size > 1000
    buf = io.StringIO()
    code = main(["sheet", "sections", path, "--line", "bench", "--out", str(tmp_path / "l.pdf"),
                 "--model", "BM", "--attribute", "au"], buf)  # fmt: skip
    assert code == 0, buf.getvalue()
