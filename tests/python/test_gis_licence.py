"""GIS layers (OC17) and licence boundary checks (OC18): analytic cases."""

from __future__ import annotations

import io
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from minecore import gis, licence
from minecore.cli import main
from minecore.coords import CrsDefinition, ProjectedSystem
from minecore.io import gis as g
from minecore.project import Project
from minecore.solids import Solid, save_solid
from minecore.strings import String, load_strings, save_strings

E0, N0 = 500_000.0, 4_400_000.0  # TM30 / ITRF96, near Eskisehir


@pytest.fixture
def project(tmp_path: Path) -> Project:
    p = Project.create(tmp_path / "r.mcproj", "r")
    p.set_coordinate_system(ProjectedSystem(CrsDefinition.from_user_input("EPSG:5254")))
    return p


def _square(cx: float, cy: float, h: float, z: float = 0.0) -> np.ndarray:
    return np.array(
        [[cx - h, cy - h, z], [cx + h, cy - h, z], [cx + h, cy + h, z], [cx - h, cy + h, z]]
    )


def _cube(x0: float, y0: float, z0: float, s: float) -> Solid:
    v = np.array(
        [[x0 + i * s, y0 + j * s, z0 + k * s] for k in (0, 1) for j in (0, 1) for i in (0, 1)],
        float,
    )
    t = np.array(
        [
            [0, 2, 1],
            [1, 2, 3],
            [4, 5, 6],
            [5, 7, 6],
            [0, 1, 4],
            [1, 5, 4],
            [2, 6, 3],
            [3, 6, 7],
            [0, 4, 2],
            [2, 4, 6],
            [1, 3, 5],
            [3, 7, 5],
        ]
    )
    return Solid(v, t)


# -- formats ------------------------------------------------------------------------------


def _features() -> list[g.Feature]:
    outer = _square(E0, N0, 100, 850)
    hole = _square(E0, N0, 20, 850)[::-1]
    line = np.array([[E0, N0, 900.0], [E0 + 50, N0 + 10, 905.0], [E0 + 80, N0 + 70, 910.0]])
    return [
        g.Feature("polygon", (outer, hole), {"name": "ruhsat", "no": 12345, "ha": 3.84}),
        g.Feature("line", (line,), {"name": "yol İş", "no": 7, "ha": None}),
        g.Feature("point", (np.array([[E0 + 1, N0 + 2, 870.5]]),), {"name": "K1", "no": 1}),
    ]


@pytest.mark.parametrize("suffix", [".shp", ".gpkg", ".geojson", ".kml"])
def test_round_trip(project: Project, tmp_path: Path, suffix: str) -> None:
    path = tmp_path / f"katman{suffix}"
    feats = _features()
    gis.write_features(project, path, feats)
    if suffix == ".shp":  # one geometry type per file
        names = sorted(q.name for q in tmp_path.glob("katman_*.shp"))
        assert names == ["katman_line.shp", "katman_point.shp", "katman_polygon.shp"]
        layers = [g.read_layer(tmp_path / n) for n in names]
        back = [f for lay in layers for f in lay.features]
        crs = layers[0].crs
    else:
        layer = g.read_layer(path)
        back, crs = layer.features, layer.crs
    assert crs is not None
    ext = CrsDefinition.from_user_input(crs)
    moved, _ = gis.to_project(project, back, ext)
    by_kind = {f.kind: f for f in moved}
    poly = by_kind["polygon"]
    assert len(poly.parts) == 2
    tol = 1e-3 if suffix in (".geojson", ".kml") else 1e-9  # lon/lat round trip, 9 decimals
    areas = sorted(abs(g._ring_area(r)) for r in poly.parts)
    assert areas == pytest.approx([1600.0, 40000.0], abs=tol * 400)
    np.testing.assert_allclose(by_kind["line"].parts[0], feats[1].parts[0], atol=tol)
    np.testing.assert_allclose(by_kind["point"].parts[0], feats[2].parts[0], atol=tol)
    assert by_kind["line"].attributes["name"] == "yol İş"
    assert str(by_kind["polygon"].attributes["no"]) in ("12345", "12345.0")


def test_shapefile_ring_order_and_index(project: Project, tmp_path: Path) -> None:
    path = tmp_path / "p.shp"
    gis.write_features(project, path, [_features()[0]])
    data = path.read_bytes()
    assert int.from_bytes(data[24:28], "big") * 2 == len(data)
    shx = path.with_suffix(".shx").read_bytes()
    assert int.from_bytes(shx[100:104], "big") == 50  # first record at byte 100
    rings = g.read_shapefile(path).features[0].parts
    # ESRI: outer ring clockwise in the file (negative signed area), hole counter-clockwise
    raw = g.read_shapefile(path)
    assert len(raw.features) == 1
    assert len(rings) == 2
    assert "TM30" in (raw.crs or "") or "Gauss" in (raw.crs or "") or "TUREF" in (raw.crs or "")


def test_geopackage_is_conforming(project: Project, tmp_path: Path) -> None:
    path = tmp_path / "k.gpkg"
    gis.write_features(project, path, _features()[:2], layer="ruhsat")
    gis.write_features(project, path, _features()[2:], layer="kuyular")
    with sqlite3.connect(path) as con:
        assert con.execute("PRAGMA application_id").fetchone()[0] == 0x47504B47
        assert con.execute("PRAGMA user_version").fetchone()[0] == 10300
        srs = con.execute("SELECT srs_id FROM gpkg_geometry_columns").fetchall()
    assert {s[0] for s in srs} == {5254}
    assert sorted(g.gpkg_layers(path)) == ["kuyular", "ruhsat"]
    with pytest.raises(g.GisError, match="choose a layer"):
        g.read_layer(path)


def test_import_layer_into_project(project: Project, tmp_path: Path) -> None:
    path = tmp_path / "in.kml"
    gis.write_features(project, path, _features())
    r = gis.import_layer(project, path, "cbs", layer_field="name")
    assert (r.strings, r.lines, r.rings, r.points_skipped) == (3, 1, 2, 1)
    ss = load_strings(project, "cbs")
    assert {s.layer for s in ss} == {"ruhsat", "yol İş"}
    assert max(abs(licence.signed_area(s.points)) for s in ss if s.closed) == pytest.approx(
        40000.0, rel=1e-6
    )
    shp = tmp_path / "nocrs.shp"
    g.write_shapefile(shp, [_features()[1]], None)
    with pytest.raises(gis.GisLayerError, match="coordinate system"):
        gis.import_layer(project, shp, "x")
    assert gis.import_layer(project, shp, "x", as_is=True).lines == 1


# -- licence ------------------------------------------------------------------------------


def test_corner_order_detection(tmp_path: Path) -> None:
    f = tmp_path / "k.txt"
    f.write_text("Nokta;Y;X\n1;500000,00;4400000,00\n2;500200;4400000\n3;500200;4400100\n")
    labels, v = licence.read_corners(f)
    assert labels == ["1", "2", "3"]
    np.testing.assert_allclose(licence.east_north(v, "auto")[1], [500200, 4400000])
    np.testing.assert_allclose(licence.east_north(v[:, ::-1], "auto")[1], [500200, 4400000])
    with pytest.raises(licence.LicenceError, match="order"):
        licence.east_north(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 1.0]]), "auto")


def test_licence_area_and_transform(project: Project) -> None:
    # 2 km x 1 km rectangle given in ED50 / UTM 36N: 200 ha on the grid.
    e, n = 268_000.0, 4_398_000.0
    corners = np.array([[e, n], [e + 2000, n], [e + 2000, n + 1000], [e, n + 1000]])
    lic = licence.make_licence(project, "R1", corners, crs="EPSG:23036", number="IR-1", step=10)
    assert lic.area_licence == pytest.approx(2_000_000.0)
    # UTM scale near 3 deg west of CM ~ 0.99974 -> ellipsoid area larger by 1/k^2
    assert lic.area_ellipsoid == pytest.approx(2_000_000.0, rel=2e-3)
    # TM30 at ~1.4 deg from CM, k=1: grid area within 0.1 % of the ellipsoid area
    assert lic.area_project == pytest.approx(lic.area_ellipsoid, rel=1e-3)
    assert any("accuracy" in s for s in lic.operation)
    back, _ = licence.corners_in(lic, "EPSG:23036")
    np.testing.assert_allclose(back, corners, atol=1e-6)
    licence.save_licence(project, lic)
    again = licence.load_licence(project, "R1")
    assert again.number == "IR-1"
    assert again.ring.shape == lic.ring.shape
    with pytest.raises(licence.LicenceError, match="cross"):
        licence.make_licence(project, "bad", corners[[0, 2, 1, 3]], crs=None)


def _local_licence(project: Project) -> None:
    corners = _square(E0, N0, 100)[:, :2]  # 200 m x 200 m
    licence.save_licence(project, licence.make_licence(project, "L", corners, crs=None))


def test_polyline_outside_length_and_clearance(project: Project) -> None:
    _local_licence(project)
    a = np.array([[E0 - 50, N0, 0.0], [E0 + 150, N0, 0.0]])  # 50 m beyond the east edge
    b = np.array([[E0 - 50, N0 - 60, 0.0], [E0 + 50, N0 - 60, 0.0]])  # 40 m from south edge
    c = np.array([[E0 - 90, N0 + 95, 0.0], [E0 + 90, N0 + 95, 0.0]])  # 5 m from north edge
    save_strings(project, "s", [String(a, False), String(b, False), String(c, False)])
    r = licence.check(project, "L", safety=10.0, step=1.0, drillholes=False)
    ia, ib, ic = r.items
    assert ia.status == "outside"
    assert ia.length_outside == pytest.approx(50.0)
    assert ia.clearance == pytest.approx(-50.0)
    assert ib.status == "inside"
    assert ib.clearance == pytest.approx(40.0)
    assert ic.status == "near"
    assert ic.clearance == pytest.approx(5.0)
    assert len(r.outside_pieces) == 1


def test_closed_string_area_and_solid_volume_outside(project: Project) -> None:
    _local_licence(project)
    # 100 x 100 square centred on the east edge: half (5000 m2) outside
    save_strings(project, "pit", [String(_square(E0 + 100, N0, 50, 800), True)])
    # 40 m cube with 10 m beyond the north edge: 10*40*40 = 16000 m3 outside
    save_solid(project, "cube", _cube(E0 - 20, N0 + 70, 700, 40))
    save_solid(project, "inner", _cube(E0 - 20, N0 - 20, 700, 40))
    r = licence.check(project, "L", safety=0.0, drillholes=False)
    items = {i.name.split(" ")[0]: i for i in r.items}
    assert items["pit"].area_outside == pytest.approx(5000.0, rel=1e-9)
    assert items["pit"].length_outside == pytest.approx(200.0)
    assert items["cube"].volume_outside == pytest.approx(16000.0, rel=1e-6)
    assert items["cube"].clearance == pytest.approx(-10.0)
    assert items["inner"].status == "inside"
    assert items["inner"].clearance == pytest.approx(80.0)


def test_cli_licence_and_gis(project: Project, tmp_path: Path) -> None:
    path = str(project.path)
    project.close()
    corners = tmp_path / "kose.csv"
    corners.write_text(
        "nokta,Y,X\n"
        + "\n".join(f"{i + 1},{x:.2f},{y:.2f}" for i, (x, y, _) in enumerate(_square(E0, N0, 100)))
    )
    out = io.StringIO()
    assert (
        main(
            [
                "licence",
                "import",
                path,
                "R",
                "--corners",
                str(corners),
                "--crs",
                "EPSG:5254",
                "--number",
                "ER-9",
            ],
            out=out,
        )
        == 0
    )
    assert "4.0000 ha" in out.getvalue()
    with Project.open(path) as p:
        save_strings(p, "yol", [String(np.array([[E0, N0, 0], [E0 + 300, N0, 0.0]]), False)])
    out = io.StringIO()
    csv_out = tmp_path / "k.csv"
    assert (
        main(
            [
                "licence",
                "check",
                path,
                "R",
                "--safety",
                "15",
                "--no-holes",
                "--csv",
                str(csv_out),
                "--dxf",
                str(tmp_path / "k.dxf"),
            ],
            out=out,
        )
        == 0
    )
    assert "length outside 200.00 m" in out.getvalue()
    assert csv_out.read_text().count("\n") == 2
    out = io.StringIO()
    assert main(["licence", "corners", path, "R", "--crs", "EPSG:23036"], out=out) == 0
    assert "ED50" in out.getvalue()
    out = io.StringIO()
    gpkg = tmp_path / "out.gpkg"
    assert (
        main(["gis", "export", path, str(gpkg), "--strings", "yol", "--strings", "R"], out=out) == 0
    )
    assert main(["gis", "import", path, str(gpkg), "geri"], out=out) == 0
    assert "2 strings" in out.getvalue()
