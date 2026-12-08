"""CLI for GIS layers (OC17) and licence boundaries (OC18).

    minecore gis layers FILE.gpkg
    minecore gis import P.mcproj ruhsat.kml ruhsat_cbs [--crs EPSG:23036] [--as-is]
        [--layer NAME] [--layer-field ad]
    minecore gis export P.mcproj out.shp --strings pit --collars --traces \\
        --surface topo [--crs EPSG:4326] [--layer NAME] [--no-polygons]

    minecore licence import P.mcproj R1 --corners kose.txt --crs EPSG:23036 \\
        [--order auto|yx|xy] [--number "IR 12345"] [--step 10]
    minecore licence import P.mcproj R1 --from ruhsat.kml [--feature 1]
    minecore licence list P.mcproj
    minecore licence corners P.mcproj R1 --crs EPSG:5254 [--csv out.csv]
    minecore licence check P.mcproj R1 --safety 20 --model BM --select pit \\
        --density yogunluk [--strings S] [--surface T] [--solid K] [--no-holes] \\
        [--csv rapor.csv] [--dxf disari.dxf]

Corner files: one corner per line, optional point name, then two
coordinates; ``--order yx`` means Y (easting) first, as on Turkish licence
documents, ``xy`` northing first, ``auto`` only when the values decide it.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from minecore import gis
from minecore import licence as lc
from minecore.io import gis as g
from minecore.io.dxf import Polyline, write_dxf
from minecore.project import Project


def add_parsers(commands: Any) -> None:  # noqa: PLR0915 - one argument per line
    gp = commands.add_parser("gis", help="GIS layers: Shapefile, GeoPackage, KML, GeoJSON")
    cmds = gp.add_subparsers(dest="gis_command", metavar="ACTION", required=True)
    lay = cmds.add_parser("layers", help="layers, feature counts and CRS of a GIS file")
    lay.add_argument("file")
    imp = cmds.add_parser("import", help="lines and polygons of a GIS layer -> string set")
    imp.add_argument("project")
    imp.add_argument("file", help=".shp, .gpkg, .kml or .geojson")
    imp.add_argument("name", help="string set name")
    imp.add_argument("--layer", help="GeoPackage layer")
    imp.add_argument("--crs", help="CRS of the file (overrides the file's own)")
    imp.add_argument("--as-is", action="store_true", help="coordinates are project coordinates")
    imp.add_argument("--layer-field", help="attribute copied to the string layer")
    exp = cmds.add_parser("export", help="string sets, holes, surface outlines -> GIS file")
    exp.add_argument("project")
    exp.add_argument("file", help=".shp, .gpkg, .kml or .geojson")
    exp.add_argument("--strings", action="append", default=[], help="string set (repeatable)")
    exp.add_argument("--collars", action="store_true", help="drillhole collars as points")
    exp.add_argument("--traces", action="store_true", help="desurveyed drillhole traces")
    exp.add_argument("--surface", action="append", default=[], help="surface outline")
    exp.add_argument("--crs", help="output CRS (default: project CRS; KML/GeoJSON WGS 84)")
    exp.add_argument("--layer", help="layer name (GeoPackage, KML, GeoJSON)")
    exp.add_argument("--no-polygons", action="store_true", help="closed strings as lines")

    lp = commands.add_parser("licence", help="mining licence boundary: corners, area, check")
    lcmd = lp.add_subparsers(dest="licence_command", metavar="ACTION", required=True)
    li = lcmd.add_parser("import", help="licence from corner coordinates or a GIS polygon")
    li.add_argument("project")
    li.add_argument("name")
    src = li.add_mutually_exclusive_group(required=True)
    src.add_argument("--corners", help="corner list (name, Y, X or name, X, Y)")
    src.add_argument("--from", dest="from_file", help="polygon from .shp/.gpkg/.kml/.geojson")
    li.add_argument(
        "--crs",
        help="licence CRS, e.g. EPSG:23036 (ED50 UTM 36N), EPSG:5254 "
        "(ITRF96 TM30); omit for project coordinates",
    )
    li.add_argument(
        "--order",
        choices=["auto", "yx", "xy"],
        default="auto",
        help="yx: first column Y = easting (Turkish documents)",
    )
    li.add_argument("--layer", help="GeoPackage layer")
    li.add_argument("--feature", type=int, default=1, help="polygon number in the file")
    li.add_argument("--number", default="", help="licence number (text)")
    li.add_argument("--step", type=float, default=10.0, help="edge densification, m")
    ls = lcmd.add_parser("list", help="licences of the project")
    ls.add_argument("project")
    lco = lcmd.add_parser("corners", help="corners in another CRS (ED50 <-> ITRF96)")
    lco.add_argument("project")
    lco.add_argument("name")
    lco.add_argument("--crs", required=True)
    lco.add_argument("--csv", help="write name,Y,X to CSV")
    ch = lcmd.add_parser("check", help="objects outside the licence or nearer than a distance")
    ch.add_argument("project")
    ch.add_argument("name")
    ch.add_argument("--safety", type=float, default=0.0, help="safety distance to the boundary, m")
    ch.add_argument("--step", type=float, default=5.0, help="sampling step outside, m")
    ch.add_argument("--model", help="block model")
    ch.add_argument("--select", help="only blocks where this attribute is non-zero")
    ch.add_argument("--density", help="density attribute or constant, t/m3")
    ch.add_argument("--strings", action="append", help="string set (repeatable; default all)")
    ch.add_argument("--surface", action="append", help="surface (repeatable; default none)")
    ch.add_argument("--solid", action="append", help="solid (repeatable; default all)")
    ch.add_argument("--no-holes", action="store_true")
    ch.add_argument("--tolerance", type=float, default=1e-3, help="solid boolean tolerance, m")
    ch.add_argument("--csv", help="write the table to CSV")
    ch.add_argument("--dxf", help="licence and the parts outside it to DXF")


def _layers(args: argparse.Namespace, out: TextIO) -> int:
    path = Path(args.file)
    names = g.gpkg_layers(path) if g.file_format(path) == "gpkg" else [None]
    for name in names:
        layer = g.read_layer(path, name)
        kinds: dict[str, int] = {}
        for f in layer.features:
            kinds[f.kind] = kinds.get(f.kind, 0) + 1
        crs = "none" if layer.crs is None else gis.file_crs(layer, None).describe()  # type: ignore[union-attr]
        counts = ", ".join(f"{v} {k}" for k, v in sorted(kinds.items())) or "empty"
        out.write(f"{layer.name}: {counts}; CRS {crs}; z {'yes' if layer.has_z else 'no'}\n")
        fields = sorted({k for f in layer.features for k in f.attributes})
        if fields:
            out.write(f"  fields: {', '.join(fields)}\n")
        for note in layer.notes:
            out.write(f"  note: {note}\n")
    return 0


def gis_command(args: argparse.Namespace, out: TextIO) -> int:
    if args.gis_command == "layers":
        return _layers(args, out)
    with Project.open(args.project) as project:
        if args.gis_command == "import":
            r = gis.import_layer(
                project,
                args.file,
                args.name,
                layer=args.layer,
                crs=args.crs,
                as_is=args.as_is,
                layer_field=args.layer_field,
            )
            out.write(f"{r.name}: {r.strings} strings ({r.lines} lines, {r.rings} rings)\n")
            for s in r.operation:
                out.write(f"  {s}\n")
            for n in r.notes:
                out.write(f"note: {n}\n")
            return 0
        lines = gis.export_layer(
            project,
            args.file,
            string_sets=args.strings,
            collars=args.collars,
            traces=args.traces,
            surfaces=args.surface,
            crs=args.crs,
            layer=args.layer,
            polygons=not args.no_polygons,
        )
        for s in lines:
            out.write(s + "\n")
        return 0


def licence_from_file(
    project: Project, path: str, crs: str | None, layer: str | None, feature: int
) -> tuple[np.ndarray, str | None]:
    src = g.read_layer(path, layer)
    polys = [f for f in src.features if f.kind == "polygon"]
    if not polys:
        raise lc.LicenceError(f"{Path(path).name} has no polygons")
    if not 1 <= feature <= len(polys):
        raise lc.LicenceError(f"{Path(path).name} has {len(polys)} polygons")
    ring = g._polygons(polys[feature - 1].parts)[0][0]
    if len(polys[feature - 1].parts) > 1:
        raise lc.LicenceError("the licence polygon has holes or several parts")
    return ring[:, :2], crs or src.crs


def licence_command(args: argparse.Namespace, out: TextIO) -> int:  # noqa: PLR0912
    with Project.open(args.project) as project:
        cmd = args.licence_command
        if cmd == "import":
            if args.corners:
                labels, values = lc.read_corners(args.corners)
                corners, crs = lc.east_north(values, args.order), args.crs
            else:
                corners, crs = licence_from_file(
                    project, args.from_file, args.crs, args.layer, args.feature
                )
                labels = None
            lic = lc.make_licence(
                project,
                args.name,
                corners,
                crs=crs,
                labels=labels,
                number=args.number,
                step=args.step,
            )
            lc.save_licence(project, lic)
            for s in lic.describe():
                out.write(s + "\n")
            return 0
        if cmd == "list":
            for n in lc.licence_names(project):
                lic = lc.load_licence(project, n)
                out.write(
                    f"{n}: {lic.number or '-'}, {len(lic.corners)} corners, "
                    f"{lic.area_licence / 1e4:,.4f} ha\n"
                )
            return 0
        lic = lc.load_licence(project, args.name)
        if cmd == "corners":
            pts, op = lc.corners_in(lic, args.crs)
            for s in op:
                out.write(f"{s}\n")
            out.write("point,Y,X\n")
            for lab, (e, n) in zip(lic.labels, pts, strict=True):
                out.write(f"{lab},{e:.3f},{n:.3f}\n")
            if args.csv:
                with Path(args.csv).open("w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f, lineterminator="\n")
                    w.writerow(["point", "Y", "X"])
                    w.writerows(
                        [lab, f"{e:.3f}", f"{n:.3f}"]
                        for lab, (e, n) in zip(lic.labels, pts, strict=True)
                    )
            return 0
        density: str | float | None = args.density
        if density is not None:
            with contextlib.suppress(ValueError):
                density = float(density)
        r = lc.check(
            project,
            args.name,
            safety=args.safety,
            step=args.step,
            model=args.model,
            select=args.select,
            density=density,
            surfaces=args.surface or [],
            solids=args.solid,
            strings=args.strings,
            drillholes=not args.no_holes,
            tolerance=args.tolerance,
        )
        for s in lc.report_lines(r):
            out.write(s + "\n")
        if args.csv:
            lc.write_csv(r, args.csv)
            out.write(f"{args.csv}: {len(r.items)} rows\n")
        if args.dxf:
            z = np.zeros((len(lic.ring), 1))
            polys = [Polyline("RUHSAT", np.hstack([lic.ring, z]), closed=True)]
            polys += [Polyline("RUHSAT_DISI", p, closed=False) for p in r.outside_pieces]
            write_dxf(Path(args.dxf), polylines=polys)
            out.write(f"{args.dxf}: {len(polys)} polylines\n")
        return 0


HANDLERS = {"gis": gis_command, "licence": licence_command}
