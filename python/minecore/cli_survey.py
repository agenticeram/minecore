"""CLI commands for mine survey: stockpiles (OC08) and month-end progress (OC09).

    minecore survey stockpile P.mcproj PILE_SURFACE OUTLINE_SET --base plane \\
        --density 1.8 --density-date 2026-11-02 --name ROM-1 --date 2026-11-30 --save
    minecore survey stockpile-list P.mcproj [--name ROM-1]
    minecore survey month-end P.mcproj START END BM --density rho \\
        --grade au --class cevher:0.5 --class "düşük tenör:0.3" --below pasa
    minecore survey traverse poligon.txt --unit gon --rule compass --csv p.csv
    minecore survey adjust ag.txt --unit gon --dir-sigma 10 --dist-sigma 3 --ppm 2 \\
        --alpha 0.05 --alpha-w 0.001 --csv sonuc.csv --dxf elips.dxf
    minecore survey accuracy P.mcproj kontrol.csv --measured model.csv \\
        --h-limit 0.05 --v-limit 0.08 --csv dogruluk.csv
    minecore survey accuracy P.mcproj kontrol.csv --surface DSM --v-limit 0.08
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from minecore import strings, surfaces
from minecore.blockmodel import BlockModel
from minecore.io.dxf import Polyline, Text, write_dxf
from minecore.project import Project
from minecore.survey import accuracy as acc
from minecore.survey import benches as bn
from minecore.survey import excavation as ex
from minecore.survey import fieldcodes as fc
from minecore.survey import logbook as lb
from minecore.survey import month_end as me
from minecore.survey import network as nw
from minecore.survey import stockpiles as sp


def add_parsers(commands: Any) -> None:  # noqa: PLR0915 - one argument per line
    sv = commands.add_parser(
        "survey", help="stockpile volumes, month-end progress, traverses, network adjustment"
    )
    cmds = sv.add_subparsers(dest="sv_command", metavar="ACTION", required=True)
    tr = cmds.add_parser("traverse", help="connecting or closed traverse (poligon)")
    tr.add_argument("file", help="BACK/START/END/FORE, ANGLE and DIST lines")
    tr.add_argument("--unit", choices=["gon", "deg"], default="gon")
    tr.add_argument("--rule", choices=["compass", "transit"], default="compass")
    tr.add_argument("--csv", help="write name,Y,X")
    ad = cmds.add_parser("adjust", help="least-squares 2D network adjustment")
    ad.add_argument("file", help="KNOWN/APPROX/DIR/DIST/AZI lines")
    ad.add_argument("--unit", choices=["gon", "deg"], default="gon")
    ad.add_argument("--dir-sigma", type=float, default=10.0, help="cc (gon) or arc seconds")
    ad.add_argument("--dist-sigma", type=float, default=3.0, help="distance sigma, mm")
    ad.add_argument("--ppm", type=float, default=2.0, help="distance sigma, ppm")
    ad.add_argument("--alpha", type=float, default=0.05, help="global test significance")
    ad.add_argument("--alpha-w", type=float, default=0.001, help="w-test significance")
    ad.add_argument("--csv", help="write adjusted points with sigmas and ellipses")
    ad.add_argument("--dxf", help="points and 95%% ellipses to DXF")
    ad.add_argument("--ellipse-scale", type=float, default=1000.0, help="ellipse drawing scale")
    fi = cmds.add_parser("field", help="import coded field points, draw strings and a surface")
    fi.add_argument("project")
    fi.add_argument("file", help="delimited point file or Leica GSI (.gsi)")
    fi.add_argument("--codes", required=True, help="code list: code;layer;kind;surface")
    fi.add_argument("--columns", default="name,y,x,z,code", help="column order (skip allowed)")
    fi.add_argument("--set", dest="set_name", required=True, help="string set to write")
    fi.add_argument("--start-word", default="B", help="control word: start a new string")
    fi.add_argument("--end-word", default="S", help="control word: end the string")
    fi.add_argument("--close-word", default="K", help="control word: close the string")
    fi.add_argument("--surface", help="also build and store this surface")
    fi.add_argument("--max-edge", type=float, help="longest surface triangle edge, m")
    fi.add_argument("--dxf", help="strings by layer and point names to DXF")
    so = cmds.add_parser("stakeout", help="stake-out points along design strings")
    so.add_argument("project")
    so.add_argument("strings", help="design string set")
    so.add_argument("--interval", type=float, required=True, help="chainage interval, m")
    so.add_argument("--offset", type=float, action="append", default=[], help="m, + left (repeat)")
    so.add_argument("--surface", help="design surface for z (default: string z)")
    so.add_argument("--prefix", default="A", help="point name prefix")
    so.add_argument("--csv", help="write name,Y,X,Z,chainage,offset,string")
    so.add_argument("--dxf", help="stake-out points to DXF")
    sc = cmds.add_parser("stake-check", help="staked points against the design")
    sc.add_argument("project")
    sc.add_argument("file", help="measured points (delimited or .gsi)")
    sc.add_argument("strings", help="design string set")
    sc.add_argument("--columns", default="name,y,x,z,code")
    sc.add_argument("--surface", help="design surface for cut/fill (default: string z)")
    sc.add_argument("--plan-tol", type=float, required=True, help="plan tolerance, m")
    sc.add_argument("--z-tol", type=float, required=True, help="height tolerance, m")
    sc.add_argument("--csv", help="write the check table")
    dr = cmds.add_parser("drive-scan", help="drive scan against the design profile")
    dr.add_argument("project")
    dr.add_argument("cloud", help="point cloud in the project, or a LAS/LAZ/XYZ file")
    dr.add_argument("centreline", help="string set; its first string is the floor centreline")
    dr.add_argument("--width", type=float, help="design width, m")
    dr.add_argument("--wall", type=float, help="design wall height, m")
    dr.add_argument("--rise", type=float, default=0.0, help="arch rise, m (0 = flat back)")
    dr.add_argument("--profile", help="custom profile file: u,v rows (instead of width/wall)")
    dr.add_argument("--interval", type=float, required=True, help="section spacing, m")
    dr.add_argument("--slice", type=float, required=True, help="scan slice width, m")
    dr.add_argument("--search", type=float, required=True, help="max distance from design, m")
    dr.add_argument("--bin", type=float, default=2.0, help="angle bin, degrees")
    dr.add_argument("--floor", action="store_true", help="include the floor")
    dr.add_argument("--csv", help="write the section table")
    dr.add_argument("--save", help="store scanned profiles as this string set")
    dr.add_argument("--dxf", help="scanned profiles to DXF")
    sp_ = cmds.add_parser("stope-scan", help="stope reconciliation: design solid vs scan solid")
    sp_.add_argument("project")
    sp_.add_argument("design", help="design stope solid")
    sp_.add_argument("scan", help="scanned void (CMS) solid")
    sp_.add_argument("--hw-dip-dir", type=float, required=True, help="hangingwall dip direction")
    sp_.add_argument("--cell", type=float, default=0.25, help="sampling cell for ELOS by wall, m")
    sp_.add_argument("--density", type=float, help="t/m3 for tonnes")
    sp_.add_argument("--tolerance", type=float, default=0.001, help="boolean tolerance, m")
    sp_.add_argument("--csv", help="write the wall table")
    be = cmds.add_parser("benches", help="crest/toe lines and as-built bench geometry")
    be.add_argument("project")
    be.add_argument("surface", help="as-built surface (survey or point-cloud surface)")
    be.add_argument("--face-min", type=float, required=True, help="face slope limit, degrees")
    be.add_argument("--cell", type=float, required=True, help="grid cell for line tracing, m")
    be.add_argument("--min-area", type=float, default=0.0, help="drop smaller face patches, m2")
    be.add_argument("--min-length", type=float, default=0.0, help="drop shorter lines, m")
    be.add_argument("--spacing", type=float, required=True, help="profile spacing on crests, m")
    be.add_argument("--reach", type=float, required=True, help="profile length downhill, m")
    be.add_argument("--step", type=float, default=0.1, help="profile sample step, m")
    be.add_argument("--min-height", type=float, default=1.0, help="smallest face height, m")
    be.add_argument("--design-angle", type=float, help="design face angle, degrees")
    be.add_argument("--angle-tol", type=float, help="face angle tolerance, degrees")
    be.add_argument("--design-height", type=float, help="design bench height, m")
    be.add_argument("--height-tol", type=float, help="bench height tolerance, m")
    be.add_argument("--min-berm", type=float, help="minimum berm width, m")
    be.add_argument("--save", help="store crest and toe lines as this string set")
    be.add_argument("--csv", help="write one row per profile")
    be.add_argument("--dxf", help="crest and toe lines to DXF")
    lg = cmds.add_parser("log", help="survey logbook: add an entry with a control check")
    lg.add_argument("project")
    lg.add_argument("--date", required=True, help="YYYY-MM-DD")
    lg.add_argument("--kind", choices=lb.KINDS, required=True)
    lg.add_argument("--surveyor", required=True)
    lg.add_argument("--instrument", default="")
    lg.add_argument("--crs", default="")
    lg.add_argument("--file", dest="files", action="append", default=[], help="data file (repeat)")
    lg.add_argument("--note", default="")
    lg.add_argument("--known", help="known control points: name,Y,X,Z")
    lg.add_argument("--measured", help="measured control points: name,Y,X,Z (or .gsi)")
    lg.add_argument("--plan-tol", type=float, help="control plan tolerance, m")
    lg.add_argument("--z-tol", type=float, help="control height tolerance, m")
    ll = cmds.add_parser("log-list", help="survey logbook entries")
    ll.add_argument("project")
    ll.add_argument("--from", dest="start", default="", help="YYYY-MM-DD")
    ll.add_argument("--to", dest="end", default="9999", help="YYYY-MM-DD")
    ll.add_argument("--csv")
    rp = cmds.add_parser("report", help="monthly survey report (PDF and text)")
    rp.add_argument("project")
    rp.add_argument("--month", required=True, help="YYYY-MM")
    rp.add_argument("--title", default="", help="report title (mine, company)")
    rp.add_argument(
        "--table",
        nargs=2,
        action="append",
        default=[],
        metavar=("TITLE", "CSV"),
        help="add a CSV table (repeat), e.g. a month-end excavation table",
    )
    rp.add_argument("--pdf", help="write the report as PDF")
    rp.add_argument("--txt", help="write the report as text")
    ac = cmds.add_parser("accuracy", help="check point accuracy of a drone/lidar product")
    ac.add_argument("project")
    ac.add_argument("reference", help="surveyed check points (delimited or .gsi)")
    src = ac.add_mutually_exclusive_group(required=True)
    src.add_argument("--measured", help="the same points measured on the product")
    src.add_argument("--surface", help="DSM/DTM surface: vertical check only")
    ac.add_argument("--columns", default="name,y,x,z", help="column order of both files")
    ac.add_argument("--h-limit", type=float, help="RMSE_r limit, m (pass/fail)")
    ac.add_argument("--v-limit", type=float, help="RMSE_z limit, m (pass/fail)")
    ac.add_argument("--csv", help="write the per-point error table")
    st = cmds.add_parser("stockpile", help="pile volume and tonnes inside a toe outline")
    st.add_argument("project")
    st.add_argument("pile", help="surveyed pile surface")
    st.add_argument("outline", help="string set; its first closed string is the toe outline")
    st.add_argument("--base", choices=sp.BASE_METHODS, required=True, help="base under the pile")
    st.add_argument("--base-surface", help="ground surveyed before the pile (--base surface)")
    st.add_argument("--level", type=float, help="base elevation (--base level)")
    st.add_argument("--spacing", type=float, help="outline point spacing for boundary/plane, m")
    st.add_argument("--cell", type=float, help="grid method cell, m (default: exact triangles)")
    st.add_argument("--density", type=float, help="pile density, t/m3 (measured)")
    st.add_argument("--density-date", default="", help="date the density was measured")
    st.add_argument("--density-source", default="", help="how the density was measured")
    st.add_argument("--name", default="", help="pile name")
    st.add_argument("--material", default="")
    st.add_argument("--date", default="", help="survey date, YYYY-MM-DD")
    st.add_argument("--save", action="store_true", help="store the result in the project")
    ls = cmds.add_parser("stockpile-list", help="stored pile surveys")
    ls.add_argument("project")
    ls.add_argument("--name", help="only this pile")
    ls.add_argument("--csv", help="write the list to a CSV file")
    mo = cmds.add_parser("month-end", help="excavation between two surveys by material")
    mo.add_argument("project")
    mo.add_argument("start", help="surface at the start of the period")
    mo.add_argument("end", help="surface at the end of the period")
    mo.add_argument("model", help="block model")
    mo.add_argument("--density", required=True, help="t/m3 or a density attribute")
    mo.add_argument("--grade", help="grade attribute")
    mo.add_argument(
        "--class",
        dest="classes",
        action="append",
        default=[],
        help="NAME:MIN_GRADE material limit (repeat); needs --grade",
    )
    mo.add_argument("--below", default="pasa", help="material under the lowest limit")
    mo.add_argument("--material", help="material category attribute instead of grade limits")
    mo.add_argument("--phase", help="attribute to split by (pushback, stage)")
    mo.add_argument("--bench-height", type=float, help="bench height, m (default block height)")
    mo.add_argument("--samples", type=int, default=5, help="vertical lines per block side")
    mo.add_argument("--truck-loads", type=int, help="truck loads counted in the period")
    mo.add_argument("--load-factor", type=float, help="t per truck load used for the count")
    mo.add_argument("--csv", help="write the table to a CSV file")


def _outline(project: Project, name: str) -> Any:
    for s in strings.load_strings(project, name):
        if s.closed:
            return s.points
    raise SystemExit(f"string set {name!r} has no closed string")


def _stockpile(project: Project, args: argparse.Namespace, out: TextIO) -> None:
    pile = surfaces.load_surface(project, args.pile)
    base = surfaces.load_surface(project, args.base_surface) if args.base_surface else None
    outline = _outline(project, args.outline)
    if args.base in ("plane", "boundary") and not _is_3d(outline):
        outline = outline[:, :2]  # z from the pile surface
    density = (
        sp.Density(args.density, args.density_date, args.density_source)
        if args.density is not None
        else None
    )
    r = sp.stockpile_volume(
        pile,
        outline,
        base_method=args.base,
        base=base,
        level=args.level,
        spacing=args.spacing,
        cell=args.cell,
        density=density,
        name=args.name,
        material=args.material,
        survey_date=args.date,
    )
    line = (
        f"{r.name or 'pile'}: {r.volume:,.1f} m3 above the {r.base_method} base "
        f"({r.volume_method}); below base {r.below_base:,.1f} m3; "
        f"outline {r.outline_area:,.1f} m2, covered {100 * r.coverage:.2f}%"
    )
    if math.isfinite(r.base_rms):
        line += f"; plane fit RMS {r.base_rms:.3f} m"
    out.write(line + "\n")
    if r.tonnes is not None:
        out.write(f"tonnes {r.tonnes:,.0f} at {r.density:g} t/m3\n")
    if r.coverage < 0.999:
        out.write("warning: the surfaces do not cover the whole outline\n")
    change = sp.change_since_previous(project, r) if r.name and r.survey_date else None
    if change is not None:
        dt = "" if change.tonnes is None else f", {change.tonnes:+,.0f} t"
        out.write(f"change since {change.previous_date}: {change.volume:+,.1f} m3{dt}\n")
    if args.save:
        sp.save_survey(project, r)
        out.write(f"stored survey {r.name} {r.survey_date}\n")


def _is_3d(points: Any) -> bool:
    # Strings drawn in plan carry z = 0 everywhere; treat them as 2D outlines.
    return bool(points.shape[1] == 3 and (points[:, 2] != 0).any())


def _stockpile_list(project: Project, args: argparse.Namespace, out: TextIO) -> None:
    rows = sp.surveys(project, args.name)
    header = ["pile", "date", "material", "volume_m3", "density_t_m3", "tonnes", "base", "method"]
    table = [
        [
            r.name,
            r.survey_date,
            r.material,
            f"{r.volume:.1f}",
            "" if r.density is None else f"{r.density:g}",
            "" if r.tonnes is None else f"{r.tonnes:.0f}",
            r.base_method,
            r.volume_method,
        ]
        for r in rows
    ]
    for t in table:
        out.write("  ".join(t) + "\n")
    if args.csv:
        with Path(args.csv).open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(table)


def _classes(specs: list[str]) -> list[me.GradeClass]:
    out = []
    for spec in specs:
        name, sep, value = spec.rpartition(":")
        try:
            out.append(me.GradeClass(name.strip(), float(value)))
        except ValueError:
            raise SystemExit(f"--class expects NAME:MIN_GRADE, got {spec!r}") from None
        if not sep or not name.strip():
            raise SystemExit(f"--class expects NAME:MIN_GRADE, got {spec!r}")
    return out


def _density(text: str) -> float | str:
    try:
        return float(text)
    except ValueError:
        return text


def _month_end(project: Project, args: argparse.Namespace, out: TextIO) -> None:
    r = me.month_end(
        BlockModel.open(project, args.model),
        surfaces.load_surface(project, args.start),
        surfaces.load_surface(project, args.end),
        density=_density(args.density),
        grade=args.grade,
        classes=_classes(args.classes),
        below=args.below,
        material=args.material,
        phase=args.phase,
        bench_height=args.bench_height,
        samples=args.samples,
    )
    out.write(
        f"excavated {r.excavated:,.1f} m3 (exact), in the block model {r.model_volume:,.1f} m3 "
        f"({100 * r.model_coverage:.1f}%); filled {r.filled:,.1f} m3\n"
    )
    out.write("phase  bench  material  volume_m3  tonnes  grade\n")
    for row in r.rows:
        out.write(
            f"{row.phase or '-'}  {row.bench:g}  {row.material}  {row.volume:,.0f}  "
            f"{row.tonnes:,.0f}  {row.grade:.3f}\n"
        )
    for m, (v, t, g) in r.by_material().items():
        out.write(f"total {m}: {v:,.0f} m3, {t:,.0f} t, grade {g:.3f}\n")
    out.write(f"total {r.tonnes:,.0f} t\n")
    if (args.truck_loads is None) != (args.load_factor is None):
        raise SystemExit("give both --truck-loads and --load-factor")
    if args.truck_loads is not None:
        tr = me.truck_reconciliation(r.tonnes, args.truck_loads, args.load_factor)
        out.write(
            f"trucks {tr.loads} x {tr.load_factor:g} t = {tr.truck_tonnes:,.0f} t; "
            f"survey/truck {tr.ratio:.3f}; load factor matching the survey "
            f"{tr.suggested_load_factor:.2f} t/load\n"
        )
    if args.csv:
        with Path(args.csv).open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["phase", "bench_m", "material", "volume_m3", "tonnes", "grade", "metal"])
            for row in r.rows:
                w.writerow(
                    [
                        row.phase,
                        f"{row.bench:g}",
                        row.material,
                        f"{row.volume:.1f}",
                        f"{row.tonnes:.1f}",
                        "" if math.isnan(row.grade) else f"{row.grade:.4f}",
                        f"{row.metal:.3f}",
                    ]
                )


def _traverse(args: argparse.Namespace, out: TextIO) -> None:
    t = nw.read_traverse(args.file, unit=args.unit)
    r = nw.traverse(
        t.back, t.start, t.stations, t.angles, t.distances, t.end, t.fore, rule=args.rule
    )
    su = "cc" if args.unit == "gon" else "arc seconds"
    out.write(
        f"angular misclosure : {nw.sigma_from_rad(r.angular_misclosure, args.unit):.1f} "
        f"{su} over {len(t.stations)} angles\n"
    )
    out.write(f"misclosure dY, dX  : {1000 * r.dy:.1f} mm, {1000 * r.dx:.1f} mm\n")
    out.write(
        f"linear misclosure  : {1000 * r.linear_misclosure:.1f} mm in {r.length:.3f} m "
        f"(1 : {r.relative:,.0f})\n"
    )
    out.write("point,Y,X\n")
    for s in t.stations:
        y, x = r.coords[s]
        out.write(f"{s},{y:.4f},{x:.4f}\n")
    if args.csv:
        with Path(args.csv).open("w", encoding="utf-8", newline="") as f:
            f.write("point,Y,X\n")
            f.writelines(f"{s},{r.coords[s][0]:.4f},{r.coords[s][1]:.4f}\n" for s in t.stations)


def _adjust(args: argparse.Namespace, out: TextIO) -> None:
    net = nw.read_network(
        args.file,
        unit=args.unit,
        dir_sigma=args.dir_sigma,
        dist_sigma_mm=args.dist_sigma,
        dist_ppm=args.ppm,
    )
    r = nw.adjust(net, alpha_global=args.alpha, alpha_w=args.alpha_w)
    for line in nw.report_lines(net, r):
        out.write(line + "\n")
    if args.csv:
        with Path(args.csv).open("w", encoding="utf-8", newline="") as f:
            f.write("point,Y,X,fixed,sY_m,sX_m,a_m,b_m,a95_m,b95_m,bearing_a\n")
            for p, (y, x) in sorted(r.coords.items()):
                e = r.ellipses.get(p)
                if e is None:
                    f.write(f"{p},{y:.4f},{x:.4f},1,,,,,,,\n")
                else:
                    f.write(
                        f"{p},{y:.4f},{x:.4f},0,{r.sigma_y[p]:.4f},{r.sigma_x[p]:.4f},"
                        f"{e.a:.4f},{e.b:.4f},{e.a95:.4f},{e.b95:.4f},"
                        f"{nw.from_rad(e.bearing, args.unit):.4f}\n"
                    )
    if args.dxf:
        polys, texts = [], []
        for p, (y, x) in r.coords.items():
            texts.append(Text("NOKTA", np.array([y, x, 0.0]), p, 1.0))
            e = r.ellipses.get(p)
            if e is None:
                continue
            t = np.linspace(0, 2 * np.pi, 73)[:-1]
            k = args.ellipse_scale
            u, w = e.a95 * k * np.cos(t), e.b95 * k * np.sin(t)
            sb, cb = np.sin(e.bearing), np.cos(e.bearing)
            pts = np.column_stack([y + u * sb + w * cb, x + u * cb - w * sb, np.zeros(len(t))])
            polys.append(Polyline("ELIPS95", pts, closed=True))
        write_dxf(Path(args.dxf), polylines=polys, texts=texts)


def _field(project: Project, args: argparse.Namespace, out: TextIO) -> None:
    pts = fc.read_field_file(args.file, args.columns)
    rules = fc.read_code_list(args.codes)
    d = fc.draw(
        pts,
        rules,
        start_word=args.start_word,
        end_word=args.end_word,
        close_word=args.close_word,
    )
    for line in fc.drawing_report(pts, d):
        out.write(line + "\n")
    all_strings = [s for layer in sorted(d.strings) for s in d.strings[layer]]
    if all_strings:
        strings.save_strings(project, args.set_name, all_strings)
        out.write(f"string set {args.set_name!r}: {len(all_strings)} strings saved\n")
    if args.surface:
        surface, report = fc.drawing_surface(d, max_edge=args.max_edge)
        surfaces.save_surface(project, args.surface, surface)
        out.write(
            f"surface {args.surface!r}: {len(surface.points)} points, "
            f"{report.triangles} triangles, {report.inserted} vertices inserted on "
            f"breaklines, {report.duplicates_merged} duplicates merged saved\n"
        )
        if report.elevation_conflicts:
            out.write(f"  {report.elevation_conflicts} merged points with different heights\n")
    if args.dxf:
        fc.write_drawing_dxf(pts, d, args.dxf)


def _design(project: Project, args: argparse.Namespace) -> tuple[list[Any], Any]:
    design = strings.load_strings(project, args.strings)
    surface = surfaces.load_surface(project, args.surface) if args.surface else None
    return design, surface


def _stakeout(project: Project, args: argparse.Namespace, out: TextIO) -> None:
    design, surface = _design(project, args)
    pts = fc.stakeout_points(
        design,
        args.interval,
        offsets=args.offset or [0.0],
        surface=surface,
        prefix=args.prefix,
        set_name=args.strings,
    )
    out.write("name,Y,X,Z,chainage,offset,string\n")
    for p in pts:
        out.write(
            f"{p.name},{p.y:.3f},{p.x:.3f},{p.z:.3f},{p.chainage:.3f},{p.offset:.3f},{p.string}\n"
        )
    if args.csv:
        fc.write_stake_csv(pts, args.csv)
    if args.dxf:
        texts = [Text("APLIKASYON", np.array([p.y, p.x, p.z]), p.name, 0.5) for p in pts]
        write_dxf(Path(args.dxf), polylines=[], texts=texts)


def _stake_check(project: Project, args: argparse.Namespace, out: TextIO) -> None:
    design, surface = _design(project, args)
    measured = fc.read_field_file(args.file, args.columns)
    rows = fc.check_stakeout(
        measured,
        design,
        surface=surface,
        plan_tolerance=args.plan_tol,
        z_tolerance=args.z_tol,
        set_name=args.strings,
    )
    lines = fc.check_lines(rows)
    for line in lines:
        out.write(line + "\n")
    if args.csv:
        Path(args.csv).write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")


def _drive_scan(project: Project, args: argparse.Namespace, out: TextIO) -> None:
    from minecore import pointcloud  # noqa: PLC0415 - optional laspy import

    path = Path(args.cloud)
    if path.suffix and path.exists():
        cloud, _ = pointcloud.read_cloud(path)
    else:
        cloud = pointcloud.load_cloud(project, args.cloud)
    line = strings.load_strings(project, args.centreline)[0].points
    if args.profile:
        profile = ex.read_profile(args.profile)
    elif args.width and args.wall:
        profile = ex.arched_profile(args.width, args.wall, args.rise)
    else:
        raise ex.ExcavationError("give --width and --wall, or --profile")
    r = ex.drive_conformance(
        cloud.xyz,
        line,
        profile,
        interval=args.interval,
        slice_width=args.slice,
        search=args.search,
        bin_deg=args.bin,
        include_floor=args.floor,
    )
    lines = ex.drive_lines(r)
    out.writelines(line + "\n" for line in lines)
    if args.csv:
        ex.write_lines_csv(lines, args.csv, 5)
    profiles = ex.drive_strings(r)
    if args.save and profiles:
        strings.save_strings(project, args.save, profiles)
        out.write(f"string set {args.save!r}: {len(profiles)} scanned profiles saved\n")
    if args.dxf:
        write_dxf(Path(args.dxf), polylines=[Polyline(s.layer, s.points) for s in profiles])


def _stope_scan(project: Project, args: argparse.Namespace, out: TextIO) -> None:
    from minecore import solids  # noqa: PLC0415

    r = ex.reconcile_stope(
        solids.load_solid(project, args.design),
        solids.load_solid(project, args.scan),
        hw_dip_direction=args.hw_dip_dir,
        cell=args.cell,
        tolerance=args.tolerance,
    )
    lines = ex.stope_lines(r, args.density)
    out.writelines(line + "\n" for line in lines)
    if args.csv:
        k = next(i for i, line in enumerate(lines) if line.startswith("wall,"))
        ex.write_lines_csv(lines, args.csv, k)


def _benches(project: Project, args: argparse.Namespace, out: TextIO) -> None:
    surface = surfaces.load_surface(project, args.surface)
    lines = bn.extract_lines(
        surface,
        face_min_deg=args.face_min,
        cell=args.cell,
        min_area=args.min_area,
        min_length=args.min_length,
    )
    prof = bn.measure(
        surface,
        lines.crests,
        face_min_deg=args.face_min,
        spacing=args.spacing,
        reach=args.reach,
        step=args.step,
        min_height=args.min_height,
    )
    design_args = (
        args.design_angle,
        args.angle_tol,
        args.design_height,
        args.height_tol,
        args.min_berm,
    )
    design = None
    if all(v is not None for v in design_args):
        design = bn.Design(*design_args)
    elif any(v is not None for v in design_args):
        raise bn.BenchError(
            "a design check needs --design-angle, --angle-tol, --design-height, "
            "--height-tol and --min-berm"
        )
    out.writelines(line + "\n" for line in bn.report_lines(lines, prof, design))
    both = lines.crests + lines.toes
    if args.save and both:
        strings.save_strings(project, args.save, both)
        out.write(f"string set {args.save!r}: {len(lines.crests)} crests, {len(lines.toes)} toes\n")
    if args.csv:
        bn.write_profiles_csv(prof, args.csv)
    if args.dxf:
        write_dxf(Path(args.dxf), polylines=[Polyline(s.layer, s.points, False) for s in both])


def _log(project: Project, args: argparse.Namespace, out: TextIO) -> None:
    control = None
    if args.known or args.measured:
        if not (args.known and args.measured and args.plan_tol and args.z_tol):
            raise lb.LogError("a control check needs --known, --measured, --plan-tol and --z-tol")
        control = lb.control_check(
            fc.read_field_file(args.known, "name,y,x,z"),
            fc.read_field_file(args.measured, "name,y,x,z"),
            plan_tolerance=args.plan_tol,
            z_tolerance=args.z_tol,
        )
    entry = lb.LogEntry(
        args.date,
        args.kind,
        args.surveyor,
        args.instrument,
        args.crs,
        list(args.files),
        args.note,
        control,
    )
    lb.add_entry(project, entry)
    out.write(f"logbook: {args.date} {args.kind} by {args.surveyor} added\n")
    if control is not None:
        rep = lb.MonthlyReport(args.date[:7], [entry], [], [])
        lines = lb.report_lines(rep)
        k = next(i for i, line in enumerate(lines) if line.startswith("2. "))
        out.writelines(line + "\n" for line in lines[k + 1 :] if not line.startswith("3. "))
        out.write(f"control check: {'PASS' if control.ok else 'FAIL'}\n")


def _log_list(project: Project, args: argparse.Namespace, out: TextIO) -> None:
    es = lb.entries(project, args.start, args.end)
    for e in es:
        ctl = "" if e.control is None else (" control PASS" if e.control.ok else " control FAIL")
        out.write(f"{e.date} {e.kind:<10} {e.surveyor} {e.instrument}{ctl} {e.note}\n")
    out.write(f"{len(es)} entries\n")
    if args.csv:
        lb.write_entries_csv(es, args.csv)


def _report(project: Project, args: argparse.Namespace, out: TextIO) -> None:
    rep = lb.monthly_report(project, args.month, [(t, p) for t, p in args.table])
    lines = lb.report_lines(rep, args.title)
    out.writelines(line + "\n" for line in lines)
    if args.pdf:
        n = lb.write_report_pdf(lines, args.pdf)
        out.write(f"PDF: {args.pdf} ({n} pages)\n")
    if args.txt:
        Path(args.txt).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _accuracy(project: Project, args: argparse.Namespace, out: TextIO) -> None:
    ref = fc.read_field_file(args.reference, args.columns)
    if args.measured:
        rep = acc.check(ref, measured=fc.read_field_file(args.measured, args.columns))
    else:
        rep = acc.check(ref, surface=surfaces.load_surface(project, args.surface))
    for line in acc.report_lines(rep, args.h_limit, args.v_limit):
        out.write(line + "\n")
    if args.csv:
        with Path(args.csv).open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(acc.table_rows(rep))
        out.write(f"{args.csv}: {rep.n} points\n")


def survey_command(args: argparse.Namespace, out: TextIO) -> int:
    if args.sv_command == "traverse":
        _traverse(args, out)
        return 0
    if args.sv_command == "adjust":
        _adjust(args, out)
        return 0
    handlers = {
        "log": _log,
        "log-list": _log_list,
        "report": _report,
        "benches": _benches,
        "drive-scan": _drive_scan,
        "accuracy": _accuracy,
        "stope-scan": _stope_scan,
        "field": _field,
        "stakeout": _stakeout,
        "stake-check": _stake_check,
        "stockpile": _stockpile,
        "stockpile-list": _stockpile_list,
        "month-end": _month_end,
    }
    with Project.open(args.project) as project:
        handlers[args.sv_command](project, args, out)
    return 0


HANDLERS = {"survey": survey_command}
