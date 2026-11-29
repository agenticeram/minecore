"""CLI for plan and section drawing sheets (E-CD-05), under ``minecore sheet``.

    minecore sheet plan P.mcproj --z 850 --model BM --attribute au \\
        --classes 0.3 0.5 1 --surface TOPO --contour-interval 5 --strings BASAMAK \\
        --scale 1000 --paper A1 --title "850 basamak planı" --out plan.pdf
    minecore sheet sections P.mcproj --start 451000 4423000 --azimuth 90 \\
        --length 800 --spacing 25 --count 20 --index --model BM --attribute au \\
        --surface TOPO --surface PIT --solid CEVHER --drill komp/AU --width 25 \\
        --scale 2000 --exaggeration 1 --out kesitler.pdf
    minecore sheet sections P.mcproj --line KESIT_HATTI --model BM --attribute au \\
        --out tek_kesit.pdf

Every value (scale, grid, slab width, class limits, title block text) is the
user's. Without ``--scale`` the smallest standard scale that fits is used,
one scale for all pages of a run.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, TextIO

from minecore import sheets as sh
from minecore.cli_modelling import _source
from minecore.project import Project
from minecore.strings import load_strings


def _sheet_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("project")
    p.add_argument("--out", required=True, help="output .pdf (multi-page), .png or .svg")
    p.add_argument("--paper", choices=list(sh.PAPER_MM), default="A3")
    p.add_argument("--portrait", action="store_true", help="portrait instead of landscape")
    p.add_argument("--scale", type=int, help="print scale 1:N (default: smallest that fits)")
    p.add_argument("--grid", type=float, help="coordinate grid interval, m (default: auto)")
    p.add_argument("--grid-style", choices=["lines", "crosses"], default="lines")
    p.add_argument(
        "--window",
        type=float,
        nargs=4,
        metavar=("H0", "V0", "H1", "V1"),
        help="ground window: plan x0 y0 x1 y1, section chainage0 z0 chainage1 z1",
    )
    p.add_argument(
        "--centre", type=float, nargs=2, metavar=("H", "V"), help="window centre (with --scale)"
    )
    p.add_argument("--dpi", type=int, default=200, help="PNG resolution")
    p.add_argument("--model", help="block model")
    p.add_argument("--attribute", help="block attribute to colour")
    p.add_argument("--classes", type=float, nargs="+", default=[], help="colour class limits")
    p.add_argument("--drill", metavar="TABLE/FIELD", help="samples coloured by a numeric field")
    p.add_argument("--holes", action="store_true", help="draw drillhole traces")
    p.add_argument("--no-hole-labels", action="store_true")
    p.add_argument("--surface", action="append", default=[], help="surface (repeatable)")
    p.add_argument(
        "--contour-interval",
        type=float,
        default=0.0,
        help="plan: surface contours every N m (0 = outline)",
    )
    p.add_argument("--solid", action="append", default=[], help="solid (repeatable)")
    p.add_argument("--strings", action="append", default=[], help="string set (repeatable)")
    p.add_argument(
        "--width", type=float, default=10.0, help="slab thickness for strings, holes and samples, m"
    )
    for name, help_text in (
        ("--title", "sheet title"),
        ("--company", "company"),
        ("--project-name", "project name (default: the project's)"),
        ("--drawn-by", "drawn by"),
        ("--checked-by", "checked by"),
        ("--sheet-no", "sheet number"),
        ("--crs-label", "coordinate system text, e.g. ITRF96 TM33"),
        ("--notes", "note line"),
        ("--date", "drawing date (default: today)"),
    ):
        p.add_argument(name, default="", help=help_text)


def _line_options(p: argparse.ArgumentParser, required: bool) -> None:
    g = p.add_argument_group("section line")
    g.add_argument("--start", type=float, nargs=2, metavar=("X", "Y"), help="line start")
    g.add_argument("--azimuth", type=float, help="line azimuth, degrees from grid north")
    g.add_argument("--length", type=float, help="line length, m")
    g.add_argument(
        "--line",
        metavar="SET[:N]",
        help="use the first and last point of string N (default 1) of a set",
    )
    g.add_argument("--spacing", type=float, default=25.0, help="distance between sections, m")
    g.add_argument("--count", type=int, default=1 if required else 0, help="number of sections")
    g.add_argument("--prefix", default="S", help="section name prefix")


def add_parsers(commands: Any) -> None:
    sheet = commands.add_parser("sheet", help="plan and section drawing sheets at true scale")
    cmds = sheet.add_subparsers(dest="sheet_command", metavar="ACTION", required=True)
    plan = cmds.add_parser("plan", help="plan sheet (optionally with a section index)")
    _sheet_options(plan)
    plan.add_argument("--z", type=float, help="plan level: slice the model and solids here")
    _line_options(plan, required=False)
    sec = cmds.add_parser("sections", help="one or a series of vertical sections")
    _sheet_options(sec)
    _line_options(sec, required=True)
    sec.add_argument("--exaggeration", type=float, default=1.0, help="vertical exaggeration")
    sec.add_argument("--index", action="store_true", help="add a plan index page first")
    sec.add_argument("--index-z", type=float, help="level of the index plan")


def _first_line(project: Project, args: argparse.Namespace) -> sh.SectionLine | None:
    if args.line:
        name, _, n = args.line.partition(":")
        items = load_strings(project, name)
        k = int(n or 1) - 1
        if not 0 <= k < len(items):
            raise sh.SheetError(f"string set {name!r} has no string {k + 1}")
        pts = items[k].points
        return sh.SectionLine.through(pts[0], pts[-1], f"{args.prefix}-1")
    if args.start is None:
        return None
    if args.azimuth is None or args.length is None:
        raise sh.SheetError("give --start with --azimuth and --length, or --line")
    if not math.isfinite(args.azimuth):
        raise sh.SheetError("the azimuth must be finite")
    return sh.SectionLine(args.start[0], args.start[1], args.azimuth, args.length)


def sheet_command(args: argparse.Namespace, out: TextIO) -> int:
    with Project.open(args.project) as project:
        layers = sh.Layers(
            model=args.model,
            attribute=args.attribute,
            classes=tuple(args.classes),
            drill=_source(args.drill) if args.drill else None,
            holes=args.holes,
            hole_labels=not args.no_hole_labels,
            surfaces=tuple(args.surface),
            contour_interval=args.contour_interval,
            solids=tuple(args.solid),
            strings=tuple(args.strings),
            width=args.width,
        )
        spec = sh.SheetSpec(
            paper=args.paper,
            portrait=args.portrait,
            scale=args.scale,
            grid=args.grid,
            grid_style=args.grid_style,
            exaggeration=getattr(args, "exaggeration", 1.0),
            window=tuple(args.window) if args.window else None,
            centre=tuple(args.centre) if args.centre else None,
            dpi=args.dpi,
            title=sh.TitleBlock(
                company=args.company,
                project=args.project_name,
                title=args.title,
                drawn_by=args.drawn_by,
                checked_by=args.checked_by,
                sheet_no=args.sheet_no,
                coordinate_system=args.crs_label,
                notes=args.notes,
                drawing_date=args.date,
            ),
        )
        first = _first_line(project, args)
        lines = (
            sh.section_series(first, args.spacing, args.count, args.prefix)
            if first is not None and args.count > 0
            else []
        )
        views: list[sh.View]
        if args.sheet_command == "plan":
            views = [sh.PlanView(args.z, tuple(lines))]
        else:
            if not lines:
                raise sh.SheetError("give the section line: --start/--azimuth/--length or --line")
            views = [*lines]
            if args.index:
                views.insert(0, sh.PlanView(args.index_z, tuple(lines)))
        result = sh.draw_sheets(project, views, layers, spec, Path(args.out))
    for page in result.pages:
        counts = ", ".join(f"{k} {v}" for k, v in page.counts.items())
        h0, v0, h1, v1 = page.window
        out.write(
            f"{page.view}: 1:{page.scale}, grid {page.grid:g} m, window "
            f"{h0:.1f} {v0:.1f} {h1:.1f} {v1:.1f}; {counts}\n"
        )
        for note in page.notes:
            out.write(f"  note: {note}\n")
    files = ", ".join(str(p) for p in result.files)
    out.write(f"{len(result.pages)} pages written: {files}\n")
    return 0


HANDLERS = {"sheet": sheet_command}
