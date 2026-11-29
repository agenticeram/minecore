"""CLI for the 3D view tools (E-CD-04), under ``minecore view``.

    minecore view box-report P.mcproj --box 451200 4423100 850 200 150 60 --azimuth 30 \\
        --model BM --attribute au --density sg --drill komp/AU --dxf kutu.dxf
    minecore view identify P.mcproj --at 451210.5 4423150 862 --tolerance 5 --model BM
    minecore view labels P.mcproj --interval komp/AU --decimals 2 --minimum 0.5 \\
        --depth-ticks 50 --bounds 451000 4423000 700 451500 4423400 1000 --out etiket.dxf

The box is ``--box CX CY CZ L W H`` (centre and full lengths along the box
axes, turned by ``--azimuth`` like a block model) or ``--bounds X0 Y0 Z0 X1 Y1
Z1``. Layers default to every surface, solid and string set of the project
and the drillhole database; ``--surface/--solid/--strings`` (repeatable)
choose some, ``--no-holes`` leaves the holes out.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from minecore import viewtools as vt
from minecore.cli_modelling import _source
from minecore.io.dxf import Text, write_dxf
from minecore.project import Project


def _layers(p: argparse.ArgumentParser) -> None:
    p.add_argument("project")
    p.add_argument("--model", help="block model")
    p.add_argument("--surface", action="append", help="surface (repeatable; default all)")
    p.add_argument("--solid", action="append", help="solid (repeatable; default all)")
    p.add_argument("--strings", action="append", help="string set (repeatable; default all)")
    p.add_argument("--no-holes", action="store_true", help="leave drillholes out")


def _box_options(p: argparse.ArgumentParser, required: bool) -> None:
    g = p.add_mutually_exclusive_group(required=required)
    g.add_argument("--box", type=float, nargs=6, metavar=("CX", "CY", "CZ", "L", "W", "H"))
    g.add_argument("--bounds", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"))
    p.add_argument("--azimuth", type=float, default=0.0, help="box plan rotation, degrees")


def add_parsers(commands: Any) -> None:
    view = commands.add_parser("view", help="3D view tools: clipping box, identify, labels")
    cmds = view.add_subparsers(dest="view_command", metavar="ACTION", required=True)
    rep = cmds.add_parser("box-report", help="what lies inside a clipping box, layer by layer")
    _layers(rep)
    _box_options(rep, required=True)
    rep.add_argument("--attribute", help="block attribute for the mean")
    rep.add_argument("--density", help="density attribute name or a constant (t/m3)")
    rep.add_argument("--drill", action="append", default=[], metavar="TABLE/FIELD")
    rep.add_argument("--tolerance", type=float, default=1e-3, help="solid boolean tolerance, m")
    rep.add_argument("--dxf", help="write the clipped geometry and the box edges to DXF")
    ide = cmds.add_parser("identify", help="objects near a 3D point, nearest first")
    _layers(ide)
    ide.add_argument("--at", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    ide.add_argument("--tolerance", type=float, default=5.0, help="search distance, m")
    lab = cmds.add_parser("labels", help="label positions and texts to DXF TEXT or CSV")
    _layers(lab)
    _box_options(lab, required=False)
    lab.add_argument("--out", required=True, help="output .dxf or .csv")
    lab.add_argument("--no-hole-names", action="store_true")
    lab.add_argument("--hole-depth", action="store_true", help="end-of-hole depth at the toe")
    lab.add_argument("--depth-ticks", type=float, default=0.0, help="depth every N m along holes")
    lab.add_argument("--interval", metavar="TABLE/FIELD", help="interval values at midpoints")
    lab.add_argument("--minimum", type=float, help="label only values >= this")
    lab.add_argument("--decimals", type=int, default=2)
    lab.add_argument("--string-names", action="store_true")
    lab.add_argument("--string-z", type=int, default=0, help="elevation at every N-th vertex")
    lab.add_argument("--object-names", action="store_true", help="surface and solid names")
    lab.add_argument("--block-values", metavar="ATTRIBUTE", help="block values (needs --model)")
    lab.add_argument("--block-limit", type=int, default=5000)
    lab.add_argument("--height", type=float, default=2.5, help="DXF text height, m")


def _box(args: argparse.Namespace) -> vt.ClipBox | None:
    if args.box:
        b = args.box
        return vt.ClipBox((b[0], b[1], b[2]), (b[3], b[4], b[5]), args.azimuth)
    if args.bounds:
        b = args.bounds
        box = vt.ClipBox.from_bounds(b[:3], b[3:])
        return vt.ClipBox(box.centre, box.size, args.azimuth) if args.azimuth else box
    return None


def _scene(project: Project, args: argparse.Namespace) -> vt.Scene:
    return vt.Scene.load(
        project,
        model=args.model,
        surfaces=args.surface,
        solids=args.solid,
        strings=args.strings,
        drillholes=not args.no_holes,
    )


def _density(text: str | None) -> str | float | None:
    if text is None:
        return None
    try:
        return float(text)
    except ValueError:
        return text


def _box_report(project: Project, args: argparse.Namespace, out: TextIO) -> int:
    box = _box(args)
    assert box is not None
    scene = _scene(project, args)
    r = vt.box_report(
        scene,
        box,
        drill=[_source(d) for d in args.drill],
        attribute=args.attribute,
        density=_density(args.density),
        tolerance=args.tolerance,
    )
    for line in vt.report_lines(scene, r):
        out.write(line + "\n")
    if args.dxf:
        n = vt.write_clipped_dxf(scene, box, Path(args.dxf))
        out.write(f"{args.dxf}: {n} entities\n")
    return 0


def _identify(project: Project, args: argparse.Namespace, out: TextIO) -> int:
    hits = vt.identify(_scene(project, args), args.at, args.tolerance)
    if not hits:
        out.write(f"nothing within {args.tolerance:g} m\n")
    for h in hits:
        out.write(h.describe() + "\n")
    return 0


def _labels(project: Project, args: argparse.Namespace, out: TextIO) -> int:
    options = vt.LabelOptions(
        hole_names=not args.no_hole_names,
        hole_depth=args.hole_depth,
        depth_ticks=args.depth_ticks,
        interval=_source(args.interval) if args.interval else None,
        decimals=args.decimals,
        interval_minimum=args.minimum,
        string_names=args.string_names,
        string_z_every=args.string_z,
        object_names=args.object_names,
        block_attribute=args.block_values,
        block_limit=args.block_limit,
    )
    labels, notes = vt.make_labels(_scene(project, args), options, _box(args))
    path = Path(args.out)
    if path.suffix.lower() == ".csv":
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["x", "y", "z", "text", "layer"])
            for lb in labels:
                w.writerow([f"{v:.3f}" for v in lb.position] + [lb.text, lb.layer])
    else:
        write_dxf(
            path,
            texts=[
                Text(f"ETIKET_{lb.layer}", np.asarray(lb.position), lb.text, args.height)
                for lb in labels
            ],
        )
    for note in notes:
        out.write(f"note: {note}\n")
    out.write(f"{args.out}: {len(labels)} labels\n")
    return 0


def view_command(args: argparse.Namespace, out: TextIO) -> int:
    with Project.open(args.project) as project:
        handler = {"box-report": _box_report, "identify": _identify, "labels": _labels}
        return handler[args.view_command](project, args, out)


HANDLERS = {"view": view_command}
