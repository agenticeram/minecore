"""``minecore geotech``: discontinuities, stereonets, sets, kinematics (JT01-JT05).

    minecore geotech stereonet joints.csv --png net.png --sets 3 --slope 60/090 --friction 30
    minecore geotech sets joints.csv --count 3 --csv sets.csv
    minecore geotech kinematic joints.csv --slope-dip 60 --slope-dipdir 90 --friction 30 \\
        --lateral 20 [--terzaghi 90/0 --max-weight 10]
"""

from __future__ import annotations

import argparse
from typing import Any, TextIO

from minecore.geotech import discontinuities as dc


def _pair(text: str) -> tuple[float, float]:
    a, b = text.replace(",", "/").split("/")
    return float(a), float(b)


def add_parsers(commands: Any) -> None:
    g = commands.add_parser("geotech", help="discontinuities, stereonets, joint sets, kinematics")
    cmds = g.add_subparsers(dest="gt_command", metavar="ACTION", required=True)
    for name, text in (
        ("stereonet", "lower-hemisphere stereonet with poles, density and sets"),
        ("sets", "joint sets: mean orientation, Fisher K, 95 % cone"),
        ("kinematic", "planar, wedge and toppling (Markland) for a slope"),
    ):
        c = cmds.add_parser(name, help=text)
        c.add_argument("file", help="CSV of orientations")
        c.add_argument("--format", choices=["dip-dipdir", "strike-dip", "alpha-beta"],
                       default="dip-dipdir")  # fmt: skip
        c.add_argument("--terzaghi", help="scanline/borehole TREND/PLUNGE for weights")
        c.add_argument("--max-weight", type=float, default=10.0, help="Terzaghi weight cap")
        if name in ("stereonet", "sets"):
            c.add_argument("--count", type=int, default=0, help="number of joint sets")
            c.add_argument("--seed", action="append", default=[], help="set seed DIP/DIPDIR")
            c.add_argument("--max-angle", type=float, default=90.0, help="max angle to a set")
            c.add_argument("--csv", help="write the set table")
        if name == "stereonet":
            c.add_argument("--png", required=True, help="image file (.png or .pdf)")
            c.add_argument("--method", choices=["equal-area", "equal-angle"], default="equal-area")
            c.add_argument("--no-contours", action="store_true")
            c.add_argument("--slope", help="slope face DIP/DIPDIR to draw")
            c.add_argument("--friction", type=float, help="friction cone, degrees")
            c.add_argument("--title", default="")
        if name == "kinematic":
            c.add_argument("--slope-dip", type=float, required=True)
            c.add_argument("--slope-dipdir", type=float, required=True)
            c.add_argument("--friction", type=float, required=True, help="degrees")
            c.add_argument("--lateral", type=float, required=True, help="lateral limit, degrees")


def _load(args: argparse.Namespace) -> dc.Discontinuities:
    d = dc.read_csv(args.file, args.format)
    if args.terzaghi:
        t, p = _pair(args.terzaghi)
        d = dc.Discontinuities(d.dip, d.dipdir, dc.terzaghi(d, t, p, args.max_weight), d.label)
    return d


def _sets(d: dc.Discontinuities, args: argparse.Namespace, out: TextIO) -> list[dc.JointSet]:
    if not args.count:
        return []
    seeds = [_pair(s) for s in args.seed] or None
    sets = dc.find_sets(d, args.count, seeds=seeds, max_angle=args.max_angle)
    out.write("set,dip,dipdir,n,fisher_k,cone95_deg\n")
    for s in sets:
        out.write(f"{s.name},{s.dip:.1f},{s.dipdir:05.1f},{s.n},{s.fisher_k:.1f},{s.cone95:.1f}\n")
    unassigned = len(d) - sum(s.n for s in sets)
    if unassigned:
        out.write(f"unassigned: {unassigned}\n")
    if args.csv:
        dc.write_sets_csv(sets, args.csv)
    return sets


def geotech_command(args: argparse.Namespace, out: TextIO) -> int:
    d = _load(args)
    out.write(f"{len(d)} planes read\n")
    if args.gt_command == "sets":
        if not args.count:
            raise dc.GeotechError("give --count")
        _sets(d, args, out)
    elif args.gt_command == "stereonet":
        sets = _sets(d, args, out)
        dc.plot_stereonet(
            args.png, d, sets=sets, method=args.method, contours=not args.no_contours,
            slope=_pair(args.slope) if args.slope else None, friction=args.friction,
            title=args.title,
        )  # fmt: skip
        out.write(f"stereonet: {args.png}\n")
    else:
        k = dc.kinematic(
            d, slope_dip=args.slope_dip, slope_dipdir=args.slope_dipdir,
            friction=args.friction, lateral_limit=args.lateral,
        )  # fmt: skip
        out.write(f"slope {args.slope_dip:.0f}/{args.slope_dipdir:03.0f}, friction "
                  f"{args.friction:.0f}, lateral limit {args.lateral:.0f}\n")  # fmt: skip
        out.write(f"planar sliding : {k.planar} of {k.planes} planes ({k.planar_pct:.1f} %)\n")
        out.write(f"wedge sliding  : {k.wedge} of {k.pairs} pairs ({k.wedge_pct:.1f} %)\n")
        out.write(f"flex. toppling : {k.toppling} of {k.planes} planes ({k.toppling_pct:.1f} %)\n")
    return 0


HANDLERS = {"geotech": geotech_command}
