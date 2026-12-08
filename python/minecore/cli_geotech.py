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
from minecore.geotech import rockmass as rm


def _pair(text: str) -> tuple[float, float]:
    a, b = text.replace(",", "/").split("/")
    return float(a), float(b)


def add_parsers(commands: Any) -> None:  # noqa: PLR0915 - flat argparse declarations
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
    r = cmds.add_parser("rmr", help="RMR89 rock mass rating")
    r.add_argument("--ucs", type=float, required=True, help="intact UCS, MPa")
    r.add_argument("--rqd", type=float, required=True, help="%%")
    r.add_argument("--spacing", type=float, required=True, help="joint spacing, m")
    r.add_argument("--condition", type=float, help="condition rating 0-30 (or the five terms)")
    r.add_argument("--persistence", type=float, help="m")
    r.add_argument("--aperture", type=float, help="mm")
    r.add_argument("--roughness", choices=list(rm.ROUGHNESS))
    r.add_argument("--infilling", choices=list(rm.INFILLING))
    r.add_argument("--weathering", choices=list(rm.WEATHERING))
    r.add_argument("--groundwater", choices=list(rm.GROUNDWATER), required=True)
    r.add_argument("--adjustment", type=float, default=0.0, help="orientation adjustment (<= 0)")
    q = cmds.add_parser("q", help="Barton Q and GSI from Q'")
    for k in ("rqd", "jn", "jr", "ja", "jw", "srf"):
        q.add_argument(f"--{k}", type=float, required=True)
    sm = cmds.add_parser("smr", help="Romana slope mass rating")
    sm.add_argument("--rmr-basic", type=float, required=True)
    sm.add_argument("--joint", required=True, help="joint DIP/DIPDIR")
    sm.add_argument("--slope", required=True, help="slope DIP/DIPDIR")
    sm.add_argument("--mode", choices=["planar", "toppling"], required=True)
    sm.add_argument("--method", choices=list(rm.F4), required=True, help="excavation method")
    hb = cmds.add_parser("hoek-brown", help="Hoek-Brown 2002, Mohr-Coulomb fit, rock mass modulus")
    hb.add_argument("--sigma-ci", type=float, required=True, help="intact UCS, MPa")
    hb.add_argument("--gsi", type=float, required=True)
    hb.add_argument("--mi", type=float, required=True)
    hb.add_argument("--d", type=float, required=True, help="disturbance factor 0-1")
    hb.add_argument("--sigma3-max", type=float, help="MPa (or --application)")
    hb.add_argument("--application", choices=["slope", "tunnel"])
    hb.add_argument("--unit-weight", type=float, help="MN/m3 (e.g. 0.027)")
    hb.add_argument("--depth", type=float, help="slope height or tunnel depth, m")
    hb.add_argument("--ei", type=float, help="intact modulus, MPa (adds Erm)")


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


def _rockmass(args: argparse.Namespace, out: TextIO) -> None:
    if args.gt_command == "rmr":
        cond = args.condition
        if cond is None:
            terms = (args.persistence, args.aperture, args.roughness, args.infilling,
                     args.weathering)  # fmt: skip
            if None in terms:
                raise rm.RockMassError("give --condition or all five condition terms")
            cond = rm.rating_condition(*terms)
        r = rm.rmr89(ucs_mpa=args.ucs, rqd=args.rqd, spacing_m=args.spacing, condition=cond,
                     groundwater=args.groundwater, adjustment=args.adjustment)  # fmt: skip
        out.write(f"ratings: UCS {r.ucs:g}, RQD {r.rqd:g}, spacing {r.spacing:g}, condition "
                  f"{r.condition:g}, groundwater {r.groundwater:g}\n")  # fmt: skip
        out.write(f"RMR89 basic {r.basic:g}, adjusted {r.total:g}: class {r.rock_class}\n")
        dry = r.basic - r.groundwater + 15
        if dry > 23:
            out.write(f"GSI = RMR89' - 5 = {rm.gsi_from_rmr(dry):g} (RMR89' {dry:g}, dry)\n")
    elif args.gt_command == "q":
        q = rm.q_value(args.rqd, args.jn, args.jr, args.ja, args.jw, args.srf)
        out.write(f"Q = {q:.3g}: {rm.q_class(q)}\n")
        gsi = rm.gsi_from_q(args.rqd, args.jn, args.jr, args.ja)
        out.write(f"GSI = 9 ln Q' + 44 = {gsi:.0f}\n")
    elif args.gt_command == "smr":
        jd, jdd = _pair(args.joint)
        sd, sdd = _pair(args.slope)
        s = rm.smr(rmr_basic=args.rmr_basic, joint_dip=jd, joint_dipdir=jdd, slope_dip=sd,
                   slope_dipdir=sdd, mode=args.mode, method=args.method)  # fmt: skip
        out.write(f"F1 {s.f1:.2f}, F2 {s.f2:.2f}, F3 {s.f3:g}, F4 {s.f4:g}\n")
        out.write(f"SMR = {s.value:.1f}: class {s.rock_class}\n")
    else:
        h = rm.hoek_brown(sigma_ci=args.sigma_ci, gsi=args.gsi, mi=args.mi, d=args.d,
                          sigma3_max=args.sigma3_max, application=args.application,
                          unit_weight=args.unit_weight, depth=args.depth, ei=args.ei)  # fmt: skip
        out.write(f"mb {h.mb:.4f}, s {h.s:.6f}, a {h.a:.4f}\n")
        out.write(f"uniaxial {h.sigma_c:.3f} MPa, tensile {h.sigma_t:.4f} MPa, "
                  f"global {h.sigma_cm:.3f} MPa\n")  # fmt: skip
        out.write(f"Mohr-Coulomb fit to sigma3max {h.sigma3_max:.3f} MPa: c' {h.cohesion:.3f} MPa, "
                  f"phi' {h.friction:.1f} deg\n")  # fmt: skip
        if h.modulus is not None:
            out.write(f"rock mass modulus Erm {h.modulus:,.0f} MPa\n")


def geotech_command(args: argparse.Namespace, out: TextIO) -> int:
    if args.gt_command in ("rmr", "q", "smr", "hoek-brown"):
        _rockmass(args, out)
        return 0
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
