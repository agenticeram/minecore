"""``minecore blast-predict``: fragmentation, vibration, airblast, flyrock (DP06-DP09).

minecore blast-predict frag --rock-factor 7 --powder-factor 0.5 --charge 250 ...
minecore blast-predict vibration --k 1140 --alpha 1.6 --beta 0.5 --charge 100 --distance 300
minecore blast-predict vibration-fit records.csv --beta 0.5 --confidence 0.95
minecore blast-predict airblast --k 185 --alpha 1.2 --charge 100 --distance 500
minecore blast-predict flyrock --k 13.5 --diameter 115 --density 0.85 --burden 3.5 ...
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from minecore import blastperf as bp


def _floats(text: str) -> list[float]:
    return [float(v) for v in text.replace(";", ",").split(",") if v.strip()]


def add_parsers(commands: Any) -> None:
    p = commands.add_parser(
        "blast-predict", help="blast fragmentation, ground vibration, airblast and flyrock"
    )
    cmds = p.add_subparsers(dest="bp_command", metavar="ACTION", required=True)
    fr = cmds.add_parser("frag", help="Kuz-Ram fragmentation (Rosin-Rammler and Swebrec)")
    fr.add_argument("--rock-factor", type=float, help="A (or give --rmd --jf --rdi --hf)")
    for k in ("rmd", "jf", "rdi", "hf"):
        fr.add_argument(f"--{k}", type=float, help="Cunningham rock factor term")
    fr.add_argument("--powder-factor", type=float, required=True, help="kg/m3")
    fr.add_argument("--charge", type=float, required=True, help="kg per hole")
    fr.add_argument("--rws", type=float, default=100.0, help="weight strength, ANFO = 100")
    fr.add_argument("--burden", type=float, required=True, help="m")
    fr.add_argument("--spacing", type=float, required=True, help="m")
    fr.add_argument("--diameter", type=float, required=True, help="hole diameter, mm")
    fr.add_argument("--deviation", type=float, required=True, help="drilling deviation, m")
    fr.add_argument("--bottom", type=float, required=True, help="bottom charge length, m")
    fr.add_argument("--column", type=float, required=True, help="column charge length, m")
    fr.add_argument("--bench", type=float, required=True, help="bench height, m")
    fr.add_argument("--xmax", type=float, help="largest block, cm (adds Swebrec)")
    fr.add_argument("--sizes", default="5,10,20,30,50,75,100", help="sieve sizes, cm")
    fr.add_argument("--csv", help="write the passing table")
    vi = cmds.add_parser("vibration", help="PPV from a site law, max charge per delay")
    vi.add_argument("--k", type=float, required=True)
    vi.add_argument("--alpha", type=float, required=True)
    vi.add_argument("--beta", type=float, required=True, help="0.5 square-root, 0.333 cube-root")
    vi.add_argument("--charge", type=float, help="charge per delay, kg")
    vi.add_argument("--distance", required=True, help="distances, m (comma separated)")
    vi.add_argument("--limit", type=float, help="PPV limit, mm/s: max charge per delay")
    vf = cmds.add_parser("vibration-fit", help="fit K and alpha to monitoring records")
    vf.add_argument("file", help="CSV: distance,charge,ppv")
    vf.add_argument("--beta", type=float, required=True)
    vf.add_argument("--confidence", type=float, required=True, help="e.g. 0.95")
    vf.add_argument("--limit", type=float, help="PPV limit, mm/s")
    vf.add_argument("--distance", help="distances for the max charge table, m")
    ab = cmds.add_parser("airblast", help="airblast pressure and dB(L)")
    ab.add_argument("--k", type=float, required=True, help="site constant, Pa")
    ab.add_argument("--alpha", type=float, required=True)
    ab.add_argument("--charge", type=float, required=True, help="charge per delay, kg")
    ab.add_argument("--distance", required=True, help="distances, m")
    ab.add_argument("--limit-db", type=float, help="limit, dB(L), flags exceedance")
    fl = cmds.add_parser("flyrock", help="Richards and Moore flyrock distances")
    fl.add_argument("--k", type=float, required=True, help="site constant")
    fl.add_argument("--charge-per-m", type=float, help="kg/m (or --diameter and --density)")
    fl.add_argument("--diameter", type=float, help="mm")
    fl.add_argument("--density", type=float, help="explosive density, g/cm3")
    fl.add_argument("--burden", type=float, required=True, help="m")
    fl.add_argument("--stemming", type=float, required=True, help="m")
    fl.add_argument("--angle", type=float, required=True, help="hole angle from horizontal, deg")
    fl.add_argument("--safety", type=float, required=True, help="safety factor on distance")


def _frag(args: argparse.Namespace, out: TextIO) -> None:
    if args.rock_factor is not None:
        a = args.rock_factor
    elif None not in (args.rmd, args.jf, args.rdi, args.hf):
        a = bp.rock_factor(args.rmd, args.jf, args.rdi, args.hf)
    else:
        raise bp.BlastPerfError("give --rock-factor or all of --rmd --jf --rdi --hf")
    x50 = bp.x50_kuzram(a, args.powder_factor, args.charge, args.rws)
    n = bp.uniformity(
        args.burden, args.spacing, args.diameter, args.deviation, args.bottom, args.column,
        args.bench,
    )  # fmt: skip
    out.write(f"rock factor A      : {a:.2f}\n")
    out.write(f"X50                : {x50:.1f} cm\n")
    out.write(f"uniformity n       : {n:.2f}\n")
    out.write(
        f"X20 / X80          : {bp.size_at(0.2, x50, n):.1f} / {bp.size_at(0.8, x50, n):.1f} cm\n"
    )
    sizes = np.array(_floats(args.sizes))
    rr = bp.rosin_rammler(sizes, x50, n)
    cols = ["size_cm", "rosin_rammler_%"]
    table = [sizes, 100 * rr]
    if args.xmax:
        b = bp.swebrec_b(x50, args.xmax, n)
        out.write(f"Swebrec b          : {b:.2f} (xmax {args.xmax} cm)\n")
        cols.append("swebrec_%")
        table.append(100 * bp.swebrec(sizes, x50, args.xmax, b))
    out.write(",".join(cols) + "\n")
    rows = list(zip(*table, strict=True))
    for r in rows:
        out.write(",".join(f"{v:.1f}" for v in r) + "\n")
    if args.csv:
        with Path(args.csv).open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(cols)
            w.writerows([[f"{v:.2f}" for v in r] for r in rows])


def _max_charge_table(
    out: TextIO, distances: list[float], limit: float, law: tuple[float, float, float]
) -> None:
    k, alpha, beta = law
    out.write(f"max charge per delay for PPV {limit} mm/s\n")
    out.write("distance_m,max_charge_kg\n")
    for d in distances:
        out.write(f"{d:.0f},{bp.max_charge(d, limit, k, alpha, beta):.1f}\n")


def _vibration(args: argparse.Namespace, out: TextIO) -> None:
    dist = _floats(args.distance)
    if args.charge:
        v = bp.ppv(np.array(dist), np.full(len(dist), args.charge), args.k, args.alpha, args.beta)
        out.write(f"charge per delay {args.charge} kg\n")
        out.write("distance_m,scaled_distance,ppv_mm_s\n")
        for d, p in zip(dist, v, strict=True):
            sd = d / args.charge**args.beta
            out.write(f"{d:.0f},{sd:.2f},{p:.2f}\n")
    if args.limit:
        _max_charge_table(out, dist, args.limit, (args.k, args.alpha, args.beta))
    if not args.charge and not args.limit:
        raise bp.BlastPerfError("give --charge (PPV) and/or --limit (max charge)")


def _vibration_fit(args: argparse.Namespace, out: TextIO) -> None:
    rows = []
    text = Path(args.file).read_text(encoding="utf-8-sig")
    for line in text.splitlines():
        cells = line.replace(";", ",").split(",")
        try:
            rows.append([float(c) for c in cells[:3]])
        except ValueError:
            continue
    a = np.array(rows)
    if a.ndim != 2 or a.shape[1] < 3:
        raise bp.BlastPerfError(f"{args.file}: need distance,charge,ppv rows")
    law = bp.fit_site_law(a[:, 0], a[:, 1], a[:, 2], beta=args.beta, confidence=args.confidence)
    out.write(f"records            : {law.n}\n")
    out.write(f"PPV = {law.k:.1f} * SD^-{law.alpha:.3f}   (SD = R / W^{law.beta:g})\n")
    out.write(f"R2                 : {law.r2:.3f}\n")
    out.write(f"sigma log10 PPV    : {law.sigma:.3f}\n")
    pct = 100 * law.confidence
    out.write(f"upper line {pct:.0f} %  : PPV = {law.k_upper:.1f} * SD^-{law.alpha:.3f}\n")
    if args.limit and args.distance:
        law3 = (law.k_upper, law.alpha, law.beta)
        _max_charge_table(out, _floats(args.distance), args.limit, law3)


def _airblast(args: argparse.Namespace, out: TextIO) -> None:
    dist = np.array(_floats(args.distance))
    pa = bp.airblast_pa(dist, np.full(len(dist), args.charge), args.k, args.alpha)
    db = bp.to_db(pa)
    out.write("distance_m,pressure_pa,level_dbl" + (",status" if args.limit_db else "") + "\n")
    for d, p, level in zip(dist, pa, db, strict=True):
        flag = ""
        if args.limit_db:
            flag = ",OVER" if level > args.limit_db else ",OK"
        out.write(f"{d:.0f},{p:.1f},{level:.1f}{flag}\n")


def _flyrock(args: argparse.Namespace, out: TextIO) -> None:
    if args.charge_per_m:
        m = args.charge_per_m
    elif args.diameter and args.density:
        m = bp.charge_per_metre(args.diameter, args.density)
    else:
        raise bp.BlastPerfError("give --charge-per-m, or --diameter and --density")
    f = bp.flyrock(
        k=args.k, charge_per_m=m, burden=args.burden, stemming=args.stemming,
        hole_angle_deg=args.angle, safety_factor=args.safety,
    )  # fmt: skip
    out.write(f"charge per metre   : {m:.2f} kg/m\n")
    out.write(f"face burst         : {f.face_burst:.0f} m\n")
    out.write(f"cratering          : {f.cratering:.0f} m\n")
    out.write(f"rifling            : {f.rifling:.0f} m\n")
    out.write(f"clearance distance : {f.clearance:.0f} m (safety factor {args.safety})\n")


def blast_predict_command(args: argparse.Namespace, out: TextIO) -> int:
    {
        "frag": _frag,
        "vibration": _vibration,
        "vibration-fit": _vibration_fit,
        "airblast": _airblast,
        "flyrock": _flyrock,
    }[args.bp_command](args, out)
    return 0


HANDLERS = {"blast-predict": blast_predict_command}
