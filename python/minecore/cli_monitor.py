"""``minecore slope-monitor``: prism/GNSS displacements, velocity, inverse
velocity failure time and TARP levels (JT42-JT44).

minecore slope-monitor readings.csv --window 24 --levels "Green:0,Yellow:5,Red:20"
    --inverse-velocity --onset 2026-11-20 --csv out.csv --png out.png
"""

from __future__ import annotations

import argparse
from typing import Any, TextIO

from minecore.geotech import monitoring as mon


def add_parsers(commands: Any) -> None:
    p = commands.add_parser(
        "slope-monitor", help="prism/GNSS displacement, velocity, inverse velocity, TARP"
    )
    p.add_argument("readings", help="CSV: point,time,east,north,elevation")
    p.add_argument("--window", type=float, required=True, help="velocity window, hours")
    p.add_argument("--baseline", help="baseline time (ISO); default first reading")
    p.add_argument("--points", help="comma list of points (default all)")
    p.add_argument("--levels", help="TARP levels NAME:MM_PER_DAY,... (user thresholds)")
    p.add_argument("--inverse-velocity", action="store_true", help="fit 1/v, failure time")
    p.add_argument("--onset", help="start of the acceleration for the 1/v fit (ISO)")
    p.add_argument("--csv", help="write the displacement table")
    p.add_argument("--png", help="write displacement, velocity and 1/v charts")


def monitor_command(args: argparse.Namespace, out: TextIO) -> int:
    series = mon.read_csv(args.readings)
    if args.points:
        want = [p.strip() for p in args.points.split(",") if p.strip()]
        unknown = [p for p in want if p not in series]
        if unknown:
            raise mon.MonitoringError(f"unknown points: {', '.join(unknown)}")
        series = {p: series[p] for p in want}
    base = mon._days(args.baseline) if args.baseline else None
    moves = [mon.movement(s, args.window / 24.0, base) for s in series.values()]
    levels = mon.parse_levels(args.levels) if args.levels else []
    fits = {}
    if args.inverse_velocity:
        onset = mon._days(args.onset) if args.onset else None
        for m in moves:
            try:
                fits[m.point] = mon.inverse_velocity(m, onset)
            except mon.MonitoringError as exc:
                out.write(f"{exc}\n")
    out.write(f"{len(moves)} points, velocity window {args.window:g} h\n")
    for line in mon.report_lines(moves, levels, fits):
        out.write(line + "\n")
    if args.csv:
        mon.write_csv(moves, args.csv, levels)
        out.write(f"wrote {args.csv}\n")
    if args.png:
        mon.plot(moves, args.png, fits)
        out.write(f"wrote {args.png}\n")
    return 0


HANDLERS = {"slope-monitor": monitor_command}
