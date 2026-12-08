"""``minecore inclinometer``: traversing probe inclinometer reduction (JT46).

minecore inclinometer readings.csv --interval 0.5 --constant 25000 --a0-azimuth 120
    --baseline 2026-10-01 --shear 2 --csv out.csv --png out.png
"""

from __future__ import annotations

import argparse
from typing import Any, TextIO

from minecore.geotech import inclinometer as inc


def add_parsers(commands: Any) -> None:
    p = commands.add_parser("inclinometer", help="probe inclinometer displacement profiles")
    p.add_argument("readings", help="CSV: date,depth,a0,a180,b0,b180")
    p.add_argument("--interval", type=float, required=True, help="reading interval, m")
    p.add_argument("--constant", type=float, required=True, help="instrument constant K")
    p.add_argument("--a0-azimuth", type=float, required=True, help="A0 groove azimuth, deg")
    p.add_argument("--baseline", help="baseline survey date (default the earliest)")
    p.add_argument("--shear", type=float, help="flag intervals moving >= this, mm")
    p.add_argument("--csv", help="write the profiles")
    p.add_argument("--png", help="write A, B and resultant profile charts")


def inclinometer_command(args: argparse.Namespace, out: TextIO) -> int:
    surveys = inc.read_csv(args.readings)
    by_date = {s.date: s for s in surveys}
    base = by_date.get(args.baseline) if args.baseline else surveys[0]
    if base is None:
        raise inc.InclinometerError(f"no survey on {args.baseline}")
    profiles = [
        inc.reduce(s, base, interval=args.interval, constant=args.constant,
                   a0_azimuth=args.a0_azimuth)
        for s in surveys
        if s is not base
    ]  # fmt: skip
    out.write(f"{len(surveys)} surveys, baseline {base.date}\n")
    for line in inc.report_lines(profiles, args.shear):
        out.write(line + "\n")
    if args.csv:
        inc.write_csv(profiles, args.csv)
        out.write(f"wrote {args.csv}\n")
    if args.png:
        inc.plot(profiles, args.png)
        out.write(f"wrote {args.png}\n")
    return 0


HANDLERS = {"inclinometer": inclinometer_command}
