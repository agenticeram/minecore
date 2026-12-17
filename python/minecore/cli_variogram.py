"""``minecore variogram``: experimental variogram of a CSV column (JK28),
with a choice of measure, direction, bandwidth and downhole pairs.

minecore variogram composites.csv --grade AU --x X --y Y --z Z
    --measure correlogram --lag 10 --nlags 12 --azimuth 45 --dip 0
    --tolerance 22.5 --bandwidth 20 --table v.csv --png v.png
minecore variogram composites.csv --grade AU --hole BHID --downhole --lag 2 --nlags 10
"""

from __future__ import annotations

import argparse
import math
from typing import Any, TextIO

import numpy as np

from minecore.contact import _col, _read, _value
from minecore.estimation import vgmeasures as vm
from minecore.estimation.variogram import EstimationError


def add_parsers(commands: Any) -> None:
    v = commands.add_parser("variogram", help="experimental variogram from a CSV")
    v.add_argument("samples", help="CSV with x, y, z and a grade column")
    v.add_argument("--grade", required=True, help="grade (or normal score) column")
    v.add_argument("--x", default="x", help="x (east) column")
    v.add_argument("--y", default="y", help="y (north) column")
    v.add_argument("--z", default="z", help="z (elevation) column")
    v.add_argument("--hole", help="hole column (needed for --downhole)")
    v.add_argument("--downhole", action="store_true", help="pairs within the same hole only")
    v.add_argument("--measure", choices=vm.MEASURES, default="semivariogram")
    v.add_argument("--lag", type=float, required=True, help="lag spacing")
    v.add_argument("--nlags", type=int, required=True, help="number of lags")
    v.add_argument("--azimuth", type=float, help="direction azimuth (none: omnidirectional)")
    v.add_argument("--dip", type=float, default=0.0, help="direction dip, degrees down")
    v.add_argument("--tolerance", type=float, default=22.5, help="angular tolerance, degrees")
    v.add_argument("--bandwidth", type=float, help="maximum distance from the direction line")
    v.add_argument("--table", help="write the variogram table (CSV)")
    v.add_argument("--png", help="write the plot")


def _col_values(head: list[str], rows: list[list[str]], name: str, path: str) -> np.ndarray:
    i = _col(head, name, name, path)
    return np.array([_value(r[i]) if i < len(r) else math.nan for r in rows])


def variogram_command(args: argparse.Namespace, out: TextIO) -> int:
    head, rows = _read(args.samples)
    xyz = np.column_stack([_col_values(head, rows, c, args.samples)
                           for c in (args.x, args.y, args.z)])  # fmt: skip
    v = _col_values(head, rows, args.grade, args.samples)
    holes = None
    if args.downhole:
        if not args.hole:
            raise EstimationError("--downhole needs --hole")
        ih = _col(head, args.hole, args.hole, args.samples)
        _, holes = np.unique([r[ih].strip() if ih < len(r) else "" for r in rows],
                             return_inverse=True)  # fmt: skip
    res = vm.measured(xyz, v, args.lag, args.nlags, measure=args.measure, azimuth=args.azimuth,
                      dip=args.dip, tolerance_deg=args.tolerance, bandwidth=args.bandwidth,
                      holes=holes)  # fmt: skip
    if args.azimuth is None:
        label = "omnidirectional"
    else:
        label = f"az {args.azimuth:g} dip {args.dip:g} +-{args.tolerance:g}"
        if args.bandwidth is not None:
            label += f" band {args.bandwidth:g}"
    if args.downhole:
        label += ", downhole"
    for line in vm.report(res, label):
        out.write(line + "\n")
    if args.table:
        vm.write_table(res, args.table)
    if args.png:
        vm.plot(res, args.png, label)
    for path in (args.table, args.png):
        if path:
            out.write(f"wrote {path}\n")
    return 0


HANDLERS = {"variogram": variogram_command}
