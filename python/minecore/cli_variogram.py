"""``minecore variogram``: experimental variogram of a CSV column (JK28),
with a choice of measure, direction, bandwidth and downhole pairs.

minecore variogram composites.csv --grade AU --x X --y Y --z Z
    --measure correlogram --lag 10 --nlags 12 --azimuth 45 --dip 0
    --tolerance 22.5 --bandwidth 20 --table v.csv --png v.png
minecore variogram composites.csv --grade AU --hole BHID --downhole --lag 2 --nlags 10
``minecore variogram-indicator``: indicator variograms at grade or quantile
cutoffs.

minecore variogram-indicator composites.csv --grade AU --quantiles 0.25,0.5,0.75,0.9
    --lag 10 --nlags 12 --azimuth 45 --png iv.png
``minecore variogram-cross``: direct and cross variograms of two or more
columns (isotopic samples).

minecore variogram-cross composites.csv --grades AU,CU --lag 10 --nlags 12 --png cv.png
``minecore variogram-lmc``: linear model of coregionalisation fitted to the
direct and cross variograms (Goulard-Voltz); structure ranges are inputs.

minecore variogram-lmc composites.csv --grades AU,CU --lag 10 --nlags 12
    --structure nugget --structure spherical:40 --structure spherical:150
    --json lmc.json --png lmc.png
``minecore variogram-map``: variogram map in a plane and the direction of
greatest continuity.

minecore variogram-map composites.csv --grade AU --cell 10 --ncells 15
    --thickness 10 --search-lag 10 --search-nlags 5 --step 15 --png map.png
"""

from __future__ import annotations

import argparse
import math
from typing import Any, TextIO

import numpy as np

from minecore.contact import _col, _read, _value
from minecore.estimation import crossvg, lmc, vgmap
from minecore.estimation import indicator_vg as ivg
from minecore.estimation import vgmeasures as vm
from minecore.estimation.variogram import EstimationError


def _pair_options(p: Any, grade_help: str | None) -> None:
    """Sample file, columns and pair selection shared by the variogram commands."""
    p.add_argument("samples", help="CSV with x, y, z and a grade column")
    if grade_help:
        p.add_argument("--grade", required=True, help=grade_help)
    else:
        p.add_argument("--grades", required=True, help="two or more columns, comma separated")
    p.add_argument("--x", default="x", help="x (east) column")
    p.add_argument("--y", default="y", help="y (north) column")
    p.add_argument("--z", default="z", help="z (elevation) column")
    p.add_argument("--hole", help="hole column (needed for --downhole)")
    p.add_argument("--downhole", action="store_true", help="pairs within the same hole only")
    p.add_argument("--lag", type=float, required=True, help="lag spacing")
    p.add_argument("--nlags", type=int, required=True, help="number of lags")
    p.add_argument("--azimuth", type=float, help="direction azimuth (none: omnidirectional)")
    p.add_argument("--dip", type=float, default=0.0, help="direction dip, degrees down")
    p.add_argument("--tolerance", type=float, default=22.5, help="angular tolerance, degrees")
    p.add_argument("--bandwidth", type=float, help="maximum distance from the direction line")


def add_parsers(commands: Any) -> None:
    v = commands.add_parser("variogram", help="experimental variogram from a CSV")
    _pair_options(v, "grade (or normal score) column")
    v.add_argument("--measure", choices=vm.MEASURES, default="semivariogram")
    v.add_argument("--table", help="write the variogram table (CSV)")
    v.add_argument("--png", help="write the plot")
    iv = commands.add_parser("variogram-indicator", help="indicator variograms at cutoffs")
    _pair_options(iv, "grade column")
    cut = iv.add_mutually_exclusive_group(required=True)
    cut.add_argument("--cutoffs", help="grade cutoffs, comma separated")
    cut.add_argument("--quantiles", help="cutoffs at these data quantiles, e.g. 0.25,0.5,0.9")
    iv.add_argument("--table", help="write the variograms (CSV, one row per cutoff and lag)")
    iv.add_argument("--png", help="write the plot")
    cv = commands.add_parser("variogram-cross", help="direct and cross variograms")
    _pair_options(cv, None)
    cv.add_argument("--table", help="write the variograms (CSV, one row per pair and lag)")
    cv.add_argument("--png", help="write the plot matrix")
    lm = commands.add_parser("variogram-lmc", help="fit a linear model of coregionalisation")
    _pair_options(lm, None)
    lm.add_argument("--structure", action="append", required=True,
                    help="nugget, or type:range or type:major/semi/minor "
                    "(spherical, exponential, gaussian); repeat per structure")  # fmt: skip
    lm.add_argument("--model-azimuth", type=float, default=0.0, help="ellipsoid azimuth")
    lm.add_argument("--model-dip", type=float, default=0.0, help="ellipsoid dip")
    lm.add_argument("--model-rake", type=float, default=0.0, help="ellipsoid rake")
    lm.add_argument("--json", help="write the model (and one direct model per variable)")
    lm.add_argument("--png", help="write the fitted variogram matrix")
    m = commands.add_parser("variogram-map", help="variogram map and direction search")
    m.add_argument("samples", help="CSV with x, y, z and a grade column")
    m.add_argument("--grade", required=True, help="grade (or normal score) column")
    m.add_argument("--x", default="x", help="x (east) column")
    m.add_argument("--y", default="y", help="y (north) column")
    m.add_argument("--z", default="z", help="z (elevation) column")
    m.add_argument("--cell", type=float, required=True, help="map cell size")
    m.add_argument("--ncells", type=int, required=True, help="cells each way from the origin")
    m.add_argument("--vertical", type=float, help="vertical plane along this azimuth "
                   "(default: horizontal plane)")  # fmt: skip
    m.add_argument("--thickness", type=float, help="max distance of pairs from the plane")
    m.add_argument(
        "--search-lag", type=float, help="lag for the direction search (none: no search)"
    )
    m.add_argument("--search-nlags", type=int, default=5, help="lags averaged in the search")
    m.add_argument("--step", type=float, default=15.0, help="azimuth step, degrees")
    m.add_argument("--tolerance", type=float, default=22.5, help="angular tolerance, degrees")
    m.add_argument("--bandwidth", type=float, help="bandwidth for the direction search")
    m.add_argument("--table", help="write the map cells (CSV)")
    m.add_argument("--png", help="write the map")


def _col_values(head: list[str], rows: list[list[str]], name: str, path: str) -> np.ndarray:
    i = _col(head, name, name, path)
    return np.array([_value(r[i]) if i < len(r) else math.nan for r in rows])


def _samples(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Coordinates, values (one column, or (n, p) for ``--grades``) and hole ids."""
    head, rows = _read(args.samples)
    xyz = np.column_stack([_col_values(head, rows, c, args.samples)
                           for c in (args.x, args.y, args.z)])  # fmt: skip
    if getattr(args, "grades", None):
        v = np.column_stack([_col_values(head, rows, c, args.samples)
                             for c in _names(args.grades)])  # fmt: skip
    else:
        v = _col_values(head, rows, args.grade, args.samples)
    holes = None
    if args.downhole:
        if not args.hole:
            raise EstimationError("--downhole needs --hole")
        ih = _col(head, args.hole, args.hole, args.samples)
        _, holes = np.unique([r[ih].strip() if ih < len(r) else "" for r in rows],
                             return_inverse=True)  # fmt: skip
    return xyz, v, holes


def _label(args: argparse.Namespace) -> str:
    if args.azimuth is None:
        label = "omnidirectional"
    else:
        label = f"az {args.azimuth:g} dip {args.dip:g} +-{args.tolerance:g}"
        if args.bandwidth is not None:
            label += f" band {args.bandwidth:g}"
    if args.downhole:
        label += ", downhole"
    return label


def _wrote(args: argparse.Namespace, out: TextIO) -> None:
    for path in (args.table, args.png):
        if path:
            out.write(f"wrote {path}\n")


def _names(text: str) -> list[str]:
    return [t.strip() for t in text.replace(";", ",").split(",") if t.strip()]


def _numbers(text: str, what: str) -> list[float]:
    try:
        return [float(t) for t in text.replace(";", ",").split(",") if t.strip()]
    except ValueError as exc:
        raise EstimationError(f"{what}: give numbers separated by commas") from exc


def variogram_command(args: argparse.Namespace, out: TextIO) -> int:
    xyz, v, holes = _samples(args)
    res = vm.measured(xyz, v, args.lag, args.nlags, measure=args.measure, azimuth=args.azimuth,
                      dip=args.dip, tolerance_deg=args.tolerance, bandwidth=args.bandwidth,
                      holes=holes)  # fmt: skip
    label = _label(args)
    for line in vm.report(res, label):
        out.write(line + "\n")
    if args.table:
        vm.write_table(res, args.table)
    if args.png:
        vm.plot(res, args.png, label)
    _wrote(args, out)
    return 0


def variogram_indicator_command(args: argparse.Namespace, out: TextIO) -> int:
    xyz, v, holes = _samples(args)
    if args.quantiles:
        cutoffs = ivg.quantile_cutoffs(v, _numbers(args.quantiles, "--quantiles"))
    else:
        cutoffs = np.array(_numbers(args.cutoffs, "--cutoffs"))
    res = ivg.indicator_variograms(
        xyz, v, cutoffs, args.lag, args.nlags, azimuth=args.azimuth, dip=args.dip,
        tolerance_deg=args.tolerance, bandwidth=args.bandwidth, holes=holes,
    )  # fmt: skip
    label = _label(args)
    for line in ivg.report(res, label):
        out.write(line + "\n")
    if args.table:
        ivg.write_table(res, args.table)
    if args.png:
        ivg.plot(res, args.png, label)
    _wrote(args, out)
    return 0


def variogram_cross_command(args: argparse.Namespace, out: TextIO) -> int:
    xyz, v, holes = _samples(args)
    res = crossvg.cross_variograms(
        xyz, v, _names(args.grades), args.lag, args.nlags, azimuth=args.azimuth, dip=args.dip,
        tolerance_deg=args.tolerance, bandwidth=args.bandwidth, holes=holes,
    )  # fmt: skip
    label = _label(args)
    for line in crossvg.report(res, label):
        out.write(line + "\n")
    if args.table:
        crossvg.write_table(res, args.table)
    if args.png:
        crossvg.plot(res, args.png, label)
    _wrote(args, out)
    return 0


def variogram_lmc_command(args: argparse.Namespace, out: TextIO) -> int:
    xyz, v, holes = _samples(args)
    cv = crossvg.cross_variograms(
        xyz, v, _names(args.grades), args.lag, args.nlags, azimuth=args.azimuth, dip=args.dip,
        tolerance_deg=args.tolerance, bandwidth=args.bandwidth, holes=holes,
    )  # fmt: skip
    angles = (args.model_azimuth, args.model_dip, args.model_rake)
    basics = [lmc.parse_structure(t, angles) for t in args.structure]
    direction = lmc.direction_vector(args.azimuth, args.dip)
    model = lmc.fit_lmc(cv, basics, direction=direction)
    out.write(f"experimental: {_label(args)}; isotopic samples {cv.used}\n")
    for line in lmc.report(model, cv, direction):
        out.write(line + "\n")
    if args.json:
        for path in lmc.write_json(model, args.json):
            out.write(f"wrote {path}\n")
    if args.png:
        lmc.plot(model, cv, direction, args.png)
        out.write(f"wrote {args.png}\n")
    return 0


def variogram_map_command(args: argparse.Namespace, out: TextIO) -> int:
    head, rows = _read(args.samples)
    xyz = np.column_stack([_col_values(head, rows, c, args.samples)
                           for c in (args.x, args.y, args.z)])  # fmt: skip
    v = _col_values(head, rows, args.grade, args.samples)
    m = vgmap.vgmap(xyz, v, args.cell, args.ncells, vertical_azimuth=args.vertical,
                    thickness=args.thickness)  # fmt: skip
    scan = None
    if args.search_lag:
        scan = vgmap.direction_scan(
            xyz, v, args.search_lag, args.search_nlags,
            step=args.step, tolerance_deg=args.tolerance, bandwidth=args.bandwidth,
        )  # fmt: skip
    for line in vgmap.report(m, scan):
        out.write(line + "\n")
    if args.table:
        vgmap.write_map(m, args.table)
    if args.png:
        vgmap.plot(m, scan, args.png)
    for path in (args.table, args.png):
        if path:
            out.write(f"wrote {path}\n")
    return 0


HANDLERS = {
    "variogram": variogram_command,
    "variogram-indicator": variogram_indicator_command,
    "variogram-cross": variogram_cross_command,
    "variogram-lmc": variogram_lmc_command,
    "variogram-map": variogram_map_command,
}
