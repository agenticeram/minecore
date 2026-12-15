"""``minecore kna``: kriging neighbourhood analysis on test blocks (JK30).

Samples come from a project (``--project P.mcproj --source table/field``, the
variogram by its saved name) or from a CSV (x, y, z, grade, optional hole;
the variogram as a JSON file in the project's model format).

minecore kna --project P.mcproj --source assay_komp_2m/AU_PPM --variogram au_vg
    --block 1500 2500 300 --block 1600 2550 280 --max 8 12 16 24 32
    --factor 1 1.5 2 --size 10 10 5 --size 20 20 10 --min 4
    --target-ke 0.3 --target-sor 0.9 --table kna.csv --summary kna_ozet.csv --png kna.png
minecore kna P.mcproj --source assay_komp_2m/AU_PPM --variogram au_vg ...
minecore kna composites.csv --grade AU --hole BHID --variogram vg.json
    --blocks test_blocks.csv --max 8 16 24 --factor 1 --size 10 10 5 --min 3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from minecore.estimation import kna
from minecore.estimation.kriging import Method
from minecore.estimation.variogram import Ellipsoid, EstimationError, VariogramModel


def add_parsers(commands: Any) -> None:
    p = commands.add_parser("kna", help="kriging neighbourhood analysis (KE, SoR, neg. weights)")
    p.add_argument("samples", nargs="?",
                   help="CSV of samples/composites, or a .mcproj (same as --project)")  # fmt: skip
    p.add_argument("--project", help=".mcproj with drillholes and saved variograms")
    p.add_argument("--source", help="table/field in the project")
    p.add_argument("--grade", help="grade column (CSV)")
    p.add_argument("--x", help="x column (CSV)")
    p.add_argument("--y", help="y column (CSV)")
    p.add_argument("--z", help="z column (CSV)")
    p.add_argument("--hole", help="hole id column (CSV, for --per-hole)")
    p.add_argument("--variogram", required=True, help="saved variogram name or JSON file")
    p.add_argument("--block", nargs=3, type=float, action="append", default=[],
                   metavar=("X", "Y", "Z"), help="test block centre (repeatable)")  # fmt: skip
    p.add_argument("--blocks", help="CSV of test block centres (x, y, z)")
    p.add_argument("--max", type=int, nargs="+", required=True, help="max samples to try")
    p.add_argument("--min", type=int, required=True, help="minimum samples")
    p.add_argument("--factor", type=float, nargs="+", default=[1.0],
                   help="search ellipsoid factors to try")  # fmt: skip
    p.add_argument("--size", nargs=3, type=float, action="append", required=True,
                   metavar=("DX", "DY", "DZ"), help="block size to try (repeatable)")  # fmt: skip
    p.add_argument(
        "--radius",
        type=float,
        nargs="+",
        help="search ranges, 1 or 3 values (default: longest variogram structure)",
    )
    p.add_argument("--angles", type=float, nargs=3, metavar=("AZ", "DIP", "RAKE"),
                   help="search ellipsoid angles (with --radius)")  # fmt: skip
    p.add_argument("--per-hole", type=int, default=0, help="max samples per hole (0: no limit)")
    p.add_argument("--disc", type=int, nargs=3, default=[2, 2, 2], help="block discretisation")
    p.add_argument("--method", choices=["ok", "sk"], default="ok")
    p.add_argument("--mean", type=float, help="simple kriging mean (default: sample mean)")
    p.add_argument("--target-ke", type=float, help="flag scenarios with KE >= this in all blocks")
    p.add_argument("--target-sor", type=float, help="flag scenarios with SoR >= this")
    p.add_argument("--table", help="write one row per block and scenario (CSV)")
    p.add_argument("--summary", help="write one row per scenario (CSV)")
    p.add_argument("--weights", help="write the weights of one block and scenario (CSV)")
    p.add_argument("--weights-for", nargs=3, metavar=("BLOCK", "MAX", "FACTOR"),
                   help="block number (1-based), max samples and factor for --weights; "
                        "first block size")  # fmt: skip
    p.add_argument("--png", help="write KE / SoR / negative weight charts")
    p.add_argument("--json", action="store_true", help="print the scenario summary as JSON")


def _load(args: argparse.Namespace) -> tuple[Any, Any, Any, VariogramModel]:
    if not args.project and str(args.samples or "").lower().endswith(".mcproj"):
        args.project = args.samples
    if args.project:
        from minecore.blockmodel.workflow import interval_samples, load_variograms  # noqa: PLC0415
        from minecore.cli_modelling import _db, _source  # noqa: PLC0415
        from minecore.project import Project  # noqa: PLC0415

        if not args.source:
            raise EstimationError("--project needs --source table/field")
        with Project.open(args.project, read_only=True) as project:
            s = interval_samples(_db(project), *_source(args.source))
            vgs = load_variograms(project)
            if args.variogram not in vgs and not Path(args.variogram).is_file():
                raise EstimationError(
                    f"no variogram {args.variogram!r}; saved: {', '.join(sorted(vgs)) or 'none'}"
                )
            vg = vgs.get(args.variogram) or _vg_file(args.variogram)
            return s.xyz, s.values, s.hole_index, vg
    if not args.samples or not args.grade:
        raise EstimationError("give a samples CSV with --grade, or --project and --source")
    xyz, values, holes = kna.read_samples(
        args.samples, args.grade, x=args.x, y=args.y, z=args.z, hole=args.hole
    )
    return xyz, values, holes, _vg_file(args.variogram)


def _vg_file(path: str) -> VariogramModel:
    if not Path(path).is_file():
        raise EstimationError(f"variogram file {path!r} not found")
    return VariogramModel.from_json(json.loads(Path(path).read_text(encoding="utf-8")))


def _search(args: argparse.Namespace, vg: VariogramModel) -> Ellipsoid:
    if args.radius:
        r = args.radius * 3 if len(args.radius) == 1 else args.radius
        if len(r) != 3:
            raise EstimationError("--radius takes 1 or 3 values")
        return Ellipsoid(r[0], r[1], r[2], *(args.angles or (0.0, 0.0, 0.0)))
    if not vg.structures:
        raise EstimationError("pure nugget variogram: give the search with --radius")
    return max(vg.structures, key=lambda s: s.ranges.major).ranges


def kna_command(args: argparse.Namespace, out: TextIO) -> int:
    xyz, values, holes, vg = _load(args)
    blocks = [list(b) for b in args.block]
    if args.blocks:
        blocks.extend(kna.read_blocks(args.blocks).tolist())
    if not blocks:
        raise EstimationError("give test blocks with --block X Y Z or --blocks file.csv")
    search = _search(args, vg)
    res = kna.analyse(
        xyz, values, np.asarray(blocks), vg, search,
        max_samples=args.max, factors=args.factor,
        block_sizes=[tuple(s) for s in args.size], min_samples=args.min,
        max_per_hole=args.per_hole, holes=holes, discretisation=tuple(args.disc),
        method=Method.ORDINARY_KRIGING if args.method == "ok" else Method.SIMPLE_KRIGING,
        mean=args.mean, target_ke=args.target_ke, target_sor=args.target_sor,
    )  # fmt: skip
    out.write(
        f"search ellipsoid {search.major:g} x {search.semi:g} x {search.minor:g}, "
        f"angles {search.azimuth:g}/{search.dip:g}/{search.rake:g}; "
        f"{len(res.values)} samples\n"
    )
    for line in kna.report(res):
        out.write(line + "\n")
    if args.table:
        kna.write_rows(res, args.table)
    if args.summary:
        kna.write_summary(res, args.summary)
    if args.png:
        kna.plot(res, args.png)
    if args.weights:
        if not args.weights_for:
            raise EstimationError("--weights needs --weights-for BLOCK MAX FACTOR")
        b, m, f = args.weights_for
        sc = kna.Scenario(int(m), float(f), tuple(args.size[0]))
        kna.write_weights(res, args.weights, int(b) - 1, sc)
    for path in (args.table, args.summary, args.png, args.weights):
        if path:
            out.write(f"written {path}\n")
    if args.json:
        out.write(json.dumps([
            {"block_size": list(s.scenario.block_size), "factor": s.scenario.factor,
             "max_samples": s.scenario.max_samples, "estimated": s.estimated,
             "ke_mean": s.ke_mean, "ke_min": s.ke_min, "sor_mean": s.sor_mean,
             "sor_min": s.sor_min, "negative_pct_mean": s.negative_share_mean,
             "meets_targets": s.meets_targets}
            for s in res.summaries
        ]) + "\n")  # fmt: skip
    return 0


HANDLERS = {"kna": kna_command}
