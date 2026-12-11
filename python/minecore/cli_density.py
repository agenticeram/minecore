"""``minecore density``: bulk density reduction, domain statistics and
regression on grades (JK14). ``minecore density-assign``: write a density
attribute to a block model.

minecore density olcumler.csv --method wax --wax-density 0.9 --domain lito
    --grades FE,S --min 1.5 --max 5.5 --csv d.csv --table t.csv --png d.png
minecore density-assign proje.mcproj model olcumler.csv --domain lito
    --block-domain LITO --domain-map OX=1,SUL=2 --default 2.6 --regression
    --idw-radius 50 --name YOGUNLUK
"""

from __future__ import annotations

import argparse
from typing import Any, TextIO

import numpy as np

from minecore import density as dn


def _common(p: Any) -> None:
    p.add_argument("measurements", help="CSV: sample, method, mass_air, mass_water, ...")
    p.add_argument("--method", default="archimedes", choices=dn.METHODS,
                   help="method for rows without a method column")  # fmt: skip
    p.add_argument("--water-density", type=float, default=1.0, help="g/cm3 at test temperature")
    p.add_argument("--wax-density", type=float, help="paraffin density g/cm3 (wax method)")
    p.add_argument("--min", type=float, dest="min_density", help="reject densities below")
    p.add_argument("--max", type=float, dest="max_density", help="reject densities above")
    p.add_argument("--domain", help="domain column (lithology, oxidation ...)")
    p.add_argument("--grades", default="", help="grade columns for regression, e.g. FE,S")


def add_parsers(commands: Any) -> None:
    p = commands.add_parser("density", help="bulk density: reduction, statistics, regression")
    _common(p)
    p.add_argument("--csv", help="write reduced measurements")
    p.add_argument("--table", help="write domain means and regression coefficients")
    p.add_argument("--png", help="write histograms and density-grade plots")
    a = commands.add_parser("density-assign", help="assign density to a block model")
    a.add_argument("project")
    a.add_argument("model")
    _common(a)
    a.add_argument("--block-domain", help="block attribute holding the domain code")
    a.add_argument("--domain-map", default="", help="sample domain to block code: OX=1,SUL=2")
    a.add_argument("--default", type=float, required=True, help="density for unassigned blocks")
    a.add_argument("--regression", action="store_true", help="use regression on block grades")
    a.add_argument("--no-clip", action="store_true", help="do not clip regression to data range")
    a.add_argument("--idw-radius", type=float, help="inverse distance search radius, m")
    a.add_argument("--idw-min", type=int, default=3)
    a.add_argument("--idw-max", type=int, default=16)
    a.add_argument("--idw-power", type=float, default=2.0)
    a.add_argument("--name", default="density", help="block attribute to write")


def _options(args: argparse.Namespace) -> dn.Options:
    grades = [g.strip() for g in args.grades.replace(";", ",").split(",") if g.strip()]
    return dn.Options(args.method, args.water_density, args.wax_density, args.min_density,
                      args.max_density, args.domain, grades)  # fmt: skip


def density_command(args: argparse.Namespace, out: TextIO) -> int:
    opt = _options(args)
    rows = dn.read_measurements(args.measurements, opt)
    res = dn.analyse(rows, opt)
    for line in dn.report_lines(rows, res, opt):
        out.write(line + "\n")
    if args.csv:
        dn.write_csv(rows, args.csv)
    if args.table:
        dn.write_table(res, args.table)
    if args.png:
        dn.plot(res, rows, opt, args.png)
    for path in (args.csv, args.table, args.png):
        if path:
            out.write(f"wrote {path}\n")
    return 0


def assign_command(args: argparse.Namespace, out: TextIO) -> int:
    from minecore.blockmodel.model import BlockModel  # noqa: PLC0415
    from minecore.project import Project  # noqa: PLC0415

    opt = _options(args)
    if args.block_domain and not opt.domain:
        raise dn.DensityError("--block-domain needs --domain (the sample domain column)")
    rows = dn.read_measurements(args.measurements, opt)
    res = dn.analyse(rows, opt)
    aopt = dn.AssignOptions(args.default, args.block_domain, dn.parse_domain_map(args.domain_map),
                            args.regression, not args.no_clip, args.idw_radius, args.idw_min,
                            args.idw_max, args.idw_power)  # fmt: skip
    with Project.open(args.project) as project:
        model = BlockModel.open(project, args.model)
        cen = model.grid.centroids()
        bdom = model.values(args.block_domain) if args.block_domain else None
        bgr = None
        if args.regression:
            if not opt.grades:
                raise dn.DensityError("--regression needs --grades (block attributes, same names)")
            bgr = np.column_stack([model.values(g) for g in opt.grades])
        dens, src = dn.assign(cen, bdom, bgr, rows, res, aopt)
        model.set_attributes(
            {args.name: dens, f"{args.name}_src": src},
            {args.name: {"unit": "t/m3"}},
            f"density from {args.measurements}",
        )
    out.write(f"{args.name}: {len(dens)} blocks, mean {dens.mean():.3f} t/m3\n")
    for k, v in dn.source_counts(src).items():
        out.write(f"  {k}: {v}\n")
    return 0


HANDLERS = {"density": density_command, "density-assign": assign_command}
