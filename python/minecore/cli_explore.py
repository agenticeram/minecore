"""``minecore stats-domain``: grade statistics and box plots by domain (JK15).
``minecore stats-correl``: correlation matrix, scatter and OLS/RMA regression.

minecore stats-domain composites.csv --grade AU --domain DOMAIN
    --domains "OX TR FR" --whisker 1.5 --log --cv-limit 2
    --table boxes.csv --png boxes.png
minecore stats-correl assay.csv --columns "AU CU AG" --domain DOMAIN --only OX
    --log --table r.csv --png r.png
"""

from __future__ import annotations

import argparse
from typing import Any, TextIO

from minecore import explore as ex


def _names(text: str | None) -> list[str]:
    return [t for t in (text or "").replace(";", " ").replace(",", " ").split() if t]


def _source(p: Any) -> None:
    p.add_argument("samples", help="CSV of samples or composites")
    p.add_argument("--from", dest="frm", help="from column (length weights)")
    p.add_argument("--to", help="to column")
    p.add_argument("--unweighted", action="store_true", help="ignore from/to lengths")
    p.add_argument("--table", help="write the result table (CSV)")
    p.add_argument("--png", help="write the plot")


def add_parsers(commands: Any) -> None:
    b = commands.add_parser("stats-domain", help="grade statistics and box plots by domain")
    _source(b)
    b.add_argument("--grade", required=True, help="grade column")
    b.add_argument("--domain", dest="domain_col", help="domain column (none: all samples)")
    b.add_argument("--domains", help="domains to compare, in this order (default: all)")
    b.add_argument("--whisker", type=float, default=1.5, help="whisker length in IQR (Tukey 1.5)")
    b.add_argument("--log", action="store_true", help="box on log grade")
    b.add_argument("--cv-limit", type=float, help="flag domains with a CV above this")
    c = commands.add_parser("stats-correl", help="correlation matrix, scatter, OLS/RMA regression")
    _source(c)
    c.add_argument("--columns", required=True, help="columns; regression is 2nd on 1st")
    c.add_argument("--domain", dest="domain_col", help="domain column")
    c.add_argument("--only", dest="domain", help="this domain only (needs --domain)")
    c.add_argument("--log", action="store_true", help="correlate log values")


def _table(args: argparse.Namespace, columns: list[str], domain: str | None) -> ex.Table:
    return ex.read_table(
        args.samples, columns, domain_col=domain, frm=args.frm, to=args.to,
        weighted=not args.unweighted,
    )  # fmt: skip


def stats_domain_command(args: argparse.Namespace, out: TextIO) -> int:
    table = _table(args, [args.grade], args.domain_col)
    res = ex.domain_boxes(table, args.grade, domains=_names(args.domains) or None,
                          k=args.whisker, log=args.log, cv_limit=args.cv_limit)  # fmt: skip
    for line in ex.box_report(table, res):
        out.write(line + "\n")
    if args.table:
        ex.write_boxes(res, args.table)
    if args.png:
        ex.plot_boxes(res, args.png)
    for path in (args.table, args.png):
        if path:
            out.write(f"wrote {path}\n")
    return 0


def stats_correl_command(args: argparse.Namespace, out: TextIO) -> int:
    if args.domain and not args.domain_col:
        raise ex.ExploreError("--only needs --domain (the domain column)")
    columns = _names(args.columns)
    table = _table(args, columns, args.domain_col)
    res = ex.correlation(table, columns, domain=args.domain, log=args.log)
    for line in ex.corr_report(table, res, args.domain):
        out.write(line + "\n")
    if args.table:
        ex.write_corr(res, args.table)
    if args.png:
        ex.plot_corr(res, args.png)
    for path in (args.table, args.png):
        if path:
            out.write(f"wrote {path}\n")
    return 0


HANDLERS = {"stats-domain": stats_domain_command, "stats-correl": stats_correl_command}
