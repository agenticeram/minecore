"""``minecore contact``: contact analysis, hard or soft domain boundary (JK17).
``minecore topcut``: top cut selection, decile/Parrish, cumulative CV,
log-probability break, cap table and capped CSV (JK18).

minecore contact assay.csv --grade AU_PPM --domain-file lithology.csv
    --domain LITOLOJI --a AND --b DAC --bin 2 --max-distance 30
    --alpha 0.05 --tolerance 0.15 --table k.csv --png k.png
minecore topcut composites.csv --grade AU --domain-col DOMAIN --domain ORE
    --decile-share 0.4 --decile-ratio 2.3 --percentile-share 0.1
    --cap 12 --apply 12 --csv capped.csv --png t.png
"""

from __future__ import annotations

import argparse
from typing import Any, TextIO

from minecore import contact as ct
from minecore import topcut as tc


def _floats(text: str) -> list[float]:
    return [float(t.replace(",", ".")) for t in text.replace(";", " ").split() if t.strip()]


def _columns(p: Any) -> None:
    p.add_argument("--grade", required=True, help="grade column")
    p.add_argument("--hole", help="hole column (default: found by name)")
    p.add_argument("--from", dest="frm", help="from column")
    p.add_argument("--to", help="to column")
    p.add_argument("--domain-file", help="separate interval file with the domain (lithology log)")
    p.add_argument(
        "--domain", dest="domain_col", help="domain column (in the domain file if given)"
    )


def add_parsers(commands: Any) -> None:
    c = commands.add_parser("contact", help="contact analysis: hard or soft domain boundary")
    c.add_argument("samples", help="CSV: hole, from, to, grade (and domain)")
    _columns(c)
    c.add_argument("--a", help="first domain (negative distances)")
    c.add_argument("--b", help="second domain")
    c.add_argument("--bin", type=float, required=True, help="bin width, m")
    c.add_argument("--max-distance", type=float, required=True, help="m from the contact")
    c.add_argument("--window", type=float, help="near-contact window, m (default one bin)")
    c.add_argument("--max-gap", type=float, default=0.0, help="gap that breaks a run, m")
    c.add_argument("--alpha", type=float, help="significance level for the indication")
    c.add_argument("--tolerance", type=float, help="fraction of the far-field mean")
    c.add_argument("--min-contacts", type=int, default=1, help="pairs with fewer are skipped")
    c.add_argument("--table", help="write binned means")
    c.add_argument("--png", help="write contact profiles")
    t = commands.add_parser("topcut", help="top cut selection: deciles, cumulative CV, break")
    t.add_argument("samples", help="CSV with a grade column (from/to for length weights)")
    _columns(t)
    t.add_argument("--only", dest="domain", help="analyse this domain only")
    t.add_argument("--unweighted", action="store_true", help="ignore from/to lengths")
    t.add_argument("--percentiles", default="95 97.5 99 99.5 99.9", help="caps at percentiles")
    t.add_argument("--cap", default="", help="caps to test, e.g. '10 15 20'")
    t.add_argument("--decile-share", type=float, help="flag if top decile metal share is above")
    t.add_argument("--decile-ratio", type=float, help="flag if top/ninth decile metal is above")
    t.add_argument("--percentile-share", type=float, help="flag if top percentile share above")
    t.add_argument("--apply", type=float, help="cap to write into --csv")
    t.add_argument("--csv", help="copy of the samples with <grade>_cap (needs --apply)")
    t.add_argument("--table", help="write decile and cap tables")
    t.add_argument("--png", help="write log-probability, decile and CV plots")


def _cols(args: argparse.Namespace) -> tuple[ct.Columns, ct.Columns | None]:
    if args.domain_file:
        return ct.Columns(args.grade, args.hole, args.frm, args.to), ct.Columns(
            "", None, None, None, args.domain_col
        )
    return ct.Columns(args.grade, args.hole, args.frm, args.to, args.domain_col), None


def contact_command(args: argparse.Namespace, out: TextIO) -> int:
    cols, dcols = _cols(args)
    if not args.domain_col:
        raise ct.ContactError("--domain (the domain column) is required")
    rows = ct.read_intervals(args.samples, cols, args.domain_file, dcols)
    opt = ct.Options(args.a, args.b, args.bin, args.max_distance, args.window, args.max_gap,
                     args.alpha, args.tolerance, args.min_contacts)  # fmt: skip
    res = ct.analyse(rows, opt)
    for line in ct.report_lines(rows, res, opt, len(ct.SKIPPED.get(args.samples, []))):
        out.write(line + "\n")
    if args.table:
        ct.write_table(res, args.table)
    if args.png:
        ct.plot(res, args.png, args.grade)
    for path in (args.table, args.png):
        if path:
            out.write(f"wrote {path}\n")
    return 0


def topcut_command(args: argparse.Namespace, out: TextIO) -> int:
    if args.domain and not args.domain_col:
        raise tc.TopCutError("--only needs --domain (the domain column)")
    if args.domain_file:
        cols, dcols = _cols(args)
        rows = ct.read_intervals(args.samples, cols, args.domain_file, dcols)
        data = tc.from_intervals(rows, args.domain)
    else:
        data = tc.read_values(
            args.samples, args.grade, domain_col=args.domain_col, domain=args.domain,
            frm=args.frm, to=args.to, weighted=not args.unweighted,
        )  # fmt: skip
    opt = tc.Options(_floats(args.percentiles), _floats(args.cap), args.decile_share,
                     args.decile_ratio, args.percentile_share)  # fmt: skip
    res = tc.analyse(data, opt)
    for line in tc.report_lines(data, res):
        out.write(line + "\n")
    if args.csv:
        if args.apply is None:
            raise tc.TopCutError("--csv needs --apply CAP")
        n = tc.apply_cap(args.samples, args.grade, args.apply, args.csv)
        out.write(f"capped {n} rows at {args.apply:g}\n")
    if args.table:
        tc.write_table(res, args.table)
    if args.png:
        tc.plot(data, res, args.png, args.grade)
    for path in (args.csv, args.table, args.png):
        if path:
            out.write(f"wrote {path}\n")
    return 0


HANDLERS = {"contact": contact_command, "topcut": topcut_command}
