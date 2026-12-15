"""``minecore geochem-threshold``: anomaly thresholds per element (JK16).

minecore geochem-threshold soils.csv --elements "AU_PPB CU_PPM AS_PPM"
    --sd-k 2 --tukey-k 1.5 --mad-k 3 --percentiles "95 98" --dl-fraction 0.5
    --flags flagged.csv --method med+3MAD --table t.csv --png t.png
"""

from __future__ import annotations

import argparse
from typing import Any, TextIO

from minecore import geochem as gc


def _names(text: str | None) -> list[str]:
    return [t for t in (text or "").replace(";", " ").replace(",", " ").split() if t]


def _source(p: Any) -> None:
    p.add_argument("samples", help="CSV with one column per element")
    p.add_argument("--elements", required=True, help="element columns, e.g. 'AU CU AS'")
    p.add_argument("--dl-fraction", type=float, default=0.5,
                   help="value used for <DL, as a fraction of DL")  # fmt: skip
    p.add_argument("--negative-bdl", action="store_true", help="read -DL as below detection")
    p.add_argument("--table", help="write the result table (CSV)")
    p.add_argument("--png", help="write the plot")


def add_parsers(commands: Any) -> None:
    t = commands.add_parser("geochem-threshold", help="geochemical anomaly thresholds")
    _source(t)
    t.add_argument("--sd-k", type=float, help="threshold mean + k SD of log values")
    t.add_argument("--tukey-k", type=float, help="threshold Q3 + k IQR of log values")
    t.add_argument("--mad-k", type=float, help="threshold median + k MAD of log values")
    t.add_argument("--percentiles", help="percentile thresholds, e.g. '95 98'")
    t.add_argument("--flags", help="copy of the samples with anomaly flags")
    t.add_argument("--method", help="method for the 1/0 flag (label as printed)")


def _write(out: TextIO, *paths: str | None) -> None:
    for path in paths:
        if path:
            out.write(f"wrote {path}\n")


def threshold_command(args: argparse.Namespace, out: TextIO) -> int:
    table = gc.read_geochem(args.samples, _names(args.elements), negative_bdl=args.negative_bdl)
    opt = gc.ThresholdOptions(args.sd_k, args.tukey_k, args.mad_k,
                              [float(p) for p in _names(args.percentiles)],
                              args.dl_fraction)  # fmt: skip
    res = gc.thresholds(table, opt)
    for line in gc.threshold_report(table, res, args.dl_fraction):
        out.write(line + "\n")
    if args.flags:
        n = gc.write_flags(table, res, args.dl_fraction, args.flags, args.method)
        out.write(f"samples anomalous in at least one element: {n}\n")
    if args.table:
        gc.write_thresholds(res, args.table)
    if args.png:
        gc.plot_thresholds(table, res, args.dl_fraction, args.png)
    _write(out, args.flags, args.table, args.png)
    return 0


HANDLERS = {"geochem-threshold": threshold_command}
