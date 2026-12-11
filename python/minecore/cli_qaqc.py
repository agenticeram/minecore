"""``minecore qaqc``: CRM control charts with Westgard rules and blank checks
(JK10, JK11). ``minecore qaqc-dup`` and ``qaqc-umpire``: duplicate precision
and umpire laboratory bias (JK12, JK13).

minecore qaqc-dup pairs.csv --a AU --b AU_DUP --group type --hard-limit 10
    --pass-pct 90 --min-mean 0.05 --precision-at 0.5,1,5 --csv d.csv --png d.png
minecore qaqc-umpire pairs.csv --a AU_LAB1 --b AU_LAB2 --confidence 0.95

minecore qaqc assays.csv --grade AU --crm-library crm.csv --rules 1-3s,2-2s,R-4s,10x
    --detection-limit 0.005 --dl-factor 5 --csv qc.csv --png qc.png
"""

from __future__ import annotations

import argparse
from typing import Any, TextIO

from minecore import qaqc, qaqc_pairs


def add_parsers(commands: Any) -> None:
    p = commands.add_parser("qaqc", help="assay QA/QC: CRM control charts, blanks")
    p.add_argument("samples", help="CSV in lab order: sample,type,batch,standard,<grade>")
    p.add_argument("--grade", required=True, help="grade column to check")
    p.add_argument("--crm-library", help="CSV: standard,expected,sd (certificate values)")
    p.add_argument(
        "--rules", default="1-3s,2-2s", help="Westgard rules: 1-2s,1-3s,2-2s,R-4s,4-1s,Nx"
    )
    p.add_argument("--blank-limit", type=float, help="blank fails above this grade")
    p.add_argument("--detection-limit", type=float, help="with --dl-factor: limit = DL x factor")
    p.add_argument("--dl-factor", type=float, help="multiplier of the detection limit")
    p.add_argument("--csv", help="write QC rows with z, rules and status")
    p.add_argument("--png", help="write control charts")
    for name, text in (
        ("qaqc-dup", "duplicate precision: HARD, CV, Thompson-Howarth, RMA"),
        ("qaqc-umpire", "umpire lab bias: paired t, RMA with intervals, QQ"),
    ):
        q = commands.add_parser(name, help=text)
        q.add_argument("pairs", help="CSV, one row per pair: [sample,] a, b [, group]")
        q.add_argument("--a", required=True, help="original / primary lab grade column")
        q.add_argument("--b", required=True, help="duplicate / umpire lab grade column")
        q.add_argument("--group", help="column to split by (duplicate type, batch, lab)")
        q.add_argument("--hard-limit", type=float, help="HARD limit in %%")
        q.add_argument("--pass-pct", type=float, help="%% of pairs that must be within the limit")
        q.add_argument("--min-mean", type=float, default=0.0, help="skip pairs with lower mean")
        q.add_argument("--th-group", type=int, default=11, help="Thompson-Howarth group size")
        q.add_argument("--precision-at", default="", help="grades for precision, e.g. 0.5,1")
        q.add_argument("--confidence", type=float, default=0.95, help="confidence level")
        q.add_argument("--csv", help="write per-pair HARD/HRD table")
        q.add_argument("--png", help="write charts")


def qaqc_command(args: argparse.Namespace, out: TextIO) -> int:
    rows = qaqc.read_samples(args.samples, args.grade)
    certs = qaqc.read_certificates(args.crm_library) if args.crm_library else {}
    if any(r.kind == "crm" for r in rows) and not certs:
        out.write("CRM rows found but no --crm-library given; CRMs not evaluated\n")
    threshold = args.blank_limit
    if threshold is None and args.detection_limit is not None:
        if args.dl_factor is None:
            raise qaqc.QaqcError("--detection-limit needs --dl-factor")
        threshold = args.detection_limit * args.dl_factor
    res = qaqc.evaluate(rows, certs, qaqc.parse_rules(args.rules), threshold)
    for line in qaqc.report_lines(res):
        out.write(line + "\n")
    if args.csv:
        qaqc.write_csv(res, args.csv)
        out.write(f"wrote {args.csv}\n")
    if args.png:
        qaqc.plot(res, certs, args.png)
        out.write(f"wrote {args.png}\n")
    return 0


def _pairs(args: argparse.Namespace, out: TextIO, mode: str) -> int:
    pairs = qaqc_pairs.read_pairs(args.pairs, args.a, args.b, args.group)
    at = [float(x) for x in args.precision_at.replace(";", ",").split(",") if x.strip()]
    if any(c <= 0 for c in at):
        raise qaqc.QaqcError("--precision-at grades must be positive")
    opt = qaqc_pairs.Options(
        args.hard_limit, args.pass_pct, args.min_mean, args.th_group, at, args.confidence
    )
    res = qaqc_pairs.analyse(pairs, opt)
    for line in qaqc_pairs.report_lines(res, opt, mode):
        out.write(line + "\n")
    if args.csv:
        qaqc_pairs.write_csv(pairs, opt, args.csv)
        out.write(f"wrote {args.csv}\n")
    if args.png:
        qaqc_pairs.plot(res, opt, mode, args.png)
        out.write(f"wrote {args.png}\n")
    return 0


def dup_command(args: argparse.Namespace, out: TextIO) -> int:
    return _pairs(args, out, "duplicate")


def umpire_command(args: argparse.Namespace, out: TextIO) -> int:
    return _pairs(args, out, "umpire")


HANDLERS = {"qaqc": qaqc_command, "qaqc-dup": dup_command, "qaqc-umpire": umpire_command}
