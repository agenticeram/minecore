"""``minecore qaqc``: CRM control charts with Westgard rules and blank checks
(JK10, JK11).

minecore qaqc assays.csv --grade AU --crm-library crm.csv --rules 1-3s,2-2s,R-4s,10x
    --detection-limit 0.005 --dl-factor 5 --csv qc.csv --png qc.png
"""

from __future__ import annotations

import argparse
from typing import Any, TextIO

from minecore import qaqc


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


HANDLERS = {"qaqc": qaqc_command}
