"""``minecore nscore``: normal score transform of a CSV column (JK28).
``minecore backtr``: back-transform scores with a saved transform table.

minecore nscore composites.csv --grade AU --weight DECL_W --out ns.csv
    --table au_trn.csv
minecore backtr estimates.csv --score AU_NS --table au_trn.csv --zmin 0
    --zmax 40 --out au.csv
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from minecore.contact import _col, _read, _value
from minecore.estimation import nscore as ns


def add_parsers(commands: Any) -> None:
    n = commands.add_parser("nscore", help="normal score transform of a column")
    n.add_argument("samples", help="CSV")
    n.add_argument("--grade", required=True, help="column to transform")
    n.add_argument("--weight", help="weight column (declustering or length); default equal")
    n.add_argument("--out", required=True, help="copy of the CSV with <grade>_ns")
    n.add_argument("--table", required=True, help="transform table to write (value, score)")
    b = commands.add_parser("backtr", help="back-transform normal scores to original units")
    b.add_argument("samples", help="CSV with a score column")
    b.add_argument("--score", required=True, help="score column")
    b.add_argument("--table", required=True, help="transform table from nscore")
    b.add_argument("--zmin", type=float, help="lower tail limit (default: no extrapolation)")
    b.add_argument("--zmax", type=float, help="upper tail limit (default: no extrapolation)")
    b.add_argument("--out", required=True, help="copy of the CSV with <score>_bt")


def _delim(path: str) -> str:
    with Path(path).open(encoding="utf-8-sig") as f:
        first = f.readline()
    return ";" if first.count(";") > first.count(",") else ","


def _write(  # noqa: PLR0913, PLR0917
    path: str, src: str, head: list[str], rows: list[list[str]], name: str, vals: np.ndarray
) -> None:
    d = _delim(src)
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=d)
        w.writerow([*head, name])
        for r, v in zip(rows, vals, strict=True):
            t = f"{v:.9g}" if math.isfinite(v) else ""
            w.writerow([*r, t.replace(".", ",") if d == ";" else t])


def _column(rows: list[list[str]], i: int) -> np.ndarray:
    return np.array([_value(r[i]) if i < len(r) else math.nan for r in rows])


def nscore_command(args: argparse.Namespace, out: TextIO) -> int:
    head, rows = _read(args.samples)
    v = _column(rows, _col(head, args.grade, args.grade, args.samples))
    w = _column(rows, _col(head, args.weight, args.weight, args.samples)) if args.weight else None
    t = ns.fit(v, w)
    ok = np.isfinite(v) & (np.isfinite(w) & (w > 0) if w is not None else True)
    y = np.full(v.size, math.nan)
    y[ok] = t.forward(v[ok])
    ww = w[ok] if w is not None else np.ones(int(ok.sum()))
    for line in ns.summary(t, y[ok], ww):
        out.write(line + "\n")
    out.write(f"rows {len(rows)}, transformed {int(ok.sum())}\n")
    name = f"{head[_col(head, args.grade, args.grade, args.samples)]}_ns"
    _write(args.out, args.samples, head, rows, name, y)
    ns.write_table(t, args.table)
    out.write(f"wrote {args.out}\nwrote {args.table}\n")
    return 0


def backtr_command(args: argparse.Namespace, out: TextIO) -> int:
    t = ns.read_table(args.table)
    head, rows = _read(args.samples)
    i = _col(head, args.score, args.score, args.samples)
    y = _column(rows, i)
    z = np.full(y.size, math.nan)
    ok = np.isfinite(y)
    z[ok] = t.back(y[ok], args.zmin, args.zmax)
    below, above = int((y[ok] < t.scores[0]).sum()), int((y[ok] > t.scores[-1]).sum())
    out.write(f"rows {len(rows)}, back-transformed {int(ok.sum())}; beyond the table: "
              f"{below} below, {above} above\n")  # fmt: skip
    _write(args.out, args.samples, head, rows, f"{head[i]}_bt", z)
    out.write(f"wrote {args.out}\n")
    return 0


HANDLERS = {"nscore": nscore_command, "backtr": backtr_command}
