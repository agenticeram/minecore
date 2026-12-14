"""Exploratory statistics by domain (catalogue JK15).

Complements ``estimation.statistics`` (summary, probability plot, cell
declustering) with the comparisons a resource geologist makes before
estimation, on one CSV of samples or composites. When from/to columns exist
every statistic is length weighted; ``weighted=False`` ignores them.

Domain comparison (box plots):

- Per domain: n, total length, weighted mean, SD, CV, minimum, Q1, median,
  Q3, maximum. Quantiles use the weighted Hazen rule: each sample sits at
  the centre of its share of the cumulative weight, F_i = (W_(i-1) + w_i/2)/W,
  and the quantile is interpolated linearly between these points (for equal
  weights this is (i - 0.5)/n).
- Tukey box: whiskers reach the furthest sample inside Q1 - k IQR and
  Q3 + k IQR; samples outside are drawn one by one. k is a user input
  (Tukey used 1.5). With ``log=True`` the fences are computed on log grade,
  which suits skewed grades; zero and negative grades are then left out of
  the box and counted.
- Optional CV limit (user input): domains above it are flagged, the usual
  prompt to split the domain or cap before estimation.
- Kruskal-Wallis rank test across the domains (unweighted), as a check that
  the domains differ at all.

Linked selection between a plot and the 3D view is not here; see
KNOWN_LIMITATIONS.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats

from minecore.contact import ContactError, _col, _read, _value
from minecore.qaqc import QaqcError, parse_value


class ExploreError(ContactError):
    pass


@dataclass
class Table:
    """Numeric columns of a sample file (NaN where missing) with weights and domains."""

    names: list[str]
    values: dict[str, np.ndarray]
    weights: np.ndarray
    domains: np.ndarray  # str, "" when no domain column
    weighted: bool
    rows_total: int
    bad_length: int


def read_table(  # noqa: PLR0913
    path: str | Path,
    columns: Sequence[str],
    *,
    domain_col: str | None = None,
    frm: str | None = None,
    to: str | None = None,
    weighted: bool = True,
) -> Table:
    head, rows = _read(path)
    idx = [_col(head, c, c, path) for c in columns]
    names = [head[i] for i in idx]
    idom = _col(head, domain_col, "domain", path) if domain_col else None
    i0 = i1 = None
    if weighted:
        try:
            i0 = _col(head, frm, "from", path)
            i1 = _col(head, to, "to", path)
        except ContactError:
            if frm or to:
                raise
    cols: list[list[float]] = [[] for _ in idx]
    wts: list[float] = []
    doms: list[str] = []
    bad = 0
    for r in rows:
        w = 1.0
        if i0 is not None and i1 is not None:
            try:
                w = parse_value(r[i1]) - parse_value(r[i0])
            except (IndexError, QaqcError):
                w = math.nan
            if not w > 0:
                bad += 1
                continue
        for k, i in enumerate(idx):
            cols[k].append(_value(r[i]) if i < len(r) else math.nan)
        wts.append(w)
        doms.append(r[idom].strip() if idom is not None and idom < len(r) else "")
    if not wts:
        raise ExploreError(f"{path}: no usable rows")
    return Table(
        names,
        {n: np.array(c) for n, c in zip(names, cols, strict=True)},
        np.array(wts),
        np.array(doms, dtype=object),
        i0 is not None,
        len(rows),
        bad,
    )


def weighted_quantiles(v: np.ndarray, w: np.ndarray, probs: Sequence[float]) -> np.ndarray:
    """Weighted Hazen quantiles (probabilities 0..1)."""
    order = np.argsort(v, kind="stable")
    vs, ws = v[order], w[order]
    cum = np.cumsum(ws)
    pos = (cum - 0.5 * ws) / cum[-1]
    return np.asarray(np.interp(np.asarray(probs, dtype=float), pos, vs), dtype=float)


@dataclass
class Box:
    domain: str
    n: int
    length: float
    mean: float
    sd: float
    cv: float
    minimum: float
    q1: float
    median: float
    q3: float
    maximum: float
    whisker_lo: float
    whisker_hi: float
    outliers: np.ndarray
    nonpositive: int  # left out of a log box
    flagged: bool


@dataclass
class BoxResult:
    grade: str
    boxes: list[Box]
    k: float
    log: bool
    kruskal_h: float
    kruskal_p: float
    missing: int


def _box(  # noqa: PLR0913, PLR0917
    name: str, v: np.ndarray, w: np.ndarray, k: float, log: bool, cv_limit: float | None
) -> Box:
    m = float(np.average(v, weights=w))
    sd = math.sqrt(float(np.average((v - m) ** 2, weights=w)))
    cv = sd / m if m else math.nan
    q1, med, q3 = (float(x) for x in weighted_quantiles(v, w, (0.25, 0.5, 0.75)))
    nonpos = 0
    if log:
        keep = v > 0
        nonpos = int((~keep).sum())
        bv, bw = v[keep], w[keep]
        if bv.size == 0:
            raise ExploreError(f"domain {name or '(all)'}: no positive grades for a log box")
        lq1, lq3 = weighted_quantiles(np.log(bv), bw, (0.25, 0.75))
        lo, hi = math.exp(lq1 - k * (lq3 - lq1)), math.exp(lq3 + k * (lq3 - lq1))
        q1, med, q3 = (float(x) for x in weighted_quantiles(bv, bw, (0.25, 0.5, 0.75)))
    else:
        bv = v
        lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    inside = bv[(bv >= lo) & (bv <= hi)]
    out = np.sort(bv[(bv < lo) | (bv > hi)])
    return Box(
        name, int(v.size), float(w.sum()), m, sd, cv, float(v.min()), q1, med, q3, float(v.max()),
        float(inside.min()) if inside.size else q1, float(inside.max()) if inside.size else q3,
        out, nonpos, cv_limit is not None and math.isfinite(cv) and cv > cv_limit,
    )  # fmt: skip


def domain_boxes(  # noqa: PLR0913
    table: Table,
    grade: str,
    *,
    domains: Sequence[str] | None = None,
    k: float = 1.5,
    log: bool = False,
    cv_limit: float | None = None,
) -> BoxResult:
    if k < 0:
        raise ExploreError("whisker factor must not be negative")
    name = next((n for n in table.names if n == grade or n.lower() == grade.lower()), None)
    if name is None:
        raise ExploreError(f"column {grade!r} was not read")
    v = table.values[name]
    ok = np.isfinite(v)
    wanted = list(domains) if domains else sorted({str(d) for d in table.domains[ok]})
    boxes: list[Box] = []
    for d in wanted:
        sel = ok & (table.domains == d)
        if sel.any():
            boxes.append(_box(d, v[sel], table.weights[sel], k, log, cv_limit))
    if not boxes:
        raise ExploreError("no grades in the chosen domains")
    groups = [v[ok & (table.domains == b.domain)] for b in boxes]
    h = p = math.nan
    if len(groups) > 1 and all(g.size > 0 for g in groups):
        try:
            res = stats.kruskal(*groups)
            h, p = float(res.statistic), float(res.pvalue)
        except ValueError:  # all values identical
            pass
    return BoxResult(name, boxes, k, log, h, p, int((~ok).sum()))


def _f(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}g}" if math.isfinite(x) else "-"


def box_report(table: Table, res: BoxResult) -> list[str]:
    lines = [
        f"rows: {table.rows_total}, bad from/to {table.bad_length}, missing {res.grade} "
        f"{res.missing}; {'length weighted' if table.weighted else 'unweighted'}",
        f"box: whiskers at {res.k:g} x IQR{' on log grade' if res.log else ''}",
        "",
        f"  {'domain':>10} {'n':>6} {'length':>9} {'mean':>9} {'SD':>9} {'CV':>6} {'min':>9} "
        f"{'Q1':>9} {'median':>9} {'Q3':>9} {'max':>9} {'out':>5}",
    ]
    for b in res.boxes:
        lines.append(
            f"  {b.domain or '(all)':>10} {b.n:6d} {b.length:9.4g} {_f(b.mean):>9} {_f(b.sd):>9} "
            f"{_f(b.cv, 3):>6} {_f(b.minimum):>9} {_f(b.q1):>9} {_f(b.median):>9} "
            f"{_f(b.q3):>9} {_f(b.maximum):>9} {b.outliers.size:5d}"
            + (" ! CV over limit" if b.flagged else "")
            + (f" ({b.nonpositive} <= 0 left out of the log box)" if b.nonpositive else "")
        )
    if math.isfinite(res.kruskal_p):
        lines += ["", f"Kruskal-Wallis: H = {res.kruskal_h:.4g}, p = {res.kruskal_p:.3g}"]
    return lines


def write_boxes(res: BoxResult, path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["domain", "n", "length", "mean", "sd", "cv", "min", "q1", "median", "q3",
                    "max", "whisker_lo", "whisker_hi", "outliers", "cv_flag"])  # fmt: skip
        for b in res.boxes:
            w.writerow([b.domain, b.n, f"{b.length:.6g}", *(f"{x:.6g}" for x in (
                b.mean, b.sd, b.cv, b.minimum, b.q1, b.median, b.q3, b.maximum,
                b.whisker_lo, b.whisker_hi)), b.outliers.size, int(b.flagged)])  # fmt: skip


def plot_boxes(res: BoxResult, path: str | Path) -> None:
    import matplotlib  # noqa: PLC0415 - heavy import

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure  # noqa: PLC0415

    fig = Figure(figsize=(max(5.0, 1.2 * len(res.boxes) + 2), 6))
    ax = fig.add_subplot(1, 1, 1)
    stats_ = [
        {"label": b.domain or "(all)", "whislo": b.whisker_lo, "q1": b.q1, "med": b.median,
         "q3": b.q3, "whishi": b.whisker_hi, "fliers": b.outliers, "mean": b.mean}
        for b in res.boxes
    ]  # fmt: skip
    ax.bxp(stats_, showmeans=True, meanprops={"marker": "D", "markersize": 5})
    if res.log:
        ax.set_yscale("log")
    for i, b in enumerate(res.boxes, 1):
        ax.text(i, ax.get_ylim()[0], f"n={b.n}\nCV={_f(b.cv, 2)}", ha="center", va="bottom",
                fontsize=7, color="r" if b.flagged else "k")  # fmt: skip
    ax.set_ylabel(res.grade)
    ax.set_title(f"{res.grade} by domain (whiskers {res.k:g} IQR, diamond = mean)", fontsize=9)
    ax.grid(True, axis="y", which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(path), dpi=110)
