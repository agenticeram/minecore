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

Correlation and regression:

- Pearson r, length weighted, on the rows where both columns have a value
  (pairwise), and Spearman rho on ranks (unweighted), as matrices for any
  number of columns, optionally of one domain and on log values (rows with
  a value <= 0 are dropped from that pair and counted).
- Regression of the second column on the first: weighted ordinary least
  squares with the slope standard error, and the reduced major axis
  (slope sign(r) s_y/s_x), which treats both variables as measured with
  error, as for two elements of the same sample.

QQ and PP plots: two distributions, two domains of one file or one column
of two files (two campaigns, two labs, composites against block
estimates). Weighted Hazen quantiles at user probabilities (default
P1-P99) give the QQ plot; the weighted cumulative distributions at the
pooled values give the PP plot and the two-sample Kolmogorov-Smirnov
distance D = max |F_A - F_B|; its p value (scipy) is for unweighted samples.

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


def weighted_quantiles(
    v: np.ndarray, w: np.ndarray, probs: Sequence[float] | np.ndarray
) -> np.ndarray:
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


# --- correlation and regression -------------------------------------------


@dataclass
class Fit:
    """Regression of y on x: weighted OLS and reduced major axis (RMA)."""

    n: int
    r: float
    r2: float
    slope: float
    intercept: float
    slope_se: float
    rma_slope: float
    rma_intercept: float


@dataclass
class CorrResult:
    names: list[str]
    pearson: np.ndarray  # weighted, pairwise complete rows
    spearman: np.ndarray  # unweighted ranks
    pairs: np.ndarray  # rows used for each entry
    log: bool
    nonpositive: int  # rows dropped from the log transform
    fit: Fit | None  # first column (x) against the second (y)
    x: np.ndarray
    y: np.ndarray


def weighted_fit(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> Fit:
    if x.size < 3:
        raise ExploreError("regression needs at least 3 pairs")
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    sxx = float(np.sum(w * (x - mx) ** 2))
    syy = float(np.sum(w * (y - my) ** 2))
    sxy = float(np.sum(w * (x - mx) * (y - my)))
    if sxx == 0:
        raise ExploreError("x has no spread")
    slope = sxy / sxx
    icpt = float(my - slope * mx)
    r = sxy / math.sqrt(sxx * syy) if syy > 0 else math.nan
    # residual variance with n - 2 degrees of freedom, weights normalised to n
    wn = w * x.size / w.sum()
    res = y - (icpt + slope * x)
    s2 = float(np.sum(wn * res**2)) / (x.size - 2)
    se = math.sqrt(s2 / float(np.sum(wn * (x - mx) ** 2)))
    rma = math.copysign(math.sqrt(syy / sxx), sxy) if sxy else math.nan
    return Fit(int(x.size), r, r * r, slope, icpt, se, rma, float(my - rma * mx))


def correlation(
    table: Table,
    columns: Sequence[str] | None = None,
    *,
    domain: str | None = None,
    log: bool = False,
) -> CorrResult:
    names = list(columns) if columns else table.names
    if len(names) < 2:
        raise ExploreError("correlation needs at least two columns")
    sel = np.ones(table.weights.size, dtype=bool)
    if domain is not None:
        sel &= table.domains == domain
    w = table.weights[sel]
    cols = []
    for n in names:
        key = next((k for k in table.names if k.lower() == n.lower()), None)
        if key is None:
            raise ExploreError(f"column {n!r} was not read")
        cols.append(table.values[key][sel].astype(float))
    data = np.vstack(cols)
    nonpos = 0
    if log:
        bad = np.isfinite(data) & (data <= 0)
        nonpos = int(bad.any(axis=0).sum())
        data = np.where(data > 0, np.log(np.where(data > 0, data, 1.0)), np.nan)
    m = len(names)
    pear = np.full((m, m), math.nan)
    spear = np.full((m, m), math.nan)
    pairs = np.zeros((m, m), dtype=int)
    for i in range(m):
        for j in range(m):
            ok = np.isfinite(data[i]) & np.isfinite(data[j])
            pairs[i, j] = int(ok.sum())
            if ok.sum() < 3:
                continue
            a, b, ww = data[i][ok], data[j][ok], w[ok]
            ma, mb = np.average(a, weights=ww), np.average(b, weights=ww)
            den = math.sqrt(float(np.sum(ww * (a - ma) ** 2) * np.sum(ww * (b - mb) ** 2)))
            if den > 0:
                pear[i, j] = float(np.sum(ww * (a - ma) * (b - mb))) / den
                spear[i, j] = float(stats.spearmanr(a, b).statistic)
    ok = np.isfinite(data[0]) & np.isfinite(data[1])
    fit = weighted_fit(data[0][ok], data[1][ok], w[ok]) if ok.sum() >= 3 else None
    return CorrResult(
        [next(k for k in table.names if k.lower() == n.lower()) for n in names],
        pear, spear, pairs, log, nonpos, fit, data[0][ok], data[1][ok],
    )  # fmt: skip


def corr_report(table: Table, res: CorrResult, domain: str | None = None) -> list[str]:
    width = max(8, *(len(n) for n in res.names))
    lines = [
        f"rows: {table.rows_total}, bad from/to {table.bad_length}"
        + (f", domain {domain}" if domain else "")
        + f"; {'length weighted' if table.weighted else 'unweighted'}"
        + (
            f"; log values, {res.nonpositive} rows with a value <= 0 dropped there"
            if res.log
            else ""
        ),
    ]
    for title, mat in (("Pearson r (weighted)", res.pearson), ("Spearman rho", res.spearman)):
        lines += ["", title, " " * (width + 2) + "".join(f"{n:>{width + 1}}" for n in res.names)]
        for i, n in enumerate(res.names):
            lines.append(f"  {n:>{width}}" + "".join(f"{_f(x, 3):>{width + 1}}" for x in mat[i]))
    if res.fit:
        f = res.fit
        x, y = res.names[0], res.names[1]
        if res.log:
            x, y = f"ln {x}", f"ln {y}"
        lines += [
            "",
            f"regression {y} on {x} ({f.n} pairs): r = {_f(f.r, 4)}, R2 = {_f(f.r2, 4)}",
            f"  OLS: {y} = {_f(f.intercept, 6)} + {_f(f.slope, 6)} x {x} (SE slope {_f(f.slope_se, 3)})",  # noqa: E501
            f"  RMA: {y} = {_f(f.rma_intercept, 6)} + {_f(f.rma_slope, 6)} x {x}",
        ]
    return lines


def write_corr(res: CorrResult, path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["x", "y", "pairs", "pearson", "spearman"])
        for i, a in enumerate(res.names):
            for j, b in enumerate(res.names):
                if j > i:
                    w.writerow([a, b, res.pairs[i, j], f"{res.pearson[i, j]:.6g}",
                                f"{res.spearman[i, j]:.6g}"])  # fmt: skip
        if res.fit:
            ft = res.fit
            w.writerow([])
            w.writerow(["fit", "slope", "intercept", "slope_se", "r2"])
            w.writerow(["ols", f"{ft.slope:.8g}", f"{ft.intercept:.8g}", f"{ft.slope_se:.6g}",
                        f"{ft.r2:.6g}"])  # fmt: skip
            w.writerow(["rma", f"{ft.rma_slope:.8g}", f"{ft.rma_intercept:.8g}", "", ""])


def plot_corr(res: CorrResult, path: str | Path) -> None:
    import matplotlib  # noqa: PLC0415 - heavy import

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure  # noqa: PLC0415

    fig = Figure(figsize=(8, 11))
    ax = fig.add_subplot(2, 1, 1)
    xl, yl = res.names[0], res.names[1]
    if res.log:
        xl, yl = f"ln {xl}", f"ln {yl}"
    ax.plot(res.x, res.y, ".", ms=3, alpha=0.6)
    if res.fit and res.x.size:
        xs = np.array([res.x.min(), res.x.max()])
        ax.plot(xs, res.fit.intercept + res.fit.slope * xs, "r-", lw=1, label="OLS")
        ax.plot(xs, res.fit.rma_intercept + res.fit.rma_slope * xs, "g--", lw=1, label="RMA")
        ax.legend(fontsize=8)
        ax.set_title(f"{yl} vs {xl}: r = {_f(res.fit.r, 3)}, n = {res.fit.n}", fontsize=9)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.grid(True, alpha=0.3)
    ax = fig.add_subplot(2, 1, 2)
    im = ax.imshow(res.pearson, vmin=-1, vmax=1, cmap="RdBu_r")
    m = len(res.names)
    ax.set_xticks(range(m), res.names, rotation=45, fontsize=8)
    ax.set_yticks(range(m), res.names, fontsize=8)
    for i in range(m):
        for j in range(m):
            ax.text(j, i, _f(res.pearson[i, j], 2), ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Pearson correlation matrix", fontsize=9)
    fig.tight_layout()
    fig.savefig(str(path), dpi=110)


# --- QQ and PP comparison of two distributions ----------------------------


@dataclass
class QQResult:
    label_a: str
    label_b: str
    n_a: int
    n_b: int
    mean_a: float
    mean_b: float
    probs: np.ndarray
    qa: np.ndarray  # quantiles of A at probs
    qb: np.ndarray
    pp_a: np.ndarray  # weighted ECDF of A and B at the pooled values
    pp_b: np.ndarray
    ks_d: float  # max |F_A - F_B|, weighted
    ks_p: float  # two-sample KS p value, unweighted
    log: bool


def weighted_ecdf(v: np.ndarray, w: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Share of the weight with a value <= each point of ``at``."""
    order = np.argsort(v, kind="stable")
    vs, cum = v[order], np.cumsum(w[order])
    idx = np.searchsorted(vs, at, side="right")
    return np.asarray(np.where(idx > 0, cum[np.maximum(idx - 1, 0)], 0.0) / cum[-1], dtype=float)


def qq_pp(  # noqa: PLR0913
    a: np.ndarray,
    wa: np.ndarray,
    b: np.ndarray,
    wb: np.ndarray,
    *,
    labels: tuple[str, str] = ("A", "B"),
    probs: Sequence[float] | None = None,
    log: bool = False,
) -> QQResult:
    oka, okb = np.isfinite(a), np.isfinite(b)
    a, wa, b, wb = a[oka], wa[oka], b[okb], wb[okb]
    if a.size < 2 or b.size < 2:
        raise ExploreError("each data set needs at least two values")
    p = np.asarray(probs if probs is not None else np.arange(1, 100) / 100, dtype=float)
    if p.size == 0 or p.min() <= 0 or p.max() >= 1:
        raise ExploreError("probabilities must lie strictly between 0 and 1")
    pooled = np.unique(np.concatenate([a, b]))
    fa, fb = weighted_ecdf(a, wa, pooled), weighted_ecdf(b, wb, pooled)
    return QQResult(
        labels[0], labels[1], int(a.size), int(b.size),
        float(np.average(a, weights=wa)), float(np.average(b, weights=wb)), p,
        weighted_quantiles(a, wa, p), weighted_quantiles(b, wb, p), fa, fb,
        float(np.max(np.abs(fa - fb))), float(stats.ks_2samp(a, b).pvalue), log,
    )  # fmt: skip


def qq_report(res: QQResult) -> list[str]:
    a, b = res.label_a, res.label_b
    lines = [
        f"{a}: n {res.n_a}, mean {_f(res.mean_a)}; {b}: n {res.n_b}, mean {_f(res.mean_b)}; "
        f"mean {b}/{a} {_f(res.mean_b / res.mean_a if res.mean_a else math.nan, 4)}",
        f"two-sample Kolmogorov-Smirnov: D = {res.ks_d:.4f} (weighted), "
        f"p = {res.ks_p:.3g} (unweighted)",
        "",
        f"  {'P %':>6} {a:>12} {b:>12} {'diff %':>8}",
    ]
    for p, qa, qb in zip(res.probs, res.qa, res.qb, strict=True):
        if round(100 * p, 6) in {5, 10, 25, 50, 75, 90, 95, 99} or len(res.probs) <= 20:
            d = 100 * (qb - qa) / qa if qa else math.nan
            lines.append(f"  {100 * p:6.4g} {_f(qa):>12} {_f(qb):>12} {_f(d, 3):>8}")
    return lines


def write_qq(res: QQResult, path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["prob", f"q_{res.label_a}", f"q_{res.label_b}"])
        for p, qa, qb in zip(res.probs, res.qa, res.qb, strict=True):
            w.writerow([f"{p:.6g}", f"{qa:.6g}", f"{qb:.6g}"])


def plot_qq(res: QQResult, path: str | Path, grade: str = "grade") -> None:
    import matplotlib  # noqa: PLC0415 - heavy import

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure  # noqa: PLC0415

    fig = Figure(figsize=(8, 11))
    ax = fig.add_subplot(2, 1, 1)
    ax.plot(res.qa, res.qb, "o", ms=3)
    both = np.concatenate([res.qa, res.qb])
    lo, hi = float(both.min()), float(both.max())
    if res.log and lo > 0:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8, label="1:1")
    ax.set_xlabel(f"{grade} quantiles, {res.label_a}")
    ax.set_ylabel(f"{grade} quantiles, {res.label_b}")
    ax.set_title(f"QQ plot (P{100 * res.probs[0]:g}-P{100 * res.probs[-1]:g})", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    ax = fig.add_subplot(2, 1, 2)
    ax.plot(res.pp_a, res.pp_b, "-", lw=1.2)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel(f"cumulative probability, {res.label_a}")
    ax.set_ylabel(f"cumulative probability, {res.label_b}")
    ax.set_title(f"PP plot, KS D = {res.ks_d:.3f}", fontsize=9)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(path), dpi=110)
