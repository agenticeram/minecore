"""Top cut (grade capping) selection (catalogue JK18).

Extends ``estimation.statistics.top_cut_effect`` with the tools used to pick
a cap, for one grade column of a CSV (raw assays or composites), optionally
one domain only and length weighted when from/to are given:

- Decile analysis (Parrish 1997): samples sorted by grade, split into ten
  groups of equal count (equal length when weighted); per group n, range,
  mean and share of the metal (sum grade x length). The top decile is split
  again into percentiles 90-91 ... 99-100. Parrish's indications are user
  thresholds: top decile share of metal above t1, top decile metal over the
  ninth decile metal above t2, top percentile share above t3. Parrish's own
  values (40 %, 2.3x, 10 %) are references, not defaults.
- Cumulative CV: coefficient of variation after capping at each of the
  highest distinct values, so the cap where the CV stops falling quickly
  can be read.
- Log-probability break: on the upper half of the data, log grade against
  the normal score is fitted with two straight lines; the break that
  minimises the total squared error, with a steeper upper line, is a
  candidate cap (the start of a separate high-grade population). No break
  is reported when one line fits within 10 %.
- Cap table for user percentiles and user caps: samples capped, mean before
  and after, metal removed, CV after.
- Apply: write the rows with a capped column ``<grade>_cap``.

Metal at risk (Parker 1991 simulation) and distance-limited high-yield
restriction are not here; see KNOWN_LIMITATIONS.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.stats import norm

from minecore.contact import ContactError, Interval, _col, _read, _value
from minecore.qaqc import QaqcError, parse_value


class TopCutError(ContactError):
    pass


@dataclass
class Data:
    values: np.ndarray
    weights: np.ndarray
    weighted: bool
    rows_total: int
    missing: int


def read_values(  # noqa: PLR0913
    path: str | Path,
    grade: str,
    *,
    domain_col: str | None = None,
    domain: str | None = None,
    frm: str | None = None,
    to: str | None = None,
    weighted: bool = True,
) -> Data:
    """Grade values (and lengths) from a CSV; length weights when from/to exist."""
    head, rows = _read(path)
    ig = _col(head, grade, grade, path)
    idom = _col(head, domain_col, "domain", path) if domain_col else None
    i0 = i1 = None
    if weighted:
        try:
            i0 = _col(head, frm, "from", path)
            i1 = _col(head, to, "to", path)
        except ContactError:
            if frm or to:
                raise
    vals: list[float] = []
    wts: list[float] = []
    total = missing = 0
    for r in rows:
        if domain is not None and idom is not None and r[idom].strip() != domain:
            continue
        total += 1
        v = _value(r[ig]) if ig < len(r) else math.nan
        if not math.isfinite(v):
            missing += 1
            continue
        w = 1.0
        if i0 is not None and i1 is not None:
            try:
                w = parse_value(r[i1]) - parse_value(r[i0])
            except (IndexError, QaqcError):
                w = math.nan
            if not w > 0:
                missing += 1  # unreadable or zero-length interval
                continue
        vals.append(v)
        wts.append(w)
    if not vals:
        raise TopCutError("no grade values (check the grade column and the domain)")
    return Data(np.array(vals), np.array(wts), i0 is not None, total, missing)


def from_intervals(rows: Sequence[Interval], domain: str | None = None) -> Data:
    sel = [r for r in rows if domain is None or r.domain == domain]
    ok = [r for r in sel if math.isfinite(r.value)]
    if not ok:
        raise TopCutError("no grade values")
    return Data(np.array([r.value for r in ok]), np.array([r.length for r in ok]), True,
                len(sel), len(sel) - len(ok))  # fmt: skip


@dataclass
class Group:
    label: str
    n: int
    lo: float
    hi: float
    mean: float
    metal_share: float  # fraction of total metal


@dataclass
class CapRow:
    cap: float
    label: str
    capped: int
    capped_share: float  # fraction of samples (weight)
    mean_after: float
    metal_removed: float
    cv_after: float


@dataclass
class Options:
    percentiles: list[float] = field(default_factory=lambda: [95.0, 97.5, 99.0, 99.5, 99.9])
    caps: list[float] = field(default_factory=list)
    decile_share: float | None = None  # t1, fraction
    decile_ratio: float | None = None  # t2
    percentile_share: float | None = None  # t3, fraction
    cv_points: int = 40


@dataclass
class Result:
    n: int
    mean: float
    cv: float
    maximum: float
    deciles: list[Group]
    percentiles: list[Group]
    flags: list[str]
    cv_curve: np.ndarray  # columns cap, cv
    break_value: float
    caps: list[CapRow]


def _wmean_cv(v: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    m = float(np.average(v, weights=w))
    sd = math.sqrt(float(np.average((v - m) ** 2, weights=w)))
    return m, sd / m if m else math.nan


def _groups(v: np.ndarray, w: np.ndarray, edges: Sequence[float], labels: list[str]) -> list[Group]:
    """Split sorted v by cumulative weight fractions in edges (0..1)."""
    order = np.argsort(v, kind="stable")
    vs, ws = v[order], w[order]
    cum = np.cumsum(ws) / ws.sum()
    mid = cum - 0.5 * ws / ws.sum()  # position of each sample's centre
    metal = float((v * w).sum())
    out = []
    for i, label in enumerate(labels):
        lo, hi = edges[i], edges[i + 1]
        sel = (mid >= lo) & (mid < hi) if i < len(labels) - 1 else (mid >= lo) & (mid <= hi)
        if not sel.any():
            out.append(Group(label, 0, math.nan, math.nan, math.nan, 0.0))
            continue
        gv, gw = vs[sel], ws[sel]
        out.append(Group(label, int(sel.sum()), float(gv.min()), float(gv.max()),
                         float(np.average(gv, weights=gw)),
                         float((gv * gw).sum() / metal) if metal else math.nan))  # fmt: skip
    return out


def cap_row(v: np.ndarray, w: np.ndarray, cap: float, label: str) -> CapRow:
    after = np.minimum(v, cap)
    m0 = float(np.average(v, weights=w))
    m1, cv1 = _wmean_cv(after, w)
    above = v > cap
    return CapRow(cap, label, int(above.sum()), float(w[above].sum() / w.sum()), m1,
                  1.0 - m1 / m0 if m0 else math.nan, cv1)  # fmt: skip


def log_break(v: np.ndarray) -> float:
    """Candidate cap: break of a two-line fit to log grade vs normal score (upper half)."""
    pos = np.sort(v[v > 0])
    n = pos.size
    if n < 20:
        return math.nan
    z = norm.ppf((np.arange(1, n + 1) - 0.5) / n)
    half = n // 2
    x, y = z[half:], np.log(pos[half:])
    m = x.size
    best, best_k = math.inf, -1
    for k in range(4, m - 3):  # at least 4 points per segment
        sse = 0.0
        slopes = []
        for xs, ys in ((x[:k], y[:k]), (x[k:], y[k:])):
            coef = np.polyfit(xs, ys, 1)
            slopes.append(coef[0])
            sse += float(((np.polyval(coef, xs) - ys) ** 2).sum())
        # a high-grade population steepens the upper segment; a flattening is
        # only the shape of a non-lognormal distribution
        if slopes[1] > slopes[0] and sse < best:
            best, best_k = sse, k
    if best_k < 0:
        return math.nan
    # a single straight line fits as well (within 10 %): no separate population
    coef = np.polyfit(x, y, 1)
    one = float(((np.polyval(coef, x) - y) ** 2).sum())
    if one <= 1.1 * best:
        return math.nan
    return float(pos[half + best_k])


def analyse(data: Data, opt: Options) -> Result:
    v, w = data.values, data.weights
    mean, cv = _wmean_cv(v, w)
    deciles = _groups(
        v, w, [i / 10 for i in range(11)], [f"{10 * i}-{10 * i + 10}" for i in range(10)]
    )
    pct = _groups(
        v, w, [0.9 + i / 100 for i in range(11)], [f"{90 + i}-{91 + i}" for i in range(10)]
    )
    flags: list[str] = []
    top, ninth = deciles[9].metal_share, deciles[8].metal_share
    if opt.decile_share is not None and top > opt.decile_share:
        flags.append(f"top decile holds {100 * top:.1f}% of metal (> {100 * opt.decile_share:g}%)")
    if opt.decile_ratio is not None and ninth > 0 and top / ninth > opt.decile_ratio:
        flags.append(
            f"top decile metal is {top / ninth:.2f}x the 80-90 decile (> {opt.decile_ratio:g}x)"
        )
    if opt.percentile_share is not None and pct[9].metal_share > opt.percentile_share:
        flags.append(f"top percentile holds {100 * pct[9].metal_share:.1f}% of metal "
                     f"(> {100 * opt.percentile_share:g}%)")  # fmt: skip
    distinct = np.unique(v)[::-1][: opt.cv_points]
    curve = np.array([(c, cap_row(v, w, float(c), "").cv_after) for c in distinct])
    brk = log_break(v)
    caps = [cap_row(v, w, float(np.percentile(v, p)), f"P{p:g}") for p in opt.percentiles]
    if math.isfinite(brk):
        caps.append(cap_row(v, w, brk, "break"))
    caps += [cap_row(v, w, c, "user") for c in opt.caps]
    caps.sort(key=lambda c: c.cap)
    return Result(int(v.size), mean, cv, float(v.max()), deciles, pct, flags, curve, brk, caps)


def _f(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}g}" if math.isfinite(x) else "-"


def report_lines(data: Data, res: Result) -> list[str]:
    lines = [
        f"samples: {data.rows_total}, with grade {res.n}, missing or bad {data.missing}; "
        f"{'length weighted' if data.weighted else 'unweighted'}",
        f"mean {_f(res.mean)}, CV {_f(res.cv, 3)}, max {_f(res.maximum)}",
        "",
        "decile analysis (share of metal)",
        f"  {'group':>8} {'n':>6} {'min':>10} {'max':>10} {'mean':>10} {'metal %':>8}",
    ]
    for g in (*res.deciles[:9], *res.percentiles):
        lines.append(f"  {g.label:>8} {g.n:6d} {_f(g.lo):>10} {_f(g.hi):>10} {_f(g.mean):>10} "
                     f"{100 * g.metal_share:8.2f}")  # fmt: skip
    lines.append(f"  top decile {100 * res.deciles[9].metal_share:.2f}% of metal")
    lines.extend(f"  ! {f}" for f in res.flags)
    lines.append("")
    lines.append(f"log-probability break (candidate cap): {_f(res.break_value)}")
    lines.append("")
    lines.append(f"  {'cap':>10} {'source':>7} {'capped':>7} {'%':>6} {'mean':>10} "
                 f"{'metal -%':>8} {'CV':>6}")  # fmt: skip
    for c in res.caps:
        lines.append(f"  {_f(c.cap):>10} {c.label:>7} {c.capped:7d} {100 * c.capped_share:6.2f} "
                     f"{_f(c.mean_after):>10} {100 * c.metal_removed:8.2f} {_f(c.cv_after, 3):>6}")  # fmt: skip  # noqa: E501
    return lines


def write_table(res: Result, path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["table", "label", "n", "min", "max", "mean", "metal_share"])
        for name, groups in (("decile", res.deciles), ("percentile", res.percentiles)):
            for g in groups:
                w.writerow([name, g.label, g.n, _f(g.lo, 6), _f(g.hi, 6), _f(g.mean, 6),
                            f"{g.metal_share:.6f}"])  # fmt: skip
        w.writerow([])
        w.writerow(["cap", "source", "capped", "capped_share", "mean_after", "metal_removed", "cv"])
        for c in res.caps:
            w.writerow([f"{c.cap:.6g}", c.label, c.capped, f"{c.capped_share:.6f}",
                        f"{c.mean_after:.6g}", f"{c.metal_removed:.6f}", f"{c.cv_after:.6g}"])  # fmt: skip  # noqa: E501


def apply_cap(path: str | Path, grade: str, cap: float, out: str | Path) -> int:
    """Copy the CSV with a ``<grade>_cap`` column; returns the number of capped rows."""
    head, rows = _read(path)
    ig = _col(head, grade, grade, path)
    name = f"{head[ig]}_cap"
    capped = 0
    with Path(path).open(encoding="utf-8-sig") as f:
        first = f.readline()
    delim = ";" if first.count(";") > first.count(",") else ","
    with Path(out).open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f, delimiter=delim)
        wr.writerow([*head, name])
        for r in rows:
            v = _value(r[ig]) if ig < len(r) else math.nan
            if math.isfinite(v) and v > cap:
                capped += 1
            text = f"{min(v, cap):.6g}" if math.isfinite(v) else ""
            wr.writerow([*r, text.replace(".", ",") if delim == ";" else text])
    return capped


def plot(data: Data, res: Result, path: str | Path, grade: str = "grade") -> None:
    import matplotlib  # noqa: PLC0415 - heavy import

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure  # noqa: PLC0415

    fig = Figure(figsize=(8, 11))
    ax = fig.add_subplot(3, 1, 1)
    pos = np.sort(data.values[data.values > 0])
    if pos.size:
        z = norm.ppf((np.arange(1, pos.size + 1) - 0.5) / pos.size)
        ax.semilogy(z, pos, ".", ms=3)
        for c in res.caps:
            ax.axhline(c.cap, lw=0.8, ls="--", color="r" if c.label == "break" else "grey")
            ax.text(z[0], c.cap, f" {c.label} {c.cap:.3g}", fontsize=7, va="bottom")
    ax.set_xlabel("normal score")
    ax.set_ylabel(grade)
    ax.set_title("log-probability plot with candidate caps", fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    ax = fig.add_subplot(3, 1, 2)
    groups = [*res.deciles[:9], *res.percentiles]
    ax.bar(range(len(groups)), [100 * g.metal_share for g in groups],
           color=["C0"] * 9 + ["C3"] * len(res.percentiles))  # fmt: skip
    ax.set_xticks(range(len(groups)), [g.label for g in groups], rotation=60, fontsize=7)
    ax.set_ylabel("% of metal")
    ax.set_title("decile analysis (top decile split into percentiles)", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    ax = fig.add_subplot(3, 1, 3)
    if res.cv_curve.size:
        ax.plot(res.cv_curve[:, 0], res.cv_curve[:, 1], "o-", ms=3)
        ax.set_xscale("log")
    ax.set_xlabel(f"cap ({grade})")
    ax.set_ylabel("CV after capping")
    ax.set_title("cumulative CV", fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(path), dpi=110)
