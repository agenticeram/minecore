"""Paired assay QA/QC: duplicate precision and umpire laboratory bias
(catalogue JK12, JK13).

Input is one CSV with one row per pair: an optional ``sample`` id, the two
grade columns the user names (original and duplicate, or primary and umpire
laboratory) and an optional group column (duplicate type such as field,
coarse reject, pulp; or batch). ``<x`` is read as ``x``; decimal commas are
accepted. Pairs whose mean is below a user minimum (e.g. 10 x detection
limit) are left out of every statistic and counted.

Duplicates (JK12), per group:

- HARD_i = 100 |a - b| / (a + b) (half absolute relative difference),
  HRD_i = 100 (b - a) / (a + b); median HARD and the share of pairs with HARD
  at or under the user limit, compared with the user's pass share.
- CV_i = sqrt(2) |a - b| / (a + b); average CV = sqrt(mean CV_i^2)
  (root mean square, Stanley and Lawie 2007).
- Thompson-Howarth (1978): pairs sorted by mean, cut into groups of the user
  size (an incomplete last group is dropped); median mean and median |d| per
  group; least squares median|d| = a + b c. With d ~ N(0, 2 sigma^2) the median
  of |d| is 0.6745 sqrt(2) sigma, so sigma_c = (a + b c) / (0.6745 sqrt 2):
  sigma0 and the relative slope k; precision P_c = 200 sigma_c / c in %.
- Reduced major axis (RMA) line of duplicate on original and Pearson r.

Umpire (JK13), per group: mean difference (umpire - primary) with a two-sided
paired Student-t confidence interval at the user level and its p value; the
relative bias 100 mean(d) / mean(primary); RMA slope and intercept with
standard errors (Sokal and Rohlf; Smith 2009) and t intervals, flagged when
the slope interval excludes 1 or the intercept interval excludes 0; QQ plot
of the sorted values.

Limits, the pass share and the confidence level are user inputs.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import stats

from minecore.qaqc import QaqcError, parse_value

TH_FACTOR = 0.6744897501960817 * math.sqrt(2.0)  # median |d| / sigma


@dataclass
class Pair:
    sample: str
    group: str
    a: float
    b: float


@dataclass
class ThompsonHowarth:
    groups: int
    group_size: int
    medians_mean: list[float]
    medians_absdiff: list[float]
    sigma0: float
    k: float

    def sigma(self, c: float) -> float:
        return self.sigma0 + self.k * c

    def precision_pct(self, c: float) -> float:
        return 200.0 * self.sigma(c) / c


@dataclass
class Rma:
    slope: float
    intercept: float
    se_slope: float
    se_intercept: float
    slope_ci: tuple[float, float]
    intercept_ci: tuple[float, float]


@dataclass
class GroupStats:
    group: str
    n_total: int
    n: int  # pairs used (mean >= minimum)
    mean_a: float
    mean_b: float
    rel_bias_pct: float  # 100 (mean b / mean a - 1)
    r: float
    rma: Rma | None
    hard: np.ndarray = field(repr=False)
    hrd: np.ndarray = field(repr=False)
    median_hard: float = float("nan")
    pct_within: float = float("nan")
    passed: bool | None = None
    cv_rms_pct: float = float("nan")
    th: ThompsonHowarth | None = None
    mean_diff: float = float("nan")
    sd_diff: float = float("nan")
    diff_ci: tuple[float, float] = (float("nan"), float("nan"))
    t_stat: float = float("nan")
    p_value: float = float("nan")
    a: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)
    b: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)


@dataclass
class Options:
    hard_limit: float | None = None  # %
    pass_pct: float | None = None  # % of pairs that must be within the limit
    min_mean: float = 0.0
    th_group: int = 11
    precision_at: Sequence[float] = ()
    confidence: float = 0.95


def read_pairs(path: str | Path, col_a: str, col_b: str, group: str | None = None) -> list[Pair]:
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        text = f.read()
    head = text[:4096]
    delim = ";" if head.count(";") > head.count(",") else ","
    reader = csv.DictReader(text.splitlines(), delimiter=delim)
    if reader.fieldnames is None:
        raise QaqcError(f"{path}: empty file")
    names = {n.strip().lower(): n for n in reader.fieldnames}
    for need in (col_a, col_b) + ((group,) if group else ()):
        if need.lower() not in names:
            raise QaqcError(f"missing column: {need}")
    out: list[Pair] = []
    for i, r in enumerate(reader, 1):
        ra = (r[names[col_a.lower()]] or "").strip()
        rb = (r[names[col_b.lower()]] or "").strip()
        if not ra or not rb:
            continue
        sid = (r[names["sample"]] or "").strip() if "sample" in names else ""
        g = (r[names[group.lower()]] or "").strip() if group else ""
        out.append(Pair(sid or str(i), g or "all", parse_value(ra), parse_value(rb)))
    if not out:
        raise QaqcError(f"{path}: no complete pairs")
    return out


def rma(a: np.ndarray, b: np.ndarray, confidence: float = 0.95) -> Rma | None:
    """Reduced major axis of b on a with standard errors (Smith 2009)."""
    n = len(a)
    if n < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    sx, sy = float(a.std(ddof=1)), float(b.std(ddof=1))
    r = float(np.corrcoef(a, b)[0, 1])
    slope = math.copysign(sy / sx, r)
    xm, ym = float(a.mean()), float(b.mean())
    intercept = ym - slope * xm
    se_b = abs(slope) * math.sqrt((1 - r * r) / n)
    se_a = math.sqrt(sy * sy / n * (1 - r) * (2 + xm * xm / (sx * sx) * (1 + r)))
    t = float(stats.t.ppf(0.5 + confidence / 2, n - 2))
    return Rma(
        slope, intercept, se_b, se_a,
        (slope - t * se_b, slope + t * se_b), (intercept - t * se_a, intercept + t * se_a),
    )  # fmt: skip


def thompson_howarth(a: np.ndarray, b: np.ndarray, size: int) -> ThompsonHowarth | None:
    if size < 3:
        raise QaqcError("Thompson-Howarth group size must be at least 3")
    m = (a + b) / 2
    d = np.abs(a - b)
    order = np.argsort(m, kind="stable")
    k = len(m) // size
    if k < 2:
        return None
    mm, md = [], []
    for g in range(k):
        idx = order[g * size : (g + 1) * size]
        mm.append(float(np.median(m[idx])))
        md.append(float(np.median(d[idx])))
    slope, icpt = np.polyfit(mm, md, 1)
    return ThompsonHowarth(k, size, mm, md, float(icpt) / TH_FACTOR, float(slope) / TH_FACTOR)


def _group(name: str, pairs: list[Pair], opt: Options) -> GroupStats:
    a_all = np.array([p.a for p in pairs])
    b_all = np.array([p.b for p in pairs])
    keep = (a_all + b_all) / 2 >= opt.min_mean
    a, b = a_all[keep], b_all[keep]
    n = len(a)
    s = a + b
    with np.errstate(divide="ignore", invalid="ignore"):
        hard = np.where(s > 0, 100 * np.abs(a - b) / s, 0.0)
        hrd = np.where(s > 0, 100 * (b - a) / s, 0.0)
    ma = float(a.mean()) if n else float("nan")
    mb = float(b.mean()) if n else float("nan")
    r = float(np.corrcoef(a, b)[0, 1]) if n > 2 and np.ptp(a) > 0 and np.ptp(b) > 0 else math.nan
    g = GroupStats(
        name, len(pairs), n, ma, mb, (mb / ma - 1) * 100 if ma else math.nan, r,
        rma(a, b, opt.confidence), hard, hrd, a=a, b=b,
    )  # fmt: skip
    if n == 0:
        return g
    g.median_hard = float(np.median(hard))
    cv = hard / 100 * math.sqrt(2)
    g.cv_rms_pct = float(np.sqrt(np.mean(cv * cv)) * 100)
    if opt.hard_limit is not None:
        g.pct_within = float(np.mean(hard <= opt.hard_limit) * 100)
        if opt.pass_pct is not None:
            g.passed = g.pct_within >= opt.pass_pct
    g.th = thompson_howarth(a, b, opt.th_group)
    d = b - a
    g.mean_diff = float(d.mean())
    if n > 1:
        g.sd_diff = float(d.std(ddof=1))
        se = g.sd_diff / math.sqrt(n)
        t = float(stats.t.ppf(0.5 + opt.confidence / 2, n - 1))
        g.diff_ci = (g.mean_diff - t * se, g.mean_diff + t * se)
        if se > 0:
            g.t_stat = g.mean_diff / se
            g.p_value = float(2 * stats.t.sf(abs(g.t_stat), n - 1))
    return g


def analyse(pairs: list[Pair], opt: Options) -> list[GroupStats]:
    if not 0 < opt.confidence < 1:
        raise QaqcError("confidence must be between 0 and 1")
    groups = sorted({p.group for p in pairs})
    out = [_group(g, [p for p in pairs if p.group == g], opt) for g in groups]
    if len(groups) > 1:
        out.append(_group("all", pairs, opt))
    return out


def _f(x: float, spec: str = ".4g") -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, spec)


def report_lines(res: list[GroupStats], opt: Options, mode: str) -> list[str]:  # noqa: PLR0912
    out: list[str] = []
    for g in res:
        out.append(f"[{g.group}] {g.n} pairs used of {g.n_total}"
                   + (f" (mean >= {opt.min_mean:g})" if opt.min_mean else ""))  # fmt: skip
        if g.n == 0:
            continue
        lab = ("original", "duplicate") if mode == "duplicate" else ("primary", "umpire")
        out.append(f"  mean {lab[0]} {_f(g.mean_a)}, mean {lab[1]} {_f(g.mean_b)}, "
                   f"relative bias {_f(g.rel_bias_pct, '+.2f')} %, r {_f(g.r, '.4f')}")  # fmt: skip
        if g.rma:
            q = g.rma
            out.append(
                f"  RMA: {lab[1]} = {q.slope:.4f} x {lab[0]} {q.intercept:+.4g}  "
                f"(slope {q.slope_ci[0]:.4f}..{q.slope_ci[1]:.4f}, intercept "
                f"{q.intercept_ci[0]:.4g}..{q.intercept_ci[1]:.4g}, {opt.confidence:.0%})"
            )
        if mode == "duplicate":
            hrd = _f(float(g.hrd.mean()), "+.2f")
            out.append(f"  median HARD {_f(g.median_hard, '.2f')} %, mean HRD {hrd} %, "
                       f"RMS CV {_f(g.cv_rms_pct, '.2f')} %")  # fmt: skip
            if opt.hard_limit is not None:
                verdict = "" if g.passed is None else (" PASS" if g.passed else " FAIL")
                need = f" (required {opt.pass_pct:g} %)" if opt.pass_pct is not None else ""
                out.append(f"  pairs with HARD <= {opt.hard_limit:g} %: "
                           f"{g.pct_within:.1f} %{need}{verdict}")  # fmt: skip
            if g.th:
                out.append(f"  Thompson-Howarth ({g.th.groups} groups of {g.th.group_size}): "
                           f"sigma = {g.th.sigma0:.4g} + {g.th.k:.4f} c")  # fmt: skip
                for c in opt.precision_at:
                    out.append(f"    precision (2 SD) at {c:g}: {g.th.precision_pct(c):.1f} %")
            else:
                out.append(f"  Thompson-Howarth: fewer than {2 * opt.th_group} pairs")
        else:
            out.append(
                f"  mean difference {_f(g.mean_diff)} ({opt.confidence:.0%} CI "
                f"{_f(g.diff_ci[0])}..{_f(g.diff_ci[1])}), t {_f(g.t_stat, '.3f')}, "
                f"p {_f(g.p_value, '.4f')}"
            )
            sig = not (g.diff_ci[0] <= 0 <= g.diff_ci[1]) if g.n > 1 else False
            out.append("  mean bias significant" if sig else "  mean bias not significant")
            if g.rma:
                lo, hi = g.rma.slope_ci
                if not lo <= 1 <= hi:
                    out.append("  RMA slope differs from 1 (proportional bias)")
                lo, hi = g.rma.intercept_ci
                if not lo <= 0 <= hi:
                    out.append("  RMA intercept differs from 0 (constant bias)")
            if opt.hard_limit is not None:
                out.append(f"  pairs with HARD <= {opt.hard_limit:g} %: {g.pct_within:.1f} %")
    return out


def write_csv(pairs: list[Pair], opt: Options, path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample", "group", "a", "b", "mean", "diff", "HARD_pct", "HRD_pct",
                    "used", "within_limit"])  # fmt: skip
        for p in pairs:
            m = (p.a + p.b) / 2
            s = p.a + p.b
            hard = 100 * abs(p.a - p.b) / s if s > 0 else 0.0
            hrd = 100 * (p.b - p.a) / s if s > 0 else 0.0
            used = m >= opt.min_mean
            within = "" if opt.hard_limit is None else ("Y" if hard <= opt.hard_limit else "N")
            w.writerow([p.sample, p.group, f"{p.a:g}", f"{p.b:g}", f"{m:g}", f"{p.b - p.a:g}",
                        f"{hard:.3f}", f"{hrd:.3f}", "Y" if used else "N", within])  # fmt: skip


def plot(res: list[GroupStats], opt: Options, mode: str, path: str | Path) -> None:  # noqa: PLR0915
    import matplotlib  # noqa: PLC0415 - heavy import

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure  # noqa: PLC0415

    rows = [g for g in res if g.n > 0]
    if not rows:
        raise QaqcError("nothing to plot: no pairs used")
    lab = ("original", "duplicate") if mode == "duplicate" else ("primary", "umpire")
    fig = Figure(figsize=(15, 3.6 * len(rows)))
    for i, g in enumerate(rows):
        ax = fig.add_subplot(len(rows), 3, 3 * i + 1)
        ax.plot(g.a, g.b, "o", ms=3, alpha=0.7)
        hi = float(max(g.a.max(), g.b.max()))
        ax.plot([0, hi], [0, hi], "k-", lw=0.8, label="1:1")
        if g.rma:
            ax.plot([0, hi], [g.rma.intercept, g.rma.intercept + g.rma.slope * hi], "r--",
                    lw=0.8, label=f"RMA {g.rma.slope:.3f}")  # fmt: skip
        ax.set_xlabel(lab[0])
        ax.set_ylabel(lab[1])
        ax.set_title(f"{g.group}: n {g.n}, r {_f(g.r, '.3f')}", fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        ax = fig.add_subplot(len(rows), 3, 3 * i + 2)
        if mode == "duplicate":
            h = np.sort(g.hard)
            ax.plot(h, np.arange(1, len(h) + 1) / len(h) * 100, "-", lw=1)
            if opt.hard_limit is not None:
                ax.axvline(opt.hard_limit, color="r", ls="--", lw=0.8)
            if opt.pass_pct is not None:
                ax.axhline(opt.pass_pct, color="r", ls=":", lw=0.8)
            ax.set_xlabel("HARD %")
            ax.set_ylabel("pairs %")
            ax.set_title(f"HARD rank, median {g.median_hard:.2f} %", fontsize=9)
        else:
            sa, sb = np.sort(g.a), np.sort(g.b)
            ax.plot(sa, sb, "o", ms=3)
            ax.plot([0, hi], [0, hi], "k-", lw=0.8)
            ax.set_xlabel(f"{lab[0]} quantile")
            ax.set_ylabel(f"{lab[1]} quantile")
            ax.set_title("QQ plot", fontsize=9)
        ax.grid(True, alpha=0.3)
        ax = fig.add_subplot(len(rows), 3, 3 * i + 3)
        if mode == "duplicate" and g.th:
            ax.plot(g.th.medians_mean, g.th.medians_absdiff, "o")
            c = np.linspace(0, max(g.th.medians_mean), 50)
            ax.plot(c, (g.th.sigma0 + g.th.k * c) * TH_FACTOR, "r-", lw=0.8)
            ax.set_xlabel("group median of pair means")
            ax.set_ylabel("group median |d|")
            ax.set_title(f"Thompson-Howarth: sigma {g.th.sigma0:.3g} + {g.th.k:.3f} c",
                         fontsize=9)  # fmt: skip
        else:
            m = (g.a + g.b) / 2
            ax.plot(m, g.hrd * 2, "o", ms=3)
            ax.axhline(0, color="k", lw=0.8)
            ax.axhline(float(g.hrd.mean() * 2), color="r", ls="--", lw=0.8)
            ax.set_xlabel("pair mean")
            ax.set_ylabel("relative difference %")
            ax.set_title("relative difference vs mean", fontsize=9)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(path), dpi=100)
