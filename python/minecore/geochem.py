"""Exploration geochemistry, exploratory analysis (catalogue JK16).

Multi-element assays from one CSV (soil, stream sediment, rock chip or
drillhole samples), one column per element.

Reading:

- ``<DL`` (and ``< DL``) is a value below the detection limit DL; with
  ``negative_bdl=True`` a negative number -DL is read the same way (a common
  laboratory code). Censored values are replaced by a user fraction of the
  detection limit for the statistics; the fraction is printed with the
  results. Empty cells and codes such as NS or IS are missing.

Anomaly thresholds, per element, on log values (geochemical data are
skewed; the classic background/threshold statistics are on logs), all
back-transformed to the original unit:

- mean + k SD of log values (sample SD), the classic Hawkes and Webb
  threshold;
- Tukey upper fence Q3 + k IQR of log values (exploratory data analysis
  boxplot rule);
- median + k MAD of log values, MAD scaled by 1.4826 so it estimates the SD
  of a normal population (robust: outliers do not inflate it);
- user percentiles.

Every k and percentile is a user input. A flag file marks each sample with
the methods it exceeds per element and, for the chosen method, 1/0.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from minecore.contact import ContactError, _col, _read

MAD_SCALE = 1.482602218505602  # 1 / Phi^-1(0.75)


class GeochemError(ContactError):
    pass


@dataclass
class GeoTable:
    names: list[str]
    values: np.ndarray  # n x m, NaN missing, censored at the detection limit
    censored: np.ndarray  # n x m bool
    head: list[str]
    rows: list[list[str]]


def parse_cell(text: str, negative_bdl: bool = False) -> tuple[float, bool]:
    """Value and whether it is below detection (value = detection limit)."""
    t = text.strip().replace(" ", "")
    if not t:
        return math.nan, False
    cens = t.startswith("<")
    if cens:
        t = t[1:]
    if "," in t and "." not in t:
        t = t.replace(",", ".")
    try:
        v = float(t)
    except ValueError:
        return math.nan, False
    if negative_bdl and v < 0:
        return -v, True
    return v, cens


def read_geochem(
    path: str | Path, columns: Sequence[str], *, negative_bdl: bool = False
) -> GeoTable:
    head, rows = _read(path)
    if not columns:
        raise GeochemError("name the element columns")
    idx = [_col(head, c, c, path) for c in columns]
    vals = np.full((len(rows), len(idx)), math.nan)
    cens = np.zeros((len(rows), len(idx)), dtype=bool)
    for i, r in enumerate(rows):
        for j, k in enumerate(idx):
            if k < len(r):
                vals[i, j], cens[i, j] = parse_cell(r[k], negative_bdl)
    if not rows:
        raise GeochemError(f"{path}: no rows")
    return GeoTable([head[k] for k in idx], vals, cens, head, rows)


def substituted(table: GeoTable, fraction: float) -> np.ndarray:
    """Values with censored entries replaced by fraction x detection limit."""
    if not 0 < fraction <= 1:
        raise GeochemError("detection limit fraction must be in (0, 1]")
    return np.where(table.censored, fraction * table.values, table.values)


@dataclass
class ThresholdOptions:
    sd_k: float | None = None  # mean + k SD (log)
    tukey_k: float | None = None  # Q3 + k IQR (log)
    mad_k: float | None = None  # median + k MAD (log)
    percentiles: list[float] = field(default_factory=list)
    dl_fraction: float = 0.5


@dataclass
class ElementThresholds:
    name: str
    n: int
    censored: int
    nonpositive: int  # left out of the log statistics
    log_mean: float
    log_sd: float
    median: float
    thresholds: dict[str, float]  # method label -> threshold, original unit
    above: dict[str, int]


def _hazen(v: np.ndarray, p: float) -> float:
    s = np.sort(v)
    pos = (np.arange(1, s.size + 1) - 0.5) / s.size
    return float(np.interp(p, pos, s))


def element_thresholds(
    name: str, x: np.ndarray, censored: np.ndarray, opt: ThresholdOptions
) -> ElementThresholds:
    ok = np.isfinite(x)
    pos = ok & (x > 0)
    lv = np.log(x[pos])
    if lv.size < 3:
        raise GeochemError(f"{name}: fewer than 3 positive values")
    m, sd = float(lv.mean()), float(lv.std(ddof=1))
    th: dict[str, float] = {}
    if opt.sd_k is not None:
        th[f"mean+{opt.sd_k:g}SD"] = math.exp(m + opt.sd_k * sd)
    if opt.tukey_k is not None:
        q1, q3 = _hazen(lv, 0.25), _hazen(lv, 0.75)
        th[f"Q3+{opt.tukey_k:g}IQR"] = math.exp(q3 + opt.tukey_k * (q3 - q1))
    if opt.mad_k is not None:
        med = float(np.median(lv))
        mad = MAD_SCALE * float(np.median(np.abs(lv - med)))
        th[f"med+{opt.mad_k:g}MAD"] = math.exp(med + opt.mad_k * mad)
    for p in opt.percentiles:
        if not 0 < p < 100:
            raise GeochemError("percentiles must lie between 0 and 100")
        th[f"P{p:g}"] = _hazen(x[ok], p / 100)
    if not th:
        raise GeochemError("choose at least one threshold method")
    xv = x[ok]
    return ElementThresholds(
        name, int(ok.sum()), int((censored & ok).sum()), int((ok & ~pos).sum()), m, sd,
        float(np.median(xv)), th, {k: int((xv > t).sum()) for k, t in th.items()},
    )  # fmt: skip


def thresholds(table: GeoTable, opt: ThresholdOptions) -> list[ElementThresholds]:
    x = substituted(table, opt.dl_fraction)
    return [
        element_thresholds(n, x[:, j], table.censored[:, j], opt) for j, n in enumerate(table.names)
    ]


def _f(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}g}" if math.isfinite(x) else "-"


def threshold_report(table: GeoTable, res: list[ElementThresholds], fraction: float) -> list[str]:
    lines = [
        f"samples: {table.values.shape[0]}; values below detection replaced by "
        f"{fraction:g} x detection limit; thresholds on log values, back-transformed",
        "",
    ]
    for e in res:
        lines.append(
            f"{e.name}: n {e.n}, below DL {e.censored}, median {_f(e.median)}, "
            f"geometric mean {_f(math.exp(e.log_mean))}, log SD {_f(e.log_sd, 3)}"
            + (
                f", {e.nonpositive} values <= 0 left out of the log statistics"
                if e.nonpositive
                else ""
            )
        )
        for k, t in e.thresholds.items():
            lines.append(f"  {k:>14} {_f(t):>12}  above: {e.above[k]}")
    return lines


def write_thresholds(res: list[ElementThresholds], path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["element", "method", "threshold", "above", "n", "below_dl"])
        for e in res:
            for k, t in e.thresholds.items():
                w.writerow([e.name, k, f"{t:.6g}", e.above[k], e.n, e.censored])


def write_flags(
    table: GeoTable,
    res: list[ElementThresholds],
    fraction: float,
    path: str | Path,
    method: str | None = None,
) -> int:
    """Copy the rows with, per element, the methods exceeded and a 1/0 flag
    for ``method`` (default: the first); returns rows flagged in any element."""
    x = substituted(table, fraction)
    flagged = 0
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        extra = []
        for e in res:
            extra += [f"{e.name}_methods", f"{e.name}_anom"]
        w.writerow([*table.head, *extra])
        for i, r in enumerate(table.rows):
            cells: list[str] = []
            any_flag = False
            for j, e in enumerate(res):
                v = x[i, j]
                hit = [k for k, t in e.thresholds.items() if math.isfinite(v) and v > t]
                key = method if method in e.thresholds else next(iter(e.thresholds))
                flag = key in hit
                any_flag |= flag
                cells += [" ".join(hit), "1" if flag else "0"]
            flagged += any_flag
            w.writerow([*r, *cells])
    return flagged


def plot_thresholds(table: GeoTable, res: list[ElementThresholds], fraction: float,
                    path: str | Path) -> None:  # fmt: skip
    import matplotlib  # noqa: PLC0415 - heavy import

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure  # noqa: PLC0415
    from scipy.stats import norm  # noqa: PLC0415

    x = substituted(table, fraction)
    m = len(res)
    fig = Figure(figsize=(8, 3.2 * m))
    for j, e in enumerate(res):
        ax = fig.add_subplot(m, 1, j + 1)
        v = np.sort(x[:, j][np.isfinite(x[:, j]) & (x[:, j] > 0)])
        z = norm.ppf((np.arange(1, v.size + 1) - 0.5) / v.size)
        ax.semilogy(z, v, ".", ms=3)
        for k, (label, t) in enumerate(e.thresholds.items()):
            ax.axhline(t, lw=0.9, ls="--", color=f"C{k + 1}", label=f"{label} {t:.3g}")
        ax.set_ylabel(e.name)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")
        if j == m - 1:
            ax.set_xlabel("normal score")
    fig.suptitle("log-probability plots with anomaly thresholds", fontsize=9)
    fig.tight_layout()
    fig.savefig(str(path), dpi=110)
