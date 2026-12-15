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

Log-ratio transforms: a multi-element analysis is a composition (parts of
a whole), so element correlations on raw values are partly spurious. The
centred log-ratio clr_i = ln x_i - mean_j ln x_j and the additive
log-ratio alr_i = ln(x_i / x_ref) open the data for ordinary statistics;
the Aitchison variation matrix var(ln x_i / x_j) shows which elements
move together (small value = proportional), and the total variance is
sum T / 2D.

Principal component analysis of clr values (the default, covariance), of
log values or of standardised log values (correlation), by SVD: eigenvalues
and explained variance, loadings, sample scores, biplot and scree plot.
Element associations (e.g. a Cu-Au-Mo porphyry signature against a
lithological Al-Ti-Zr axis) read from the loadings.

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


# --- log-ratio transforms (compositional data) ------------------------------


@dataclass
class LogRatio:
    transform: str  # clr or alr
    names: list[str]  # output column names
    values: np.ndarray  # n x k, NaN for rows not complete
    complete: np.ndarray  # rows with every part > 0
    variation: np.ndarray  # D x D, var(ln x_i / x_j)
    total_variance: float  # sum(T) / (2 D)
    parts: list[str]


def variation_matrix(logs: np.ndarray) -> np.ndarray:
    """Aitchison variation matrix T_ij = var(ln x_i - ln x_j), sample variance."""
    d = logs.shape[1]
    t = np.zeros((d, d))
    for i in range(d):
        for j in range(i + 1, d):
            t[i, j] = t[j, i] = float(np.var(logs[:, i] - logs[:, j], ddof=1))
    return t


def log_ratio(table: GeoTable, fraction: float, transform: str = "clr",
              ref: str | None = None) -> LogRatio:  # fmt: skip
    """clr (centred) or alr (additive, against ``ref``) log-ratios of the parts.

    Rows with a missing or non-positive part are left out (NaN). Parts in
    different units only shift each log-ratio column by a constant, which
    changes no variance, correlation or principal component."""
    x = substituted(table, fraction)
    complete = np.all(np.isfinite(x) & (x > 0), axis=1)
    if complete.sum() < 3:
        raise GeochemError("fewer than 3 samples have every element above zero")
    if len(table.names) < 2:
        raise GeochemError("log-ratios need at least two elements")
    logs = np.log(np.where(complete[:, None], x, 1.0))
    out = np.full((x.shape[0], x.shape[1]), math.nan)
    if transform == "clr":
        out[complete] = logs[complete] - logs[complete].mean(axis=1, keepdims=True)
        names = [f"clr_{n}" for n in table.names]
    elif transform == "alr":
        if not ref:
            raise GeochemError("alr needs a reference element")
        low = [n.lower() for n in table.names]
        if ref.lower() not in low:
            raise GeochemError(f"reference {ref!r} is not one of the elements")
        r = low.index(ref.lower())
        keep = [j for j in range(x.shape[1]) if j != r]
        out = np.full((x.shape[0], len(keep)), math.nan)
        out[complete] = logs[complete][:, keep] - logs[complete][:, [r]]
        names = [f"alr_{table.names[j]}_{table.names[r]}" for j in keep]
    else:
        raise GeochemError("transform must be clr or alr")
    t = variation_matrix(logs[complete])
    d = x.shape[1]
    return LogRatio(transform, names, out, complete, t, float(t.sum() / (2 * d)), table.names)


def logratio_report(table: GeoTable, res: LogRatio, fraction: float) -> list[str]:
    n = int(res.complete.sum())
    w = max(9, *(len(p) for p in res.parts))
    lines = [
        f"samples: {table.values.shape[0]}, complete (every element > 0): {n}; "
        f"below detection replaced by {fraction:g} x DL",
        f"transform: {res.transform}; columns: {' '.join(res.names)}",
        "",
        "variation matrix var(ln xi/xj) (small = proportional elements)",
        " " * (w + 2) + "".join(f"{p:>{w + 1}}" for p in res.parts),
    ]
    for i, p in enumerate(res.parts):
        lines.append(f"  {p:>{w}}" + "".join(f"{_f(v, 3):>{w + 1}}" for v in res.variation[i]))
    lines += ["", f"total variance: {_f(res.total_variance, 5)}"]
    v = res.values[res.complete]
    lines += ["", f"  {'column':>{w + 8}} {'mean':>10} {'SD':>10}"]
    for j, name in enumerate(res.names):
        lines.append(f"  {name:>{w + 8}} {_f(float(v[:, j].mean())):>10} "
                     f"{_f(float(v[:, j].std(ddof=1))):>10}")  # fmt: skip
    return lines


def write_logratio(table: GeoTable, res: LogRatio, path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([*table.head, *res.names])
        for i, r in enumerate(table.rows):
            w.writerow([*r, *(f"{v:.6g}" if math.isfinite(v) else "" for v in res.values[i])])


def write_variation(res: LogRatio, path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["", *res.parts])
        for p, row in zip(res.parts, res.variation, strict=True):
            w.writerow([p, *(f"{v:.6g}" for v in row)])


def plot_variation(res: LogRatio, path: str | Path) -> None:
    import matplotlib  # noqa: PLC0415 - heavy import

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure  # noqa: PLC0415

    d = len(res.parts)
    fig = Figure(figsize=(max(5.0, 0.7 * d + 3), max(4.5, 0.7 * d + 2)))
    ax = fig.add_subplot(1, 1, 1)
    im = ax.imshow(res.variation, cmap="viridis_r")
    ax.set_xticks(range(d), res.parts, rotation=45, fontsize=8)
    ax.set_yticks(range(d), res.parts, fontsize=8)
    for i in range(d):
        for j in range(d):
            ax.text(j, i, _f(res.variation[i, j], 2), ha="center", va="center", fontsize=7,
                    color="w")  # fmt: skip
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(f"variation matrix, total variance {res.total_variance:.3g}", fontsize=9)
    fig.tight_layout()
    fig.savefig(str(path), dpi=110)


# --- principal component analysis -------------------------------------------

BASES = ("clr", "log", "logstd")


@dataclass
class Pca:
    basis: str
    parts: list[str]
    n: int
    eigenvalues: np.ndarray
    explained: np.ndarray  # fraction of the total variance
    loadings: np.ndarray  # parts x components (unit eigenvectors)
    scores: np.ndarray  # rows x components, NaN for incomplete rows
    complete: np.ndarray


def pca(table: GeoTable, fraction: float, basis: str = "clr") -> Pca:
    """PCA of clr values (covariance; the robust choice for compositions), of
    log values (covariance) or of standardised log values (correlation).

    Computed by singular value decomposition of the centred matrix;
    eigenvalue = s^2 / (n - 1). Each component's sign is fixed so that its
    largest loading is positive."""
    if basis not in BASES:
        raise GeochemError(f"basis must be one of {', '.join(BASES)}")
    if basis == "clr":
        lr = log_ratio(table, fraction, "clr")
        complete, data = lr.complete, lr.values[lr.complete]
    else:
        x = substituted(table, fraction)
        complete = np.all(np.isfinite(x) & (x > 0), axis=1)
        if complete.sum() < 3:
            raise GeochemError("fewer than 3 samples have every element above zero")
        data = np.log(x[complete])
    if data.shape[1] < 2:
        raise GeochemError("PCA needs at least two elements")
    centred = data - data.mean(axis=0)
    if basis == "logstd":
        sd = centred.std(axis=0, ddof=1)
        if np.any(sd == 0):
            raise GeochemError("an element has no spread")
        centred = centred / sd
    n = centred.shape[0]
    u, s, vt = np.linalg.svd(centred, full_matrices=False)
    eig = s**2 / (n - 1)
    load = vt.T.copy()
    sc = u * s
    for k in range(load.shape[1]):
        if load[np.argmax(np.abs(load[:, k])), k] < 0:
            load[:, k] *= -1
            sc[:, k] *= -1
    scores = np.full((table.values.shape[0], load.shape[1]), math.nan)
    scores[complete] = sc
    total = float(eig.sum())
    return Pca(basis, table.names, n, eig, eig / total if total else eig, load, scores, complete)


def pca_report(table: GeoTable, res: Pca, fraction: float) -> list[str]:
    k = len(res.eigenvalues)
    w = max(9, *(len(p) for p in res.parts))
    basis = {"clr": "clr values, covariance", "log": "log values, covariance",
             "logstd": "standardised log values, correlation"}[res.basis]  # fmt: skip
    lines = [
        f"samples: {table.values.shape[0]}, used (every element > 0): {res.n}; "
        f"below detection replaced by {fraction:g} x DL; PCA of {basis}",
        "",
        f"  {'PC':>4} {'eigenvalue':>12} {'%':>8} {'cum %':>8}",
    ]
    cum = 0.0
    for i in range(k):
        cum += res.explained[i]
        lines.append(f"  {i + 1:>4} {_f(res.eigenvalues[i], 5):>12} "
                     f"{100 * res.explained[i]:8.2f} {100 * cum:8.2f}")  # fmt: skip
    if res.basis == "clr":
        lines.append("  (the last clr component has eigenvalue ~0: clr values sum to zero)")
    lines += ["", "loadings", " " * (w + 2) + "".join(f"{'PC' + str(i + 1):>8}" for i in range(k))]
    for j, p in enumerate(res.parts):
        lines.append(f"  {p:>{w}}" + "".join(f"{res.loadings[j, i]:8.3f}" for i in range(k)))
    return lines


def write_pca(table: GeoTable, res: Pca, path: str | Path, components: int | None = None) -> None:
    k = min(components or len(res.eigenvalues), len(res.eigenvalues))
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([*table.head, *(f"PC{i + 1}" for i in range(k))])
        for i, r in enumerate(table.rows):
            w.writerow([*r, *(f"{v:.6g}" if math.isfinite(v) else "" for v in res.scores[i, :k])])


def write_loadings(res: Pca, path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        k = len(res.eigenvalues)
        w.writerow(["", *(f"PC{i + 1}" for i in range(k))])
        w.writerow(["eigenvalue", *(f"{v:.6g}" for v in res.eigenvalues)])
        w.writerow(["explained", *(f"{v:.6g}" for v in res.explained)])
        for j, p in enumerate(res.parts):
            w.writerow([p, *(f"{v:.6g}" for v in res.loadings[j])])


def plot_pca(res: Pca, path: str | Path) -> None:
    import matplotlib  # noqa: PLC0415 - heavy import

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure  # noqa: PLC0415

    fig = Figure(figsize=(8, 11))
    ax = fig.add_subplot(2, 1, 1)
    sc = res.scores[res.complete]
    ax.plot(sc[:, 0], sc[:, 1], ".", ms=3, alpha=0.5, color="grey")
    # loadings scaled to the score cloud (form biplot)
    scale = (
        0.9 * float(np.abs(sc[:, :2]).max()) / max(float(np.abs(res.loadings[:, :2]).max()), 1e-12)
    )
    for j, p in enumerate(res.parts):
        lx, ly = scale * res.loadings[j, 0], scale * res.loadings[j, 1]
        ax.annotate("", (lx, ly), (0, 0), arrowprops={"arrowstyle": "->", "color": "C3"})
        ax.text(lx, ly, p, fontsize=8, color="C3")
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel(f"PC1 ({100 * res.explained[0]:.1f} %)")
    ax.set_ylabel(f"PC2 ({100 * res.explained[1]:.1f} %)")
    ax.set_title(f"biplot ({res.basis})", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax = fig.add_subplot(2, 1, 2)
    k = len(res.eigenvalues)
    ax.bar(range(1, k + 1), 100 * res.explained)
    ax.plot(range(1, k + 1), 100 * np.cumsum(res.explained), "o-", color="C1")
    ax.set_xlabel("component")
    ax.set_ylabel("% of variance (bars), cumulative (line)")
    ax.set_title("scree plot", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(path), dpi=110)
