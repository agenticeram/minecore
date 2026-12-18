"""Direct and cross variograms of several variables (catalogue JK28).

For variables a and b sampled at the same points, the cross semivariogram
is gamma_ab(h) = 0.5 mean[(a_i - a_j)(b_i - b_j)] over the pairs of lag
class h (same pair selection as the other measures). The diagonal of the
matrix are the direct semivariograms. Only isotopic samples (every
variable present) are used; the number of samples left out is reported.

The codispersion coefficient gamma_ab / sqrt(gamma_aa gamma_bb) (Matheron)
shows how the correlation between two variables changes with distance; at
long lags it tends to the ordinary correlation coefficient when the
variables are stationary. The data covariance matrix is the sill
reference for the matrix of variograms.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from minecore.estimation.variogram import EstimationError
from minecore.estimation.vgmeasures import lag_pairs


@dataclass(frozen=True)
class CrossVariograms:
    names: tuple[str, ...]
    lag_centres: np.ndarray  # (nlags,)
    pairs: np.ndarray  # (nlags,)
    mean_distance: np.ndarray  # (nlags,)
    gamma: np.ndarray  # (p, p, nlags), symmetric in the first two axes
    covariance: np.ndarray  # (p, p) data covariance (population)
    used: int
    dropped: int

    def codispersion(self, a: int, b: int) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            den = np.sqrt(self.gamma[a, a] * self.gamma[b, b])
            return np.asarray(self.gamma[a, b] / den, dtype=float)


def cross_variograms(  # noqa: PLR0913
    xyz: np.ndarray,
    values: np.ndarray,
    names: Sequence[str],
    lag: float,
    nlags: int,
    *,
    azimuth: float | None = None,
    dip: float = 0.0,
    tolerance_deg: float = 22.5,
    bandwidth: float | None = None,
    holes: np.ndarray | None = None,
    max_pairs: int = 5_000_000,
    seed: int = 0,
) -> CrossVariograms:
    """``values`` has one column per variable (n, p)."""
    vals = np.asarray(values, dtype=float)
    if vals.ndim != 2 or vals.shape[1] < 2 or vals.shape[1] != len(names):
        raise EstimationError("cross variograms need two or more variables, one name each")
    if not (lag > 0 and nlags > 0):
        raise EstimationError("lag must be > 0 and nlags >= 1")
    ok = np.isfinite(vals).all(axis=1) & np.isfinite(xyz).all(axis=1)
    v = vals[ok]
    if v.shape[0] < 2:
        raise EstimationError("fewer than two samples have every variable")
    i, j, d, k = lag_pairs(
        xyz[ok], lag, nlags, azimuth=azimuth, dip=dip, tolerance_deg=tolerance_deg,
        bandwidth=bandwidth, holes=None if holes is None else np.asarray(holes)[ok],
        max_pairs=max_pairs, seed=seed,
    )  # fmt: skip
    m = nlags + 1
    p = v.shape[1]
    pairs = np.bincount(k, minlength=m)[1:]
    diff = v[j] - v[i]  # (npairs, p)
    gamma = np.empty((p, p, nlags))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_d = np.bincount(k, d, minlength=m)[1:] / pairs
        for a in range(p):
            for b in range(a, p):
                g = np.bincount(k, 0.5 * diff[:, a] * diff[:, b], minlength=m)[1:] / pairs
                gamma[a, b] = gamma[b, a] = g
    cov = np.cov(v, rowvar=False, bias=True)
    return CrossVariograms(
        tuple(names), np.arange(1, nlags + 1, dtype=float) * lag, pairs.astype(np.int64),
        mean_d, gamma, np.asarray(cov, dtype=float), int(v.shape[0]), int((~ok).sum()),
    )  # fmt: skip


def _g(x: float) -> str:
    return f"{x:.5g}" if math.isfinite(x) else "-"


def _combos(res: CrossVariograms) -> list[tuple[int, int]]:
    p = len(res.names)
    return [(a, b) for a in range(p) for b in range(a, p)]


def report(res: CrossVariograms, label: str) -> list[str]:
    lines = [f"direct and cross variograms {label}",
             f"isotopic samples used {res.used}, left out (a variable missing) {res.dropped}",
             "", "data covariance (sill reference):"]  # fmt: skip
    width = max(10, *(len(n) + 1 for n in res.names))
    lines.append(" " * (width + 2) + "".join(f"{n:>{width}}" for n in res.names))
    for a, name in enumerate(res.names):
        lines.append(f"  {name:<{width}}" + "".join(f"{res.covariance[a, b]:>{width}.5g}"
                                                 for b in range(len(res.names))))  # fmt: skip
    combos = _combos(res)
    heads = " ".join(f"{res.names[a] + '-' + res.names[b]:>14}" for a, b in combos)
    lines += ["", f"  {'lag':>8} {'pairs':>8} {heads}"]
    for n in range(res.lag_centres.size):
        cells = " ".join(f"{_g(float(res.gamma[a, b, n])):>14}" for a, b in combos)
        lines.append(f"  {res.lag_centres[n]:8.4g} {res.pairs[n]:8d} {cells}")
    cross = [(a, b) for a, b in combos if a != b]
    heads = " ".join(f"{res.names[a] + '-' + res.names[b]:>14}" for a, b in cross)
    lines += ["", "codispersion gamma_ab / sqrt(gamma_aa gamma_bb):",
              f"  {'lag':>8} {heads}"]  # fmt: skip
    for n in range(res.lag_centres.size):
        cells = " ".join(f"{_g(float(res.codispersion(a, b)[n])):>14}" for a, b in cross)
        lines.append(f"  {res.lag_centres[n]:8.4g} {cells}")
    return lines


def write_table(res: CrossVariograms, path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["var_a", "var_b", "lag", "pairs", "mean_distance", "gamma", "codispersion"])
        for a, b in _combos(res):
            cd = res.codispersion(a, b)
            for n in range(res.lag_centres.size):
                w.writerow([res.names[a], res.names[b], f"{res.lag_centres[n]:.6g}",
                            res.pairs[n], f"{res.mean_distance[n]:.6g}",
                            f"{res.gamma[a, b, n]:.8g}", f"{cd[n]:.8g}"])  # fmt: skip


def plot(res: CrossVariograms, path: str | Path, label: str) -> None:
    import matplotlib  # noqa: PLC0415 - heavy import

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure  # noqa: PLC0415

    p = len(res.names)
    fig = Figure(figsize=(2.6 * p + 1, 2.3 * p + 0.6))
    ok = res.pairs > 0
    for a in range(p):
        for b in range(p):
            ax = fig.add_subplot(p, p, a * p + b + 1)
            if b < a:
                ax.axis("off")
                continue
            ax.plot(res.mean_distance[ok], res.gamma[a, b, ok], "o-", ms=3)
            ax.axhline(res.covariance[a, b], color="grey", ls="--", lw=0.8)
            ax.axhline(0.0, color="black", lw=0.4)
            ax.set_title(res.names[a] if a == b else f"{res.names[a]} x {res.names[b]}",
                         fontsize=8)  # fmt: skip
            ax.tick_params(labelsize=6)
            ax.grid(True, alpha=0.3)
    fig.suptitle(f"direct and cross variograms {label} (dashed: data covariance)", fontsize=9)
    fig.tight_layout()
    fig.savefig(str(path), dpi=110)
