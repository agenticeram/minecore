"""Experimental variogram measures (catalogue JK28).

Same pair selection as ``variogram.experimental`` (lag classes
k*lag +- lag/2, optional direction with an angular tolerance and an
optional bandwidth, optional same-hole pairs for the downhole variogram),
with a choice of measure per lag class:

- ``semivariogram``: 0.5 mean (v_i - v_j)^2;
- ``correlogram``: 1 - rho(h), rho the correlation of head and tail values
  with their own lag means and SDs (Isaaks and Srivastava 1989); robust to
  a drifting mean and to the proportional effect;
- ``pairwise``: pairwise relative, 0.5 mean [(v_i - v_j) / ((v_i + v_j)/2)]^2,
  pairs with v_i + v_j <= 0 left out; damps the proportional effect of
  skewed grades;
- ``madogram``: 0.5 mean |v_i - v_j| (first-order, outlier resistant).

Each class reports pairs, mean distance and the value; the sample variance
(semivariogram sill reference) is reported too.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from minecore.estimation.variogram import EstimationError, _same_hole_pairs

MEASURES = ("semivariogram", "correlogram", "pairwise", "madogram")


@dataclass(frozen=True)
class Measured:
    measure: str
    lag_centres: np.ndarray
    value: np.ndarray
    pairs: np.ndarray
    mean_distance: np.ndarray
    variance: float


def _pairs(xyz: np.ndarray, holes: np.ndarray | None, max_pairs: int,
           seed: int) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    n = xyz.shape[0]
    if holes is not None:
        a, b = _same_hole_pairs(holes)
        return a, b
    if n * (n - 1) // 2 <= max_pairs:
        return np.triu_indices(n, k=1)
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, n, max_pairs), rng.integers(0, n, max_pairs)
    keep = i != j
    return i[keep], j[keep]


def lag_pairs(  # noqa: PLR0913
    p: np.ndarray,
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pairs (i, j) of the points ``p`` in lag classes 1..nlags: returns
    i, j, distance and lag class k, after the direction, bandwidth and
    same-hole filters. Shared by every experimental measure."""
    i, j = _pairs(p, holes, max_pairs, seed)
    h = p[j] - p[i]
    d = np.linalg.norm(h, axis=1)
    if azimuth is not None:
        az, dp = math.radians(azimuth), math.radians(dip)
        u = np.array([math.sin(az) * math.cos(dp), math.cos(az) * math.cos(dp), -math.sin(dp)])
        along = np.abs(h @ u)
        with np.errstate(invalid="ignore", divide="ignore"):
            cosine = along / d
        keep = (d > 0) & (cosine >= math.cos(math.radians(tolerance_deg)))
        if bandwidth is not None:
            keep &= np.sqrt(np.maximum(d**2 - along**2, 0.0)) <= bandwidth
        i, j, d = i[keep], j[keep], d[keep]
    k = np.floor(d / lag + 0.5).astype(np.int64)
    keep = (k >= 1) & (k <= nlags)
    return i[keep], j[keep], d[keep], k[keep]


def measured(  # noqa: PLR0913
    xyz: np.ndarray,
    values: np.ndarray,
    lag: float,
    nlags: int,
    *,
    measure: str = "semivariogram",
    azimuth: float | None = None,
    dip: float = 0.0,
    tolerance_deg: float = 22.5,
    bandwidth: float | None = None,
    holes: np.ndarray | None = None,
    max_pairs: int = 5_000_000,
    seed: int = 0,
) -> Measured:
    if measure not in MEASURES:
        raise EstimationError(f"measure must be one of {', '.join(MEASURES)}")
    if not (lag > 0 and nlags > 0):
        raise EstimationError("lag must be > 0 and nlags >= 1")
    ok = np.isfinite(values) & np.isfinite(xyz).all(axis=1)
    v = values[ok]
    if v.size < 2:
        raise EstimationError("a variogram needs at least two samples")
    i, j, d, k = lag_pairs(
        xyz[ok], lag, nlags, azimuth=azimuth, dip=dip, tolerance_deg=tolerance_deg,
        bandwidth=bandwidth, holes=None if holes is None else np.asarray(holes)[ok],
        max_pairs=max_pairs, seed=seed,
    )  # fmt: skip
    a, b = v[i], v[j]
    if measure == "pairwise":
        s = a + b
        keep = s > 0
        a, b, d, k, s = a[keep], b[keep], d[keep], k[keep], s[keep]
    m = nlags + 1
    pairs = np.bincount(k, minlength=m)[1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_d = np.bincount(k, d, minlength=m)[1:] / pairs
        if measure == "semivariogram":
            val = np.bincount(k, 0.5 * (a - b) ** 2, minlength=m)[1:] / pairs
        elif measure == "madogram":
            val = np.bincount(k, 0.5 * np.abs(a - b), minlength=m)[1:] / pairs
        elif measure == "pairwise":
            val = np.bincount(k, 0.5 * ((a - b) / (s / 2)) ** 2, minlength=m)[1:] / pairs
        else:
            # head = tail value of each pair in both orders, so the measure
            # does not depend on how pairs were listed
            kk = np.r_[k, k]
            x, y = np.r_[a, b], np.r_[b, a]
            n2 = np.bincount(kk, minlength=m)[1:]
            mx = np.bincount(kk, x, minlength=m)[1:] / n2
            my = np.bincount(kk, y, minlength=m)[1:] / n2
            cxy = np.bincount(kk, x * y, minlength=m)[1:] / n2 - mx * my
            sx = np.sqrt(np.maximum(np.bincount(kk, x * x, minlength=m)[1:] / n2 - mx**2, 0))
            sy = np.sqrt(np.maximum(np.bincount(kk, y * y, minlength=m)[1:] / n2 - my**2, 0))
            val = 1.0 - cxy / (sx * sy)
    return Measured(measure, np.arange(1, nlags + 1, dtype=float) * lag, val,
                    pairs.astype(np.int64), mean_d, float(np.var(v)))  # fmt: skip


def report(res: Measured, label: str) -> list[str]:
    lines = [f"{res.measure} {label}; sample variance {res.variance:.6g}", "",
             f"  {'lag':>8} {'pairs':>8} {'mean h':>10} {res.measure:>14}"]  # fmt: skip
    for c, n, d, g in zip(res.lag_centres, res.pairs, res.mean_distance, res.value, strict=True):
        gv = f"{g:.6g}" if math.isfinite(g) else "-"
        dv = f"{d:.4g}" if math.isfinite(d) else "-"
        lines.append(f"  {c:8.4g} {n:8d} {dv:>10} {gv:>14}")
    return lines


def write_table(res: Measured, path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["lag", "pairs", "mean_distance", res.measure])
        for c, n, d, g in zip(res.lag_centres, res.pairs, res.mean_distance, res.value,
                              strict=True):  # fmt: skip
            w.writerow([f"{c:.6g}", n, f"{d:.6g}", f"{g:.8g}"])


def plot(res: Measured, path: str | Path, label: str) -> None:
    import matplotlib  # noqa: PLC0415 - heavy import

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure  # noqa: PLC0415

    fig = Figure(figsize=(8, 5))
    ax = fig.add_subplot(1, 1, 1)
    ok = res.pairs > 0
    ax.plot(res.mean_distance[ok], res.value[ok], "o-")
    for d, g, n in zip(res.mean_distance[ok], res.value[ok], res.pairs[ok], strict=True):
        ax.annotate(str(n), (d, g), fontsize=6, textcoords="offset points", xytext=(2, 4))
    if res.measure == "semivariogram":
        ax.axhline(res.variance, color="grey", ls="--", lw=0.8, label="sample variance")
        ax.legend(fontsize=8)
    elif res.measure == "correlogram":
        ax.axhline(1.0, color="grey", ls="--", lw=0.8)
    ax.set_xlabel("distance h")
    ax.set_ylabel(res.measure)
    ax.set_ylim(bottom=0)
    ax.set_title(f"{res.measure} {label} (numbers = pairs)", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(path), dpi=110)
