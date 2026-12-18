"""Indicator variograms (catalogue JK28).

For each cutoff z_c the indicator is I(x; z_c) = 1 when z(x) <= z_c and 0
otherwise. Its semivariogram uses the same pair selection as the other
experimental measures (lag classes, direction, tolerance, bandwidth,
same-hole pairs). The indicator variance p (1 - p), with p the proportion
at or below the cutoff, is the sill reference; the standardised
variogram divides by it so that cutoffs can be compared on one plot.

Cutoffs are user inputs: either grades, or quantiles of the data (the
quantile q gives the cutoff at the Hazen quantile of the sample values).
Indicator variograms feed indicator kriging and show whether high grades
are less continuous than low grades (destructuring towards the tails).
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
class IndicatorVariograms:
    cutoffs: np.ndarray  # (m,)
    proportions: np.ndarray  # p at or below each cutoff
    lag_centres: np.ndarray  # (nlags,)
    pairs: np.ndarray  # (nlags,)
    mean_distance: np.ndarray  # (nlags,)
    gamma: np.ndarray  # (m, nlags)

    @property
    def sills(self) -> np.ndarray:
        return np.asarray(self.proportions * (1.0 - self.proportions), dtype=float)

    @property
    def standardised(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.asarray(self.gamma / self.sills[:, None], dtype=float)


def quantile_cutoffs(values: np.ndarray, probabilities: Sequence[float]) -> np.ndarray:
    """Hazen quantiles ((i - 0.5) / n plotting positions, linear between)."""
    v = np.sort(values[np.isfinite(values)])
    if v.size == 0:
        raise EstimationError("no finite values for quantile cutoffs")
    probs = np.asarray(probabilities, dtype=float)
    if np.any((probs <= 0) | (probs >= 1)):
        raise EstimationError("quantiles must be strictly between 0 and 1")
    pos = (np.arange(v.size) + 0.5) / v.size
    return np.asarray(np.interp(probs, pos, v), dtype=float)


def indicator_variograms(  # noqa: PLR0913
    xyz: np.ndarray,
    values: np.ndarray,
    cutoffs: Sequence[float] | np.ndarray,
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
) -> IndicatorVariograms:
    if not (lag > 0 and nlags > 0):
        raise EstimationError("lag must be > 0 and nlags >= 1")
    cuts = np.asarray(sorted(float(c) for c in cutoffs), dtype=float)
    if cuts.size == 0 or not np.all(np.isfinite(cuts)):
        raise EstimationError("give at least one finite cutoff")
    ok = np.isfinite(values) & np.isfinite(xyz).all(axis=1)
    v = values[ok]
    if v.size < 2:
        raise EstimationError("a variogram needs at least two samples")
    i, j, d, k = lag_pairs(
        xyz[ok], lag, nlags, azimuth=azimuth, dip=dip, tolerance_deg=tolerance_deg,
        bandwidth=bandwidth, holes=None if holes is None else np.asarray(holes)[ok],
        max_pairs=max_pairs, seed=seed,
    )  # fmt: skip
    m = nlags + 1
    pairs = np.bincount(k, minlength=m)[1:]
    ind = (v[None, :] <= cuts[:, None]).astype(float)  # (ncut, n)
    gamma = np.empty((cuts.size, nlags))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_d = np.bincount(k, d, minlength=m)[1:] / pairs
        for c in range(cuts.size):
            sq = 0.5 * (ind[c, i] - ind[c, j]) ** 2
            gamma[c] = np.bincount(k, sq, minlength=m)[1:] / pairs
    return IndicatorVariograms(
        cuts, ind.mean(axis=1), np.arange(1, nlags + 1, dtype=float) * lag,
        pairs.astype(np.int64), mean_d, gamma,
    )  # fmt: skip


def _g(x: float) -> str:
    return f"{x:.5g}" if math.isfinite(x) else "-"


def report(res: IndicatorVariograms, label: str) -> list[str]:
    lines = [f"indicator variograms {label}", "",
             f"  {'cutoff':>10} {'p(z<=c)':>8} {'sill p(1-p)':>12}"]  # fmt: skip
    for c, p, s in zip(res.cutoffs, res.proportions, res.sills, strict=True):
        lines.append(f"  {c:10.5g} {p:8.4f} {s:12.5g}")
    heads = " ".join(f"{c:>9.4g}" for c in res.cutoffs)
    lines += ["", "  standardised gamma / p(1-p) by lag:", f"  {'lag':>8} {'pairs':>8} {heads}"]
    st = res.standardised
    for n in range(res.lag_centres.size):
        cells = " ".join(f"{_g(st[c, n]):>9}" for c in range(res.cutoffs.size))
        lines.append(f"  {res.lag_centres[n]:8.4g} {res.pairs[n]:8d} {cells}")
    return lines


def write_table(res: IndicatorVariograms, path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cutoff", "proportion", "lag", "pairs", "mean_distance", "gamma",
                    "gamma_standardised"])  # fmt: skip
        st = res.standardised
        for c in range(res.cutoffs.size):
            for n in range(res.lag_centres.size):
                w.writerow([f"{res.cutoffs[c]:.8g}", f"{res.proportions[c]:.6g}",
                            f"{res.lag_centres[n]:.6g}", res.pairs[n],
                            f"{res.mean_distance[n]:.6g}", f"{res.gamma[c, n]:.8g}",
                            f"{st[c, n]:.8g}"])  # fmt: skip


def plot(res: IndicatorVariograms, path: str | Path, label: str) -> None:
    import matplotlib  # noqa: PLC0415 - heavy import

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure  # noqa: PLC0415

    fig = Figure(figsize=(8, 5))
    ax = fig.add_subplot(1, 1, 1)
    ok = res.pairs > 0
    st = res.standardised
    for c in range(res.cutoffs.size):
        ax.plot(res.mean_distance[ok], st[c, ok], "o-", ms=3,
                label=f"{res.cutoffs[c]:.4g} (p={res.proportions[c]:.2f})")  # fmt: skip
    ax.axhline(1.0, color="grey", ls="--", lw=0.8)
    ax.set_xlabel("distance h")
    ax.set_ylabel("gamma_I / p(1-p)")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=7, title="cutoff", title_fontsize=7)
    ax.set_title(f"standardised indicator variograms {label}", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(path), dpi=110)
