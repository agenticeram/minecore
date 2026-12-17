"""Normal score transform and back-transform (catalogue JK28).

Gaussian methods (simulation, multi-Gaussian kriging) and robust
variography work on normal scores. The forward transform maps each value
to the standard normal quantile of its cumulative (optionally declustered
or length) weight:

    p_i = (W_(i-1) + w_i / 2) / W,   y_i = Phi^-1(p_i)

with the values sorted ascending. Equal values share one score (the
average of their p), so the transform is a function and the back-
transform is unambiguous; with equal weights and no ties p_i = (i - 0.5)/n.

Back-transform: linear interpolation in the transform table (value,
score). Beyond the table the tails are linear in probability (the GSLIB
linear tail model): below the first score down to a user minimum ``zmin``
at p = 0, above the last score up to a user maximum ``zmax`` at p = 1.
Without zmin/zmax the table end values are kept (no extrapolation).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import norm

from minecore.estimation.variogram import EstimationError

Floats = np.ndarray


@dataclass(frozen=True)
class Transform:
    values: Floats  # distinct values, ascending
    scores: Floats  # their normal scores
    cdf: Floats  # cumulative probability at each value

    def forward(self, v: Floats) -> Floats:
        """Score of any value (interpolated; outside the table, the end scores)."""
        return np.asarray(np.interp(v, self.values, self.scores), dtype=float)

    def back(self, y: Floats, zmin: float | None = None, zmax: float | None = None) -> Floats:
        y = np.asarray(y, dtype=float)
        out = np.interp(y, self.scores, self.values)
        p = norm.cdf(y)
        lo, hi = y < self.scores[0], y > self.scores[-1]
        if zmin is not None and lo.any():
            if zmin > self.values[0]:
                raise EstimationError("zmin must not exceed the smallest value")
            p0 = self.cdf[0]
            out[lo] = zmin + (self.values[0] - zmin) * p[lo] / p0
        if zmax is not None and hi.any():
            if zmax < self.values[-1]:
                raise EstimationError("zmax must not be below the largest value")
            p1 = self.cdf[-1]
            out[hi] = self.values[-1] + (zmax - self.values[-1]) * (p[hi] - p1) / (1 - p1)
        return np.asarray(out, dtype=float)


def fit(values: Floats, weights: Floats | None = None) -> Transform:
    v = np.asarray(values, dtype=float)
    w = np.ones_like(v) if weights is None else np.asarray(weights, dtype=float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    v, w = v[ok], w[ok]
    if v.size < 2:
        raise EstimationError("a normal score transform needs at least two values")
    order = np.argsort(v, kind="stable")
    vs, ws = v[order], w[order]
    cum = np.cumsum(ws)
    total = cum[-1]
    p = (cum - 0.5 * ws) / total
    uniq, start = np.unique(vs, return_index=True)
    end = np.r_[start[1:], vs.size]
    # equal values share one probability: weighted mean of their p
    pu = np.array([np.average(p[a:b], weights=ws[a:b]) for a, b in zip(start, end, strict=True)])
    if uniq.size < 2:
        raise EstimationError("all values are equal")
    return Transform(uniq, norm.ppf(pu), pu)


def write_table(t: Transform, path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["value", "score", "cdf"])
        for v, y, p in zip(t.values, t.scores, t.cdf, strict=True):
            w.writerow([f"{v:.10g}", f"{y:.10g}", f"{p:.10g}"])


def read_table(path: str | Path) -> Transform:
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    try:
        v = np.array([float(r["value"]) for r in rows])
        y = np.array([float(r["score"]) for r in rows])
    except (KeyError, ValueError) as exc:
        raise EstimationError(f"{path}: not a transform table (value, score, cdf)") from exc
    if v.size < 2 or np.any(np.diff(v) <= 0) or np.any(np.diff(y) <= 0):
        raise EstimationError(f"{path}: values and scores must increase")
    return Transform(v, y, norm.cdf(y))


def summary(t: Transform, scores: Floats, weights: Floats) -> list[str]:
    m = float(np.average(scores, weights=weights))
    sd = math.sqrt(float(np.average((scores - m) ** 2, weights=weights)))
    return [
        f"transform table: {t.values.size} distinct values, scores "
        f"{t.scores[0]:.4f} .. {t.scores[-1]:.4f}",
        f"scores of the data: weighted mean {m:.4f}, SD {sd:.4f} (target 0 and 1)",
    ]
