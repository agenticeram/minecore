"""Variogram map and direction of greatest continuity (catalogue JK28).

Variogram map: every pair separation h is projected on the two axes of a
plane, either horizontal (east, north) or vertical along a user azimuth
(along strike, up); pairs farther than a user thickness from the plane
are left out. Separations are binned into square cells of a user size,
-n..n cells per axis; each pair is counted at h and at -h so the map is
symmetric. Each cell holds the semivariogram 0.5 mean (v_i - v_j)^2 and
its pair count. Low values in elongated shapes show the anisotropy.

Direction search: for azimuths in a user step over 0-180 degrees (the
horizontal plane) the directional semivariogram is averaged, pair
weighted, over the lags 1..m; the azimuth with the lowest value is the
direction of greatest continuity, the highest the least. The ratio of the
two averages is reported as a guide, not as the range anisotropy, which
comes from fitting each direction.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from minecore.estimation.variogram import EstimationError
from minecore.estimation.vgmeasures import _pairs, measured


@dataclass(frozen=True)
class VgMap:
    plane: str  # "horizontal" or "vertical az <a>"
    cell: float
    ncells: int
    gamma: np.ndarray  # (2n+1) x (2n+1), rows = second axis (north / up)
    pairs: np.ndarray
    axes: tuple[str, str]


def _plane_axes(vertical_azimuth: float | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if vertical_azimuth is None:
        return np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    a = math.radians(vertical_azimuth)
    u = np.array([math.sin(a), math.cos(a), 0.0])
    return u, np.array([0, 0, 1.0]), np.array([math.cos(a), -math.sin(a), 0.0])


def vgmap(  # noqa: PLR0913
    xyz: np.ndarray,
    values: np.ndarray,
    cell: float,
    ncells: int,
    *,
    vertical_azimuth: float | None = None,
    thickness: float | None = None,
    max_pairs: int = 5_000_000,
    seed: int = 0,
) -> VgMap:
    if not (cell > 0 and ncells >= 1):
        raise EstimationError("cell must be > 0 and ncells >= 1")
    ok = np.isfinite(values) & np.isfinite(xyz).all(axis=1)
    p, v = xyz[ok], values[ok]
    if v.size < 2:
        raise EstimationError("a variogram map needs at least two samples")
    i, j = _pairs(p, None, max_pairs, seed)
    h = p[j] - p[i]
    u, w, nrm = _plane_axes(vertical_azimuth)
    du, dw = h @ u, h @ w
    keep = np.ones(du.size, dtype=bool)
    if thickness is not None:
        keep &= np.abs(h @ nrm) <= thickness
    iu = np.rint(du / cell).astype(np.int64)
    iw = np.rint(dw / cell).astype(np.int64)
    keep &= (np.abs(iu) <= ncells) & (np.abs(iw) <= ncells) & ((iu != 0) | (iw != 0))
    iu, iw = iu[keep], iw[keep]
    sq = 0.5 * (v[j[keep]] - v[i[keep]]) ** 2
    size = 2 * ncells + 1
    # each pair at h and at -h
    rows = np.r_[iw, -iw] + ncells
    cols = np.r_[iu, -iu] + ncells
    flat = rows * size + cols
    cnt = np.bincount(flat, minlength=size * size).reshape(size, size)
    tot = np.bincount(flat, np.r_[sq, sq], minlength=size * size).reshape(size, size)
    with np.errstate(invalid="ignore", divide="ignore"):
        gamma = tot / cnt
    plane = "horizontal" if vertical_azimuth is None else f"vertical az {vertical_azimuth:g}"
    axes = ("east", "north") if vertical_azimuth is None else (f"along {vertical_azimuth:g}", "up")
    return VgMap(plane, cell, ncells, gamma, cnt.astype(np.int64), axes)


@dataclass(frozen=True)
class DirectionScan:
    azimuths: np.ndarray
    mean_gamma: np.ndarray
    pairs: np.ndarray
    best: float  # greatest continuity
    worst: float
    ratio: float  # worst / best mean gamma


def direction_scan(  # noqa: PLR0913
    xyz: np.ndarray,
    values: np.ndarray,
    lag: float,
    nlags: int,
    *,
    step: float = 15.0,
    tolerance_deg: float = 22.5,
    bandwidth: float | None = None,
    dip: float = 0.0,
    min_pairs: int = 30,
) -> DirectionScan:
    if not 0 < step <= 90:
        raise EstimationError("step must be in (0, 90] degrees")
    az = np.arange(0.0, 180.0, step)
    mg = np.full(az.size, math.nan)
    npairs = np.zeros(az.size, dtype=np.int64)
    for k, a in enumerate(az):
        m = measured(xyz, values, lag, nlags, azimuth=float(a), dip=dip,
                     tolerance_deg=tolerance_deg, bandwidth=bandwidth)  # fmt: skip
        good = m.pairs > 0
        npairs[k] = int(m.pairs.sum())
        if npairs[k] >= min_pairs:
            mg[k] = float(np.average(m.value[good], weights=m.pairs[good]))
    if not np.isfinite(mg).any():
        raise EstimationError("no direction has enough pairs; widen the tolerance or lag")
    b, w = int(np.nanargmin(mg)), int(np.nanargmax(mg))
    ratio = mg[w] / mg[b] if mg[b] > 0 else math.inf
    return DirectionScan(az, mg, npairs, float(az[b]), float(az[w]), float(ratio))


def report(m: VgMap, scan: DirectionScan | None) -> list[str]:
    n = m.ncells
    lines = [
        f"variogram map, {m.plane} plane, cell {m.cell:g}, {n} cells each way; "
        f"pairs used {int(m.pairs.sum()) // 2}",
    ]
    if scan is not None:
        lines += ["", f"  {'azimuth':>8} {'pairs':>8} {'mean gamma':>12}"]
        for a, c, g in zip(scan.azimuths, scan.pairs, scan.mean_gamma, strict=True):
            lines.append(f"  {a:8.4g} {c:8d} {g:12.6g}" if math.isfinite(g)
                         else f"  {a:8.4g} {c:8d} {'-':>12}")  # fmt: skip
        lines += [
            "",
            f"greatest continuity: azimuth {scan.best:g}; least: {scan.worst:g}; "
            f"mean gamma ratio {scan.ratio:.3g}",
        ]
    return lines


def write_map(m: VgMap, path: str | Path) -> None:
    n = m.ncells
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([f"h_{m.axes[0]}", f"h_{m.axes[1]}", "pairs", "gamma"])
        for r in range(2 * n + 1):
            for c in range(2 * n + 1):
                if m.pairs[r, c]:
                    w.writerow([f"{(c - n) * m.cell:.6g}", f"{(r - n) * m.cell:.6g}",
                                m.pairs[r, c], f"{m.gamma[r, c]:.8g}"])  # fmt: skip


def plot(m: VgMap, scan: DirectionScan | None, path: str | Path) -> None:
    import matplotlib  # noqa: PLC0415 - heavy import

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure  # noqa: PLC0415

    fig = Figure(figsize=(8, 11 if scan is not None else 7))
    ax = fig.add_subplot(2 if scan is not None else 1, 1, 1)
    ext = (m.ncells + 0.5) * m.cell
    im = ax.imshow(np.ma.masked_invalid(m.gamma), origin="lower", cmap="viridis",
                   extent=(-ext, ext, -ext, ext))  # fmt: skip
    fig.colorbar(im, ax=ax, shrink=0.8, label="semivariogram")
    if scan is not None:
        for a, style in ((scan.best, "w-"), (scan.worst, "r--")):
            t = math.radians(a)
            sx, sy = ext * math.sin(t), ext * math.cos(t)
            ax.plot([-sx, sx], [-sy, sy], style, lw=1)
    ax.set_xlabel(f"h {m.axes[0]}")
    ax.set_ylabel(f"h {m.axes[1]}")
    ax.set_aspect("equal")
    ax.set_title(f"variogram map, {m.plane} plane (white = greatest continuity)", fontsize=9)
    if scan is not None:
        ax = fig.add_subplot(2, 1, 2)
        ax.plot(scan.azimuths, scan.mean_gamma, "o-")
        ax.set_xlabel("azimuth, degrees")
        ax.set_ylabel("mean semivariogram over the lags")
        ax.set_title("direction search", fontsize=9)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(path), dpi=110)
