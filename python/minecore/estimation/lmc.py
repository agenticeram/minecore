"""Linear model of coregionalisation fitted to direct and cross variograms
(catalogue JK28).

The model is Gamma(h) = sum_k B_k g_k(h): a matrix of variograms built
from basic structures g_k (nugget, spherical, exponential, gaussian with
unit sill and user ranges) and one coregionalisation matrix B_k per
structure. Every B_k must be positive semi-definite for the model to be
valid in cokriging.

The B_k are fitted by the iterative weighted least squares of Goulard and
Voltz (1992): each B_k in turn is the weighted least squares solution
given the others, then projected on the positive semi-definite matrices
by setting negative eigenvalues to zero. Weights are the pair counts of
the lag classes. Structure types and ranges are user inputs (from the
direct variograms); only the sills are fitted.

The experimental variograms are one direction (or omnidirectional). The
structure ranges may be anisotropic: the lag vector of each class is its
mean distance along the experimental direction, reduced with each
structure's ellipsoid. Omnidirectional variograms need isotropic ranges.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from minecore.estimation.crossvg import CrossVariograms
from minecore.estimation.variogram import (
    Ellipsoid,
    EstimationError,
    ModelType,
    Structure,
    VariogramModel,
)

NUGGET = "nugget"


@dataclass(frozen=True)
class Basic:
    """A unit-sill basic structure; ``type`` is ``nugget`` or a ModelType value."""

    type: str
    ranges: Ellipsoid | None = None

    def __post_init__(self) -> None:
        if self.type != NUGGET:
            ModelType(self.type)
            if self.ranges is None:
                raise EstimationError(f"structure {self.type} needs a range")

    def values(self, lags: np.ndarray) -> np.ndarray:
        """g(h) for lag vectors of shape (n, 3)."""
        dist = np.linalg.norm(lags, axis=-1)
        if self.type == NUGGET:
            return np.where(dist > 0, 1.0, 0.0)
        assert self.ranges is not None
        s = Structure(ModelType(self.type), 1.0, self.ranges)
        return np.asarray(s.gamma_reduced(self.ranges.reduce(lags)), dtype=float)

    def label(self) -> str:
        if self.ranges is None:
            return NUGGET
        r = self.ranges
        if r.major == r.semi == r.minor:
            return f"{self.type} {r.major:g}"
        return f"{self.type} {r.major:g}/{r.semi:g}/{r.minor:g}"


def parse_structure(text: str, angles: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> Basic:
    """``nugget``, ``spherical:120`` or ``spherical:120/80/20`` (major/semi/minor)."""
    t = text.strip().lower()
    if t == NUGGET:
        return Basic(NUGGET)
    kind, _, rng = t.partition(":")
    if not rng:
        raise EstimationError(f"structure {text!r}: write type:range, e.g. spherical:120")
    try:
        r = [float(x) for x in rng.split("/")]
    except ValueError as exc:
        raise EstimationError(f"structure {text!r}: ranges must be numbers") from exc
    if len(r) == 1:
        r = r * 3
    if len(r) != 3:
        raise EstimationError(f"structure {text!r}: give one range or major/semi/minor")
    try:
        mt = ModelType(kind)
    except ValueError as exc:
        names = ", ".join(m.value for m in ModelType)
        raise EstimationError(f"structure type must be nugget, {names}") from exc
    return Basic(mt.value, Ellipsoid(r[0], r[1], r[2], *angles))


@dataclass(frozen=True)
class LMC:
    names: tuple[str, ...]
    structures: tuple[Basic, ...]
    matrices: np.ndarray  # (K, p, p)
    wsse: float
    iterations: int

    def gamma(self, lags: np.ndarray) -> np.ndarray:
        """Model matrix (p, p, n) at lag vectors (n, 3)."""
        g = np.stack([s.values(lags) for s in self.structures])  # (K, n)
        return np.asarray(np.einsum("kab,kn->abn", self.matrices, g), dtype=float)

    def direct_model(self, a: int) -> VariogramModel:
        nug = 0.0
        parts = []
        for s, b in zip(self.structures, self.matrices, strict=True):
            if s.type == NUGGET:
                nug += float(b[a, a])
            elif s.ranges is not None:
                parts.append(Structure(ModelType(s.type), float(b[a, a]), s.ranges))
        return VariogramModel(nug, tuple(parts))

    def to_json(self) -> dict[str, object]:
        return {
            "kind": "linear model of coregionalisation",
            "variables": list(self.names),
            "structures": [
                {
                    "type": s.type,
                    "ranges": None if s.ranges is None
                    else [s.ranges.major, s.ranges.semi, s.ranges.minor],
                    "angles": None if s.ranges is None
                    else [s.ranges.azimuth, s.ranges.dip, s.ranges.rake],
                    "matrix": b.tolist(),
                }
                for s, b in zip(self.structures, self.matrices, strict=True)
            ],
            "direct_models": {
                n: self.direct_model(a).to_json() for a, n in enumerate(self.names)
            },
        }  # fmt: skip


def psd_project(m: np.ndarray) -> np.ndarray:
    """Nearest positive semi-definite matrix (Frobenius): negative eigenvalues set to 0."""
    sym = 0.5 * (m + m.T)
    w, v = np.linalg.eigh(sym)
    return np.asarray((v * np.maximum(w, 0.0)) @ v.T, dtype=float)


def direction_vector(azimuth: float | None, dip: float) -> np.ndarray | None:
    if azimuth is None:
        return None
    az, dp = math.radians(azimuth), math.radians(dip)
    return np.array([math.sin(az) * math.cos(dp), math.cos(az) * math.cos(dp), -math.sin(dp)])


def fit_lmc(
    cv: CrossVariograms,
    structures: Sequence[Basic],
    *,
    direction: np.ndarray | None = None,
    max_iter: int = 1000,
    tol: float = 1e-10,
) -> LMC:
    """Goulard-Voltz fit of the B_k to ``cv`` (weights = pairs per lag class)."""
    if not structures:
        raise EstimationError("give at least one structure")
    if direction is None:
        for s in structures:
            r = s.ranges
            if r is not None and not (r.major == r.semi == r.minor):
                raise EstimationError("anisotropic ranges need a directional variogram (azimuth)")
        u = np.array([0.0, 1.0, 0.0])
    else:
        u = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    ok = (cv.pairs > 0) & np.isfinite(cv.gamma).all(axis=(0, 1))
    if ok.sum() < len(structures):
        raise EstimationError("fewer lag classes with pairs than structures to fit")
    obs = cv.gamma[:, :, ok]  # (p, p, n)
    w = cv.pairs[ok].astype(float)
    lags = cv.mean_distance[ok][:, None] * u[None, :]
    g = np.stack([s.values(lags) for s in structures])  # (K, n)
    den = (w * g**2).sum(axis=1)
    if np.any(den <= 0):
        raise EstimationError("a structure is zero at every lag; check its range")
    k_count, p = len(structures), len(cv.names)
    b = np.repeat(psd_project(cv.covariance)[None] / k_count, k_count, axis=0)
    it = 0
    for it in range(1, max_iter + 1):  # noqa: B007 - the count is reported
        change = 0.0
        for k in range(k_count):
            others = np.einsum("lab,ln->abn", np.delete(b, k, axis=0), np.delete(g, k, axis=0))
            resid = obs - others
            new = psd_project((resid * (w * g[k])).sum(axis=2) / den[k])
            change = max(change, float(np.abs(new - b[k]).max()))
            b[k] = new
        if change <= tol * max(1.0, float(np.abs(cv.covariance).max())):
            break
    model = np.einsum("kab,kn->abn", b, g)
    wsse = float((w * (model - obs) ** 2).sum())
    assert b.shape == (k_count, p, p)
    return LMC(cv.names, tuple(structures), b, wsse, it)


def report(m: LMC, cv: CrossVariograms, direction: np.ndarray | None) -> list[str]:
    lines = [f"linear model of coregionalisation, {len(m.structures)} structures, "
             f"{len(m.names)} variables; Goulard-Voltz, {m.iterations} iterations, "
             f"weighted SSE {m.wsse:.6g}"]  # fmt: skip
    width = max(10, *(len(n) + 1 for n in m.names))
    for s, b in zip(m.structures, m.matrices, strict=True):
        eig = np.linalg.eigvalsh(b)
        lines += ["", f"{s.label()}: (eigenvalues {', '.join(f'{e:.4g}' for e in eig)})",
                  " " * (width + 2) + "".join(f"{n:>{width}}" for n in m.names)]  # fmt: skip
        for a, name in enumerate(m.names):
            lines.append(f"  {name:<{width}}" + "".join(f"{b[a, c]:>{width}.5g}"
                                                       for c in range(len(m.names))))  # fmt: skip
    u = np.array([0.0, 1.0, 0.0]) if direction is None else direction / np.linalg.norm(direction)
    ok = cv.pairs > 0
    fit = m.gamma(cv.mean_distance[ok][:, None] * u[None, :])
    p = len(m.names)
    combos = [(a, c) for a in range(p) for c in range(a, p)]
    heads = " ".join(f"{m.names[a] + '-' + m.names[c] + ' exp/fit':>22}" for a, c in combos)
    lines += ["", f"  {'h':>8} {heads}"]
    for n, d in enumerate(cv.mean_distance[ok]):
        cells = " ".join(f"{cv.gamma[a, c, ok][n]:>10.4g} {fit[a, c, n]:>10.4g} "
                         for a, c in combos)  # fmt: skip
        lines.append(f"  {d:8.4g} {cells}")
    return lines


def write_json(m: LMC, path: str | Path) -> list[Path]:
    """The LMC JSON plus one ``<stem>_<variable>.json`` direct model per variable
    (the variogram model format used by kriging and KNA). Returns the paths."""
    out = Path(path)
    out.write_text(json.dumps(m.to_json(), indent=2), encoding="utf-8")
    paths = [out]
    for a, name in enumerate(m.names):
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
        q = out.with_name(f"{out.stem}_{safe}.json")
        q.write_text(json.dumps(m.direct_model(a).to_json(), indent=2), encoding="utf-8")
        paths.append(q)
    return paths


def plot(m: LMC, cv: CrossVariograms, direction: np.ndarray | None, path: str | Path) -> None:
    import matplotlib  # noqa: PLC0415 - heavy import

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure  # noqa: PLC0415

    p = len(m.names)
    u = np.array([0.0, 1.0, 0.0]) if direction is None else direction / np.linalg.norm(direction)
    ok = cv.pairs > 0
    top = float(np.nanmax(cv.mean_distance[ok])) * 1.05 if ok.any() else 1.0
    hh = np.linspace(top / 200, top, 200)
    fit = m.gamma(hh[:, None] * u[None, :])
    fig = Figure(figsize=(2.6 * p + 1, 2.3 * p + 0.6))
    for a in range(p):
        for c in range(p):
            ax = fig.add_subplot(p, p, a * p + c + 1)
            if c < a:
                ax.axis("off")
                continue
            ax.plot(cv.mean_distance[ok], cv.gamma[a, c, ok], "o", ms=3)
            ax.plot(hh, fit[a, c], "-", lw=1.2)
            ax.axhline(0.0, color="black", lw=0.4)
            ax.set_title(m.names[a] if a == c else f"{m.names[a]} x {m.names[c]}", fontsize=8)
            ax.tick_params(labelsize=6)
            ax.grid(True, alpha=0.3)
    fig.suptitle("linear model of coregionalisation (points: experimental)", fontsize=9)
    fig.tight_layout()
    fig.savefig(str(path), dpi=110)
