"""Discontinuity orientations, stereonets, sets and kinematic analysis
(JT01-JT05). Coordinates: x east, y north, z up; azimuths clockwise from
north; planes by dip / dip direction (degrees).

Input and conversion (JT01)
    dip/dip direction; strike/dip by the right-hand rule (dip direction =
    strike + 90); oriented core alpha/beta with the hole trend/plunge at the
    depth. alpha: angle between core axis and the plane; beta: measured
    clockwise looking down the hole from the top-of-core reference line to
    the down-hole end of the ellipse. Then n = sin(alpha) a - cos(alpha) d,
    a the down-hole axis, d = t cos(beta) + (a x t) sin(beta), t the
    top-of-core direction. Users with a bottom-of-core reference add 180 to
    beta.

Stereonet (JT02)
    Lower hemisphere, equal-area (Schmidt, r = sqrt(2) sin(theta/2)) or
    equal-angle (Wulff, r = tan(theta/2)), theta the angle from vertical.
    Poles, great circles, density contours, friction cone, daylight
    envelope; PNG or PDF.

Density and sets (JT03)
    Pole density by the 1 % counting circle (cone of half angle
    acos(0.99) = 8.11 deg covers 1 % of the hemisphere), in % per 1 % area.
    Sets: axial spherical k-means with the user's set count (or the
    user's seed orientations), each with the mean pole, Fisher K =
    (N - 1) / (N - R) and the 95 % cone of confidence
    acos(1 - (N - R)/R ((1/0.05)^(1/(N-1)) - 1)).

Terzaghi (JT04)
    Weight 1 / |cos(delta)|, delta between pole and scanline/borehole, capped
    at the user's maximum weight.

Kinematics (JT05, Markland tests with lateral limits)
    planar sliding: dip > phi, dip < slope dip, |dipdir - slope dipdir| <=
    lateral limit; wedge sliding: intersection plunge > phi and < the slope's
    apparent dip along the intersection trend, trend within the lateral
    limit of the slope dip direction; flexural toppling (Goodman and Bray):
    dip >= (90 - slope dip) + phi with dip direction within the lateral limit
    of the slope dip direction + 180. Results are counts and % of planes or
    plane pairs (weights applied when given).
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from minecore._core import MineCoreError

Floats = npt.NDArray[np.float64]
COUNT_CONE = math.degrees(math.acos(0.99))  # 1 % of the hemisphere


class GeotechError(MineCoreError):
    """Invalid orientation data or analysis input."""


# -- orientation algebra ---------------------------------------------------------------------


def _dir(trend: Floats, plunge: Floats) -> Floats:
    """Unit vector from trend/plunge (plunge positive downwards)."""
    t, p = np.radians(trend), np.radians(plunge)
    return np.column_stack([np.sin(t) * np.cos(p), np.cos(t) * np.cos(p), -np.sin(p)])


def poles(dip: Floats, dipdir: Floats) -> Floats:
    """Lower-hemisphere pole unit vectors of planes."""
    dip, dipdir = np.asarray(dip, np.float64), np.asarray(dipdir, np.float64)
    if (dip < 0).any() or (dip > 90).any():
        raise GeotechError("dip must be between 0 and 90 degrees")
    return _dir((dipdir + 180) % 360, 90 - dip)


def trend_plunge(v: Floats) -> tuple[Floats, Floats]:
    """Lower-hemisphere trend/plunge of axes (sign ignored)."""
    v = np.atleast_2d(np.asarray(v, np.float64))
    v = np.where(v[:, 2:3] > 0, -v, v)
    v = v / np.linalg.norm(v, axis=1)[:, None]
    plunge = np.degrees(np.arcsin(np.clip(-v[:, 2], -1, 1)))
    trend = np.degrees(np.arctan2(v[:, 0], v[:, 1])) % 360
    return trend, plunge


def planes_from_poles(p: Floats) -> tuple[Floats, Floats]:
    """Dip and dip direction of planes with these normals."""
    trend, plunge = trend_plunge(p)
    return 90 - plunge, (trend + 180) % 360


def from_strike(strike: Floats, dip: Floats) -> tuple[Floats, Floats]:
    """Right-hand-rule strike/dip to dip/dip direction."""
    return np.asarray(dip, np.float64), (np.asarray(strike, np.float64) + 90) % 360


def from_alpha_beta(
    alpha: Floats, beta: Floats, hole_trend: Floats, hole_plunge: Floats
) -> tuple[Floats, Floats]:
    """Oriented core alpha/beta (see module text) to dip/dip direction."""
    alpha, beta = np.radians(alpha), np.radians(beta)
    hole_plunge = np.asarray(hole_plunge, np.float64)
    if (hole_plunge >= 90).any() or (hole_plunge <= 0).any():
        raise GeotechError("alpha/beta needs an inclined hole (0 < plunge < 90)")
    a = _dir(hole_trend, hole_plunge)
    t = _dir(hole_trend, hole_plunge - 90)  # top of core: up, in the vertical plane
    d = t * np.cos(beta)[:, None] + np.cross(a, t) * np.sin(beta)[:, None]
    n = a * np.sin(alpha)[:, None] - d * np.cos(alpha)[:, None]
    return planes_from_poles(n)


# -- reading ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Discontinuities:
    dip: Floats
    dipdir: Floats
    weight: Floats
    label: list[str]

    def __len__(self) -> int:
        return len(self.dip)

    @property
    def poles(self) -> Floats:
        return poles(self.dip, self.dipdir)


def read_csv(path: str | Path, fmt: str = "dip-dipdir") -> Discontinuities:
    """Rows: ``dip,dipdir[,label]``; ``strike,dip[,label]`` (fmt strike-dip);
    ``alpha,beta,hole_trend,hole_plunge[,label]`` (fmt alpha-beta). Header and
    comment lines are skipped."""
    rows = []
    for raw in Path(path).read_text(encoding="utf-8-sig").splitlines():
        cells = [c.strip() for c in raw.replace(";", ",").replace("\t", ",").split(",")]
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        need = 4 if fmt == "alpha-beta" else 2
        try:
            nums = [float(c) for c in cells[:need]]
        except ValueError:
            continue
        rows.append((nums, cells[need] if len(cells) > need else ""))
    if not rows:
        raise GeotechError(f"{Path(path).name}: no orientation rows")
    a = np.array([r[0] for r in rows])
    labels = [r[1] for r in rows]
    if fmt == "dip-dipdir":
        dip, dd = a[:, 0], a[:, 1] % 360
    elif fmt == "strike-dip":
        dip, dd = from_strike(a[:, 0], a[:, 1])
    elif fmt == "alpha-beta":
        dip, dd = from_alpha_beta(a[:, 0], a[:, 1], a[:, 2], a[:, 3])
    else:
        raise GeotechError(f"unknown format {fmt!r}")
    poles(dip, dd)  # validates
    return Discontinuities(dip, dd, np.ones(len(dip)), labels)


def terzaghi(d: Discontinuities, trend: float, plunge: float, max_weight: float) -> Floats:
    """Terzaghi weights for a scanline/borehole of this trend/plunge."""
    if max_weight < 1:
        raise GeotechError("the maximum Terzaghi weight must be >= 1")
    line = _dir(np.array([trend]), np.array([plunge]))[0]
    c = np.abs(d.poles @ line)
    return np.asarray(np.minimum(1 / np.maximum(c, 1e-12), max_weight), np.float64)


# -- density and sets --------------------------------------------------------------------------


def density(p: Floats, grid: Floats, weights: Floats | None = None) -> Floats:
    """% of (weighted) poles per 1 % area at each grid direction (axial)."""
    w = np.ones(len(p)) if weights is None else np.asarray(weights, np.float64)
    c = np.abs(grid @ p.T) >= math.cos(math.radians(COUNT_CONE))
    return 100 * (c * w).sum(axis=1) / w.sum()


@dataclass(frozen=True)
class JointSet:
    name: str
    dip: float
    dipdir: float
    n: int
    fisher_k: float
    cone95: float  # degrees
    members: npt.NDArray[np.int64]


def _fisher(p: Floats) -> tuple[Floats, float, float, float]:
    n = len(p)
    # Align signs to the principal axis, then the resultant.
    _, vec = np.linalg.eigh(p.T @ p)
    axis = vec[:, -1]
    q = np.where((p @ axis)[:, None] < 0, -p, p)
    s = q.sum(axis=0)
    r = float(np.linalg.norm(s))
    mean = s / r
    if n < 2 or n - r <= 1e-12:
        return mean, math.inf, 0.0, r
    k = (n - 1) / (n - r)
    arg = 1 - (n - r) / r * ((1 / 0.05) ** (1 / (n - 1)) - 1)
    cone = math.degrees(math.acos(max(-1.0, min(1.0, arg))))
    return mean, k, cone, r


def find_sets(  # noqa: PLR0912 - seeds, peaks and the k-means loop
    d: Discontinuities,
    count: int,
    *,
    seeds: Sequence[tuple[float, float]] | None = None,
    max_angle: float = 90.0,
    iterations: int = 100,
) -> list[JointSet]:
    """Axial spherical k-means. ``seeds``: (dip, dipdir) per set; else the
    densest poles are used. Poles further than ``max_angle`` from every set
    centre are left unassigned."""
    p = d.poles
    if not 1 <= count <= len(p):
        raise GeotechError("set count must be between 1 and the number of planes")
    if seeds:
        if len(seeds) != count:
            raise GeotechError("give one seed per set")
        centres = poles(np.array([s[0] for s in seeds]), np.array([s[1] for s in seeds]))
    else:
        dens = density(p, p, d.weight)
        picked: list[Floats] = []
        for i in np.argsort(-dens):
            if all(abs(p[i] @ c) < math.cos(math.radians(2 * COUNT_CONE)) for c in picked):
                picked.append(p[i])
            if len(picked) == count:
                break
        if len(picked) < count:
            raise GeotechError("could not find that many separate density peaks")
        centres = np.array(picked)
    cos_lim = math.cos(math.radians(max_angle))
    label = np.full(len(p), -1)
    for _ in range(iterations):
        dots = np.abs(p @ centres.T)
        new = np.where(dots.max(axis=1) >= cos_lim, dots.argmax(axis=1), -1)
        for k in range(count):
            m = new == k
            if m.any():
                centres[k] = _fisher(p[m])[0]
        if (new == label).all():
            break
        label = new
    sets = []
    for k in range(count):
        idx = np.flatnonzero(label == k)
        if not len(idx):
            continue
        mean, fk, cone, _ = _fisher(p[idx])
        dip, dd = planes_from_poles(mean[None, :])
        sets.append(JointSet(f"J{k + 1}", float(dip[0]), float(dd[0]), len(idx), fk, cone, idx))
    return sets


# -- kinematics ---------------------------------------------------------------------------------


def _angdiff(a: Floats, b: float) -> Floats:
    return np.abs((np.asarray(a, np.float64) - b + 180) % 360 - 180)


@dataclass(frozen=True)
class Kinematics:
    planar: int
    planar_pct: float
    wedge: int
    wedge_pct: float
    toppling: int
    toppling_pct: float
    planes: int
    pairs: int


def kinematic(
    d: Discontinuities,
    *,
    slope_dip: float,
    slope_dipdir: float,
    friction: float,
    lateral_limit: float,
) -> Kinematics:
    if not 0 < slope_dip <= 90 or not 0 <= friction < 90 or not 0 < lateral_limit <= 90:
        raise GeotechError("slope dip 0-90, friction 0-90, lateral limit 0-90 degrees")
    w = d.weight
    dip, dd = d.dip, d.dipdir
    planar = (dip > friction) & (dip < slope_dip) & (_angdiff(dd, slope_dipdir) <= lateral_limit)
    topple = (dip >= 90 - slope_dip + friction) & (
        _angdiff(dd, (slope_dipdir + 180) % 360) <= lateral_limit
    )
    # Wedges: intersection lines of every pair of planes.
    n = d.poles
    i, j = np.triu_indices(len(n), 1)
    line = np.cross(n[i], n[j])
    ok = np.linalg.norm(line, axis=1) > 1e-9
    i, j, line = i[ok], j[ok], line[ok]
    trend, plunge = trend_plunge(line)
    rel = np.radians(trend - slope_dipdir)
    apparent = np.degrees(np.arctan(math.tan(math.radians(slope_dip)) * np.cos(rel)))
    wedge = (
        (plunge > friction)
        & (np.cos(rel) > 0)
        & (plunge < apparent)
        & (_angdiff(trend, slope_dipdir) <= lateral_limit)
    )
    pw = w[i] * w[j]
    wsum = float(w.sum())
    return Kinematics(
        int(planar.sum()), 100 * float(w[planar].sum()) / wsum,
        int(wedge.sum()), 100 * float(pw[wedge].sum()) / max(float(pw.sum()), 1e-300),
        int(topple.sum()), 100 * float(w[topple].sum()) / wsum,
        len(dip), len(i),
    )  # fmt: skip


# -- stereonet -------------------------------------------------------------------------------


def project(v: Floats, method: str = "equal-area") -> Floats:
    """Plan x, y on the unit net of lower-hemisphere axes."""
    trend, plunge = trend_plunge(v)
    theta = np.radians(90 - plunge)
    if method == "equal-area":
        r = np.sqrt(2) * np.sin(theta / 2)
    elif method == "equal-angle":
        r = np.tan(theta / 2)
    else:
        raise GeotechError("projection must be equal-area or equal-angle")
    t = np.radians(trend)
    return np.column_stack([r * np.sin(t), r * np.cos(t)])


def great_circle(dip: float, dipdir: float, n: int = 181) -> Floats:
    """Lower-hemisphere directions along a plane."""
    s = math.radians(dipdir - 90)
    strike = np.array([math.sin(s), math.cos(s), 0.0])
    down = _dir(np.array([dipdir]), np.array([dip]))[0]
    a = np.linspace(0, np.pi, n)
    return np.outer(np.cos(a), strike) + np.outer(np.sin(a), down)


def small_circle_about_vertical(angle_from_vertical: float, n: int = 361) -> Floats:
    t = np.linspace(0, 2 * np.pi, n)
    a = math.radians(angle_from_vertical)
    return np.column_stack([np.sin(a) * np.sin(t), np.sin(a) * np.cos(t), -np.full(n, np.cos(a))])


def plot_stereonet(  # noqa: PLR0913 - keyword-only drawing options
    path: str | Path,
    d: Discontinuities,
    *,
    sets: Sequence[JointSet] = (),
    method: str = "equal-area",
    contours: bool = True,
    slope: tuple[float, float] | None = None,
    friction: float | None = None,
    title: str = "",
) -> None:
    import matplotlib  # noqa: PLC0415 - heavy import

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure  # noqa: PLC0415

    fig = Figure(figsize=(7, 7))
    ax = fig.add_subplot(1, 1, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    rim = 1.0 if method == "equal-angle" else math.sqrt(2) * math.sin(math.pi / 4)
    t = np.linspace(0, 2 * np.pi, 361)
    ax.plot(rim * np.sin(t), rim * np.cos(t), color="black", lw=1)
    ax.text(0, rim * 1.04, "N", ha="center", va="bottom")
    s = 1 / rim
    if contours and len(d) >= 3:
        g = np.linspace(-1, 1, 81)
        gx, gy = np.meshgrid(g, g)
        rr = np.hypot(gx, gy)
        inside = rr <= 1
        theta = 2 * np.arcsin(np.clip(rr * rim / math.sqrt(2), 0, 1)) if method == "equal-area" \
            else 2 * np.arctan(rr * rim)  # fmt: skip
        tr = np.arctan2(gx, gy)
        vec = np.column_stack([np.sin(theta.ravel()) * np.sin(tr.ravel()),
                               np.sin(theta.ravel()) * np.cos(tr.ravel()),
                               -np.cos(theta.ravel())])  # fmt: skip
        dens = density(d.poles, vec, d.weight).reshape(gx.shape)
        dens[~inside] = np.nan
        cs = ax.contourf(gx / s, gy / s, dens, levels=8, cmap="Blues", alpha=0.8)
        fig.colorbar(cs, ax=ax, shrink=0.6, label="% / 1 % alan")
    xy = project(d.poles, method) / s
    ax.plot(xy[:, 0], xy[:, 1], "k.", ms=4)
    for js in sets:
        gc = project(great_circle(js.dip, js.dipdir), method) / s
        ax.plot(gc[:, 0], gc[:, 1], lw=1.5)
        pp = project(poles(np.array([js.dip]), np.array([js.dipdir])), method)[0] / s
        ax.text(pp[0], pp[1], f" {js.name} {js.dip:.0f}/{js.dipdir:03.0f}", fontsize=9)
    if slope is not None:
        gc = project(great_circle(*slope), method) / s
        ax.plot(gc[:, 0], gc[:, 1], "r-", lw=2)
    if friction is not None:
        fc = project(small_circle_about_vertical(90 - friction), method) / s
        ax.plot(fc[:, 0], fc[:, 1], "r--", lw=1)
    ax.set_title(title or f"{len(d)} süreksizlik, alt yarıküre, "
                 f"{'eş alan' if method == 'equal-area' else 'eş açı'}")  # fmt: skip
    fig.savefig(Path(path), dpi=150)


def write_sets_csv(sets: Sequence[JointSet], path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["set", "dip", "dipdir", "n", "fisher_k", "cone95_deg"])
        for s in sets:
            w.writerow([s.name, f"{s.dip:.1f}", f"{s.dipdir:.1f}", s.n, f"{s.fisher_k:.1f}",
                        f"{s.cone95:.1f}"])  # fmt: skip
