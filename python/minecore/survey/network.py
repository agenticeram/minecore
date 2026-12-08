"""Survey computations: COGO, traverses and least-squares network adjustment
(catalogue OC02, OC03).

Conventions (Turkish and most European surveying practice): Y is easting, X
is northing; a bearing (semt) runs clockwise from grid north, so the bearing
from A to B is ``atan2(Yb - Ya, Xb - Xa)``. Angles are read and written in
gon (400 gon to the circle, accuracies in cc = 0.0001 gon) or in decimal
degrees (accuracies in arc seconds); the user chooses. Distances are
horizontal grid distances in metres (reduce slope distances and apply the
scale factor before use).

COGO
    ``bearing_distance``, ``polar`` (kutupsal nokta), ``forward_intersection``
    (önden kestirme, two bearings), ``resection`` (geriden kestirme, three
    directions at the new point; Tienstra's formula).

Traverse (poligon)
    A traverse from a known station with a known backsight to a known
    station with a known foresight (a closed loop when both ends are the
    same). Clockwise angles measured from the back station to the forward
    station. The angular misclosure is spread equally over the angles, the
    coordinate misclosure in proportion to the leg lengths (compass rule,
    Bowditch) or to the coordinate differences (transit rule). Allowed
    misclosures are the user's; MineCore only reports.

Network adjustment
    Gauss-Markov least squares in two dimensions with direction sets (one
    orientation unknown per station), distances and bearings; fixed control
    points. Gauss-Newton iterations from approximate coordinates found
    automatically (oriented polar points, intersections, Tienstra
    resections) or given by the user. Results: coordinates, a-posteriori
    standard deviation of unit weight with the chi-square global test,
    residuals, redundancy numbers, Baarda w-test statistics (data snooping),
    standard and 95 % error ellipses. Significance levels are user inputs.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
from scipy import stats

from minecore._core import MineCoreError

Floats = npt.NDArray[np.float64]
AngleUnit = Literal["gon", "deg"]
Point = tuple[float, float]  # (Y east, X north)
TWO_PI = 2.0 * math.pi


class SurveyError(MineCoreError):
    """Invalid survey data or a computation that cannot be done."""


# -- angles -----------------------------------------------------------------------------


def to_rad(value: float, unit: AngleUnit) -> float:
    return value * math.pi / (200.0 if unit == "gon" else 180.0)


def from_rad(value: float, unit: AngleUnit) -> float:
    return value * (200.0 if unit == "gon" else 180.0) / math.pi


def sigma_to_rad(value: float, unit: AngleUnit) -> float:
    """Angular accuracy: cc for gon, arc seconds for degrees."""
    return to_rad(value * 1e-4, "gon") if unit == "gon" else to_rad(value / 3600.0, "deg")


def sigma_from_rad(value: float, unit: AngleUnit) -> float:
    return from_rad(value, "gon") * 1e4 if unit == "gon" else from_rad(value, "deg") * 3600.0


def _norm(a: float) -> float:
    return a % TWO_PI


def _wrap(a: float) -> float:
    """Into (-pi, pi]."""
    return (a + math.pi) % TWO_PI - math.pi


# -- COGO ---------------------------------------------------------------------------------


def bearing_distance(a: Point, b: Point) -> tuple[float, float]:
    """Bearing (radians, clockwise from north) and horizontal distance a -> b."""
    dy, dx = b[0] - a[0], b[1] - a[1]
    d = math.hypot(dy, dx)
    if d == 0:
        raise SurveyError("the two points coincide")
    return _norm(math.atan2(dy, dx)), d


def polar(station: Point, bearing: float, distance: float) -> Point:
    """Point at a bearing (radians) and distance from a station."""
    return station[0] + distance * math.sin(bearing), station[1] + distance * math.cos(bearing)


def forward_intersection(a: Point, t_a: float, b: Point, t_b: float) -> Point:
    """Intersection of the rays from a with bearing t_a and from b with bearing t_b."""
    ua = np.array([math.sin(t_a), math.cos(t_a)])
    ub = np.array([math.sin(t_b), math.cos(t_b)])
    m = np.column_stack([ua, -ub])
    det = float(np.linalg.det(m))
    if abs(det) < 1e-9:
        raise SurveyError("the two rays are parallel (no intersection)")
    s = np.linalg.solve(m, np.array(b) - np.array(a))
    if s[0] < 0 or s[1] < 0:
        raise SurveyError("the rays meet behind a station")
    return a[0] + s[0] * ua[0], a[1] + s[0] * ua[1]


def resection(points: Sequence[Point], directions: Sequence[float]) -> Point:
    """Tienstra resection from directions (radians, any common zero) observed at
    the new point to three known points. Fails on the danger circle."""
    if len(points) != 3 or len(directions) != 3:
        raise SurveyError("a resection needs three known points and three directions")
    (a, b, c), (ra, rb, rc) = points, directions
    # Tienstra's labelling: A, B, C clockwise in plan (Y east, X north).
    if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) > 0:
        b, c, rb, rc = c, b, rc, rb
    # angles subtended at P: alpha between B and C, beta between C and A, gamma A and B
    alpha = _norm(rc - rb)
    beta = _norm(ra - rc)
    gamma = _norm(rb - ra)

    def inner(p: Point, q: Point, r: Point) -> float:
        t1, _ = bearing_distance(p, q)
        t2, _ = bearing_distance(p, r)
        return abs(_wrap(t2 - t1))

    big_a, big_b, big_c = inner(a, b, c), inner(b, c, a), inner(c, a, b)
    try:
        ka = 1.0 / (1.0 / math.tan(big_a) - 1.0 / math.tan(alpha))
        kb = 1.0 / (1.0 / math.tan(big_b) - 1.0 / math.tan(beta))
        kc = 1.0 / (1.0 / math.tan(big_c) - 1.0 / math.tan(gamma))
    except ZeroDivisionError:
        raise SurveyError("the new point lies on the danger circle of the three points") from None
    k = ka + kb + kc
    if abs(k) < 1e-12 or not math.isfinite(k):
        raise SurveyError("the new point lies on the danger circle of the three points")
    return (
        (ka * a[0] + kb * b[0] + kc * c[0]) / k,
        (ka * a[1] + kb * b[1] + kc * c[1]) / k,
    )


# -- traverse -----------------------------------------------------------------------------


@dataclass
class TraverseResult:
    stations: list[str]
    coords: dict[str, Point]
    angular_misclosure: float  # radians (measured - expected)
    dy: float  # m, coordinate misclosure before correction
    dx: float
    length: float  # m, total of the legs

    @property
    def linear_misclosure(self) -> float:
        return math.hypot(self.dy, self.dx)

    @property
    def relative(self) -> float:
        """Length / linear misclosure (1 : n), inf when exact."""
        f = self.linear_misclosure
        return math.inf if f == 0 else self.length / f


def traverse(  # noqa: PLR0913, PLR0917 - the traverse definition
    back: Point,
    start: Point,
    stations: Sequence[str],
    angles: Sequence[float],
    distances: Sequence[float],
    end: Point,
    fore: Point,
    *,
    rule: Literal["compass", "transit"] = "compass",
) -> TraverseResult:
    """Connecting (or closed) traverse.

    ``stations``: names of every station from the start to the end, both
    included (n stations, n - 1 legs, n angles). ``angles``: clockwise angle
    at each station from the previous station (the backsight for the first)
    to the next (the foresight for the last), radians. ``distances``: the
    n - 1 horizontal leg lengths."""
    n = len(stations)
    if n < 2 or len(angles) != n or len(distances) != n - 1:
        raise SurveyError("a traverse needs n stations, n angles and n - 1 distances")
    if any(d <= 0 for d in distances):
        raise SurveyError("leg lengths must be positive")
    t, _ = bearing_distance(start, back)
    bearings = []
    for beta in angles:
        t = _norm(t + beta)  # forward bearing at this station
        bearings.append(t)
        t = _norm(t + math.pi)  # back bearing at the next station
    t_end, _ = bearing_distance(end, fore)
    w = _wrap(bearings[-1] - t_end)
    corr = -w / n
    legs = [_norm(bearings[i] + corr * (i + 1)) for i in range(n - 1)]
    dys = np.array([d * math.sin(b) for d, b in zip(distances, legs, strict=True)])
    dxs = np.array([d * math.cos(b) for d, b in zip(distances, legs, strict=True)])
    fy = start[0] + dys.sum() - end[0]
    fx = start[1] + dxs.sum() - end[1]
    dist = np.asarray(distances, np.float64)
    if rule == "compass":
        wy = wx = dist / dist.sum()
    else:
        sy, sx = np.abs(dys).sum(), np.abs(dxs).sum()
        wy = np.abs(dys) / sy if sy > 0 else dist / dist.sum()
        wx = np.abs(dxs) / sx if sx > 0 else dist / dist.sum()
    dys -= fy * wy
    dxs -= fx * wx
    coords = {stations[0]: start}
    y, x = start
    for i in range(n - 1):
        y, x = y + float(dys[i]), x + float(dxs[i])
        coords[stations[i + 1]] = (y, x)
    coords[stations[-1]] = end
    return TraverseResult(list(stations), coords, w, float(fy), float(fx), float(dist.sum()))


# -- network adjustment -----------------------------------------------------------------


@dataclass(frozen=True)
class Observation:
    kind: Literal["dir", "dist", "azi"]
    station: str
    target: str
    value: float  # radians or metres
    sigma: float  # radians or metres
    line: int = 0


@dataclass
class Network:
    known: dict[str, Point] = field(default_factory=dict)
    approx: dict[str, Point] = field(default_factory=dict)
    observations: list[Observation] = field(default_factory=list)
    unit: AngleUnit = "gon"


@dataclass
class Residual:
    obs: Observation
    residual: float  # radians or metres
    redundancy: float
    w: float  # Baarda w-test statistic
    flagged: bool


@dataclass
class Ellipse:
    a: float  # m, semi-major (1 sigma)
    b: float  # m, semi-minor
    bearing: float  # radians, of the major axis, clockwise from north

    @property
    def a95(self) -> float:
        return self.a * math.sqrt(stats.chi2.ppf(0.95, 2))

    @property
    def b95(self) -> float:
        return self.b * math.sqrt(stats.chi2.ppf(0.95, 2))


@dataclass
class AdjustmentResult:
    coords: dict[str, Point]
    sigma_y: dict[str, float]
    sigma_x: dict[str, float]
    ellipses: dict[str, Ellipse]
    orientations: dict[str, float]  # radians
    residuals: list[Residual]
    redundancy: int
    sigma0: float  # a posteriori, unit weight
    chi2: float
    chi2_low: float
    chi2_high: float
    global_ok: bool
    w_critical: float
    iterations: int
    notes: list[str] = field(default_factory=list)


def _approximations(net: Network) -> tuple[dict[str, Point], list[str]]:  # noqa: PLR0912, PLR0915
    pts: dict[str, Point] = {**net.approx, **net.known}
    names = {o.station for o in net.observations} | {o.target for o in net.observations}
    dirs: dict[str, dict[str, float]] = {}
    dists: dict[tuple[str, str], float] = {}
    azis: dict[tuple[str, str], float] = {}
    for o in net.observations:
        if o.kind == "dir":
            dirs.setdefault(o.station, {})[o.target] = o.value
        elif o.kind == "dist":
            dists[(o.station, o.target)] = o.value
            dists.setdefault((o.target, o.station), o.value)
        else:
            azis[(o.station, o.target)] = o.value
    for (s, t), v in list(azis.items()):
        azis.setdefault((t, s), _norm(v + math.pi))
    notes: list[str] = []
    for _ in range(len(names) + 2):
        progress = False
        orient: dict[str, float] = {}
        for s, obs in dirs.items():
            if s in pts:
                for t, r in obs.items():
                    if t in pts and t != s:
                        orient[s] = _norm(bearing_distance(pts[s], pts[t])[0] - r)
                        break

        def bearing(s: str, t: str, orient: dict[str, float] = orient) -> float | None:
            if (s, t) in azis:
                return azis[(s, t)]
            if s in orient and t in dirs.get(s, {}):
                return _norm(orient[s] + dirs[s][t])
            if t in orient and s in dirs.get(t, {}):
                return _norm(orient[t] + dirs[t][s] + math.pi)
            return None

        for p in sorted(names - set(pts)):
            # polar from a known point
            for q in sorted(set(pts)):
                b = bearing(q, p)
                if b is not None and (q, p) in dists:
                    pts[p] = polar(pts[q], b, dists[(q, p)])
                    break
            if p in pts:
                progress = True
                continue
            rays = [(q, bearing(q, p)) for q in sorted(set(pts))]
            rays_ok = [(q, b) for q, b in rays if b is not None]
            done = False
            for i in range(len(rays_ok)):
                for j in range(i + 1, len(rays_ok)):
                    try:
                        pts[p] = forward_intersection(
                            pts[rays_ok[i][0]], rays_ok[i][1], pts[rays_ok[j][0]], rays_ok[j][1]
                        )
                        done = True
                        break
                    except SurveyError:
                        continue
                if done:
                    break
            if done:
                progress = True
                continue
            seen = [(t, r) for t, r in dirs.get(p, {}).items() if t in pts]
            if len(seen) >= 3:
                try:
                    pts[p] = resection([pts[t] for t, _ in seen[:3]], [r for _, r in seen[:3]])
                    progress = True
                except SurveyError as exc:
                    notes.append(f"{p}: {exc}")
        if not progress:
            break
    missing = sorted(names - set(pts))
    if missing:
        raise SurveyError(
            "no approximate coordinates for " + ", ".join(missing) + "; give them with APPROX"
        )
    return pts, notes


def adjust(  # noqa: PLR0912, PLR0915 - one least-squares solution
    net: Network,
    *,
    alpha_global: float = 0.05,
    alpha_w: float = 0.001,
    max_iterations: int = 20,
    tolerance: float = 1e-6,
) -> AdjustmentResult:
    """Least-squares adjustment of a 2D network (see the module text)."""
    if not net.known:
        raise SurveyError("the network needs at least one known (fixed) point")
    if not net.observations:
        raise SurveyError("the network has no observations")
    for o in net.observations:
        if o.sigma <= 0:
            raise SurveyError(f"line {o.line}: the standard deviation must be positive")
        if o.station == o.target:
            raise SurveyError(f"line {o.line}: station and target are the same point")
    pts, notes = _approximations(net)
    free = sorted(p for p in pts if p not in net.known)
    stations = sorted({o.station for o in net.observations if o.kind == "dir"})
    col = {p: 2 * i for i, p in enumerate(free)}
    ocol = {s: 2 * len(free) + i for i, s in enumerate(stations)}
    u = 2 * len(free) + len(stations)
    obs = net.observations
    n = len(obs)
    if n < u:
        raise SurveyError(f"{n} observations for {u} unknowns: the network is not determined")
    p_w = np.array([1.0 / o.sigma**2 for o in obs])
    orient = {}
    for s in stations:
        vals = [
            _wrap(bearing_distance(pts[s], pts[o.target])[0] - o.value - 0.0)
            for o in obs
            if o.kind == "dir" and o.station == s
        ]
        ref = vals[0]
        orient[s] = _norm(ref + float(np.mean([_wrap(v - ref) for v in vals])))
    it = 0
    for it in range(1, max_iterations + 1):  # noqa: B007 - reported
        a = np.zeros((n, u))
        lvec = np.zeros(n)
        for k, o in enumerate(obs):
            ps, pt = pts[o.station], pts[o.target]
            dy, dx = pt[0] - ps[0], pt[1] - ps[1]
            s2 = dy * dy + dx * dx
            dist = math.sqrt(s2)
            if o.kind == "dist":
                gy, gx = dy / dist, dx / dist
                lvec[k] = o.value - dist
            else:
                gy, gx = dx / s2, -dy / s2
                t = math.atan2(dy, dx)
                calc = t - orient[o.station] if o.kind == "dir" else t
                lvec[k] = _wrap(o.value - calc)
                if o.kind == "dir":
                    a[k, ocol[o.station]] = -1.0
            if o.target in col:
                a[k, col[o.target]] += gy
                a[k, col[o.target] + 1] += gx
            if o.station in col:
                a[k, col[o.station]] -= gy
                a[k, col[o.station] + 1] -= gx
        nmat = a.T @ (a * p_w[:, None])
        cond = np.linalg.cond(nmat) if u else 1.0
        if not np.isfinite(cond) or cond > 1e14:
            raise SurveyError(
                "the normal equations are singular: the network has a datum defect or a "
                "point is not fixed by the observations (add control or observations)"
            )
        dxv = np.linalg.solve(nmat, a.T @ (p_w * lvec)) if u else np.zeros(0)
        for p in free:
            c = col[p]
            pts[p] = (pts[p][0] + float(dxv[c]), pts[p][1] + float(dxv[c + 1]))
        for s in stations:
            orient[s] = _norm(orient[s] + float(dxv[ocol[s]]))
        if u == 0 or float(np.abs(dxv[: 2 * len(free)]).max(initial=0.0)) < tolerance:
            break
    else:
        notes.append(f"no convergence after {max_iterations} iterations")
    # residuals at the solution: v = A dx - l with dx = 0 now -> v = -l
    v = -lvec + (a @ dxv if u else 0.0)
    r = n - u
    vpv = float(v @ (p_w * v))
    s0 = math.sqrt(vpv / r) if r > 0 else math.nan
    qxx = np.linalg.inv(nmat) if u else np.zeros((0, 0))
    qll = 1.0 / p_w
    qvv = qll - np.einsum("ij,jk,ik->i", a, qxx, a) if u else qll
    chi = vpv
    lo = float(stats.chi2.ppf(alpha_global / 2, r)) if r > 0 else math.nan
    hi = float(stats.chi2.ppf(1 - alpha_global / 2, r)) if r > 0 else math.nan
    ok = bool(lo <= chi <= hi) if r > 0 else True
    wcrit = float(stats.norm.ppf(1 - alpha_w / 2))
    res = []
    for k, o in enumerate(obs):
        q = max(float(qvv[k]), 0.0)
        red = q * p_w[k]
        w = float(v[k] / math.sqrt(q)) if q > 1e-30 else 0.0
        res.append(Residual(o, float(v[k]), red, w, abs(w) > wcrit and red > 1e-6))
    scale = s0 if r > 0 else 1.0
    sy, sx, ell = {}, {}, {}
    for p in free:
        c = col[p]
        qyy, qxx_, qyx = qxx[c, c], qxx[c + 1, c + 1], qxx[c, c + 1]
        sy[p] = scale * math.sqrt(qyy)
        sx[p] = scale * math.sqrt(qxx_)
        half = (qxx_ + qyy) / 2
        root = math.sqrt(((qxx_ - qyy) / 2) ** 2 + qyx**2)
        theta = 0.5 * math.atan2(2 * qyx, qxx_ - qyy)  # from north towards east
        ell[p] = Ellipse(
            scale * math.sqrt(half + root),
            scale * math.sqrt(max(half - root, 0.0)),
            theta % math.pi,
        )
    if r == 0:
        notes.append("no redundancy: no checks are possible")
    return AdjustmentResult(pts, sy, sx, ell, orient, res, r, s0, chi, lo, hi, ok, wcrit, it, notes)


# -- input file ---------------------------------------------------------------------------


def read_network(
    path: str | Path,
    *,
    unit: AngleUnit = "gon",
    dir_sigma: float = 10.0,
    dist_sigma_mm: float = 3.0,
    dist_ppm: float = 2.0,
) -> Network:
    """Read an observation file (one record per line, spaces, tabs, ; or ,):

        KNOWN  name  Y  X            fixed point
        APPROX name  Y  X            approximate coordinates (optional)
        DIR    station target value [sigma]   direction (gon or degrees)
        DIST   station target metres [sigma_mm]
        AZI    station target value [sigma]   grid bearing

    Direction and bearing sigmas are in cc (gon) or arc seconds (degrees);
    defaults come from the arguments. ``#`` starts a comment."""
    net = Network(unit=unit)
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    for i, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        for sep in (";", "\t", ","):
            line = line.replace(sep, " ")
        f = line.split()
        kind = f[0].upper()
        try:
            if kind in ("KNOWN", "SABIT", "APPROX", "YAKLASIK"):
                pt = (float(f[2]), float(f[3]))
                (net.known if kind in ("KNOWN", "SABIT") else net.approx)[f[1]] = pt
            elif kind in ("DIR", "DOGRULTU"):
                sig = float(f[4]) if len(f) > 4 else dir_sigma
                net.observations.append(
                    Observation(
                        "dir",
                        f[1],
                        f[2],
                        to_rad(float(f[3]), unit) % TWO_PI,
                        sigma_to_rad(sig, unit),
                        i,
                    )
                )
            elif kind in ("AZI", "SEMT"):
                sig = float(f[4]) if len(f) > 4 else dir_sigma
                net.observations.append(
                    Observation(
                        "azi",
                        f[1],
                        f[2],
                        to_rad(float(f[3]), unit) % TWO_PI,
                        sigma_to_rad(sig, unit),
                        i,
                    )
                )
            elif kind in ("DIST", "KENAR"):
                d = float(f[3])
                sig = (
                    float(f[4]) / 1000
                    if len(f) > 4
                    else (dist_sigma_mm + dist_ppm * d / 1000) / 1000
                )
                net.observations.append(Observation("dist", f[1], f[2], d, sig, i))
            else:
                raise SurveyError(f"line {i}: unknown record {f[0]!r}")
        except (IndexError, ValueError):
            raise SurveyError(f"line {i}: cannot read {raw.strip()!r}") from None
    return net


def report_lines(net: Network, r: AdjustmentResult) -> list[str]:
    u = net.unit
    su = "cc" if u == "gon" else '"'
    lines = [
        f"iterations     : {r.iterations}",
        f"observations   : {len(r.residuals)}, redundancy {r.redundancy}",
        f"sigma0 (post.) : {r.sigma0:.3f}",
        f"global test    : vPv = {r.chi2:.3f}, chi2 interval [{r.chi2_low:.3f}, "
        f"{r.chi2_high:.3f}] -> {'passed' if r.global_ok else 'FAILED'}",
        f"w-test limit   : {r.w_critical:.2f}",
        "",
        "point            Y              X        sY mm   sX mm   a mm   b mm  bearing(a)",
    ]
    for p, (y, x) in sorted(r.coords.items()):
        if p in r.ellipses:
            e = r.ellipses[p]
            lines.append(
                f"{p:10} {y:14.4f} {x:14.4f} {1000 * r.sigma_y[p]:7.1f} {1000 * r.sigma_x[p]:7.1f}"
                f" {1000 * e.a:6.1f} {1000 * e.b:6.1f} {from_rad(e.bearing, u):9.4f}"
            )
        else:
            lines.append(f"{p:10} {y:14.4f} {x:14.4f}   fixed")
    lines += ["", "kind  station    target     residual        r      w"]
    for res in r.residuals:
        o = res.obs
        val = (
            f"{1000 * res.residual:9.2f} mm"
            if o.kind == "dist"
            else (f"{sigma_from_rad(res.residual, u):9.1f} {su:2}")
        )
        flag = "  <-- suspect" if res.flagged else ""
        head = f"{o.kind:5} {o.station:10} {o.target:10} {val}"
        lines.append(f"{head} {res.redundancy:6.2f} {res.w:6.2f}{flag}")
    lines += [f"note: {n}" for n in r.notes]
    return lines


@dataclass
class TraverseInput:
    back: Point
    start: Point
    end: Point
    fore: Point
    stations: list[str]
    angles: list[float]  # radians
    distances: list[float]


def read_traverse(path: str | Path, *, unit: AngleUnit = "gon") -> TraverseInput:
    """Traverse file:

    BACK  name Y X      known backsight at the start
    START name Y X      known start station
    END   name Y X      known end station (same as START for a loop)
    FORE  name Y X      known foresight at the end
    ANGLE station value clockwise angle back -> forward, in station order
    DIST  from to metres leg lengths (any order; averaged when measured twice)
    """
    ends: dict[str, tuple[str, Point]] = {}
    stations: list[str] = []
    angles: list[float] = []
    legs: dict[frozenset[str], list[float]] = {}
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    for i, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        for sep in (";", "\t", ","):
            line = line.replace(sep, " ")
        f = line.split()
        if not f:
            continue
        kind = f[0].upper()
        try:
            if kind in ("BACK", "START", "END", "FORE"):
                ends[kind] = (f[1], (float(f[2]), float(f[3])))
            elif kind in ("ANGLE", "ACI"):
                stations.append(f[1])
                angles.append(to_rad(float(f[2]), unit) % TWO_PI)
            elif kind in ("DIST", "KENAR"):
                legs.setdefault(frozenset((f[1], f[2])), []).append(float(f[3]))
            else:
                raise SurveyError(f"line {i}: unknown record {f[0]!r}")
        except (IndexError, ValueError):
            raise SurveyError(f"line {i}: cannot read {raw.strip()!r}") from None
    missing = [k for k in ("BACK", "START", "END", "FORE") if k not in ends]
    if missing:
        raise SurveyError("the traverse file needs " + ", ".join(missing))
    if not stations or stations[0] != ends["START"][0] or stations[-1] != ends["END"][0]:
        raise SurveyError("ANGLE lines must run from the START station to the END station")
    dists = []
    for a, b in itertools.pairwise(stations):
        d = legs.get(frozenset((a, b)))
        if not d:
            raise SurveyError(f"no distance between {a} and {b}")
        dists.append(float(np.mean(d)))
    return TraverseInput(
        ends["BACK"][1], ends["START"][1], ends["END"][1], ends["FORE"][1], stations, angles, dists
    )
