"""Underground scan conformance: drive profiles and stope reconciliation (OC16).

Drive profiles
    The design is a floor centreline string (3D) and a profile in section
    coordinates (u across, + to the right looking forward; v up from the
    floor centre): a parametric arched profile (width, wall height, arch
    rise; rise 0 = flat back) or a closed u,v polygon. Every ``interval`` m
    of chainage the scan points within ``slice/2`` of the vertical section
    plane are projected onto it. Around the profile centroid both outlines
    are written as a radius per angle bin: the design radius by exact ray
    casting, the scanned radius as the median radius of the points in the
    bin (within ``search`` m of the design). Then, with r_s and r_d per bin,

        actual area     = sum 1/2 r_s^2 dtheta
        overbreak area  = sum 1/2 max(r_s^2 - r_d^2, 0) dtheta
        underbreak area = sum 1/2 max(r_d^2 - r_s^2, 0) dtheta,

    exact for outlines that are star-shaped from the centroid (drive
    profiles are; a custom profile that is not is refused). Bins without
    points are filled from their neighbours and the coverage is reported.
    The floor (bins whose design ray hits the floor edge) is left out unless
    asked (it is then taken as designed), since scans of a mucked floor are
    not the excavation. Volumes
    between sections use the average end area rule.

Stopes
    Design stope solid against the scanned void (CMS) solid: exact solid
    booleans give overbreak = V(scan - design) and underbreak =
    V(design - scan); unplanned dilution = overbreak / design volume and
    ore loss = underbreak / design volume. ELOS (equivalent linear
    overbreak/slough, Clark and Pakalnis 1997) = overbreak volume / wall
    area. ELOS per wall: overbreak sampled on a grid of ``cell`` m and each
    sample given to the nearest design face group (hangingwall, footwall
    from the user's hangingwall dip direction, back, floor, ends).
"""

from __future__ import annotations

import csv
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from minecore._core import MineCoreError
from minecore.solids import Solid, SolidError
from minecore.solidtools import Boolean, boolean, properties
from minecore.strings import String

Floats = npt.NDArray[np.float64]


class ExcavationError(MineCoreError):
    """Invalid input for scan conformance."""


# -- design profile -------------------------------------------------------------------------


def arched_profile(width: float, wall: float, rise: float = 0.0, step_deg: float = 5.0) -> Floats:
    """Closed u,v outline, counter-clockwise from the right floor corner: vertical
    walls ``wall`` high and a circular segment arch of ``rise`` (0 = flat back)."""
    if width <= 0 or wall <= 0 or rise < 0 or rise > width / 2:
        raise ExcavationError("profile needs width > 0, wall > 0 and 0 <= rise <= width/2")
    h = width / 2
    pts = [(h, 0.0), (h, wall)]
    if rise > 0:
        radius = (h * h + rise * rise) / (2 * rise)
        vc = wall + rise - radius
        a0 = math.atan2(wall - vc, h)
        n = max(2, math.ceil(math.degrees(math.pi - 2 * a0) / step_deg))
        for a in np.linspace(a0, math.pi - a0, n + 1)[1:-1]:
            pts.append((radius * math.cos(a), vc + radius * math.sin(a)))
    pts += [(-h, wall), (-h, 0.0)]
    return np.array(pts, np.float64)


def read_profile(path: str | Path) -> Floats:
    rows = []
    for raw in Path(path).read_text(encoding="utf-8-sig").splitlines():
        cells = raw.replace(";", ",").replace("\t", ",").split(",")
        if len(cells) < 2 or raw.lstrip().startswith("#"):
            continue
        try:
            rows.append((float(cells[0]), float(cells[1])))
        except ValueError:
            continue
    if len(rows) < 3:
        raise ExcavationError(f"{Path(path).name}: a profile needs at least 3 u,v rows")
    p = np.array(rows)
    area = 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
    return p if area > 0 else p[::-1]


def _centroid(p: Floats) -> Floats:
    x, y = p[:, 0], p[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    c = x * y1 - x1 * y
    a = c.sum() / 2
    return np.array([((x + x1) * c).sum() / (6 * a), ((y + y1) * c).sum() / (6 * a)])


def _ray_radius(p: Floats, centre: Floats, theta: Floats) -> tuple[Floats, npt.NDArray[np.int64]]:
    """Distance from ``centre`` to the outline along each angle, and the edge hit."""
    a = p - centre
    b = np.roll(a, -1, axis=0)
    d = np.column_stack([np.cos(theta), np.sin(theta)])
    e = b - a  # edges
    # Solve t*d = a + s*e for every ray/edge pair.
    den = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (a[None, :, 0] * e[None, :, 1] - a[None, :, 1] * e[None, :, 0]) / den
        s = (a[None, :, 0] * d[:, None, 1] - a[None, :, 1] * d[:, None, 0]) / den
    ok = np.isfinite(t) & (t > 1e-12) & (s >= -1e-9) & (s <= 1 + 1e-9)
    hits = ok.sum(axis=1)
    distinct = np.array([len(np.unique(np.round(t[i, ok[i]], 9))) for i in range(len(theta))])
    if (hits == 0).any() or (distinct > 1).any():
        raise ExcavationError("the profile is not star-shaped from its centroid")
    t = np.where(ok, t, np.inf)
    edge = np.argmin(t, axis=1)
    return t[np.arange(len(theta)), edge], edge


# -- drive conformance --------------------------------------------------------------------


@dataclass(frozen=True)
class Section:
    chainage: float
    origin: Floats  # floor centre, x y z
    design_area: float
    actual_area: float
    overbreak: float  # m2
    underbreak: float  # m2
    max_over: float  # m, largest radial overbreak
    max_under: float  # m
    coverage: float  # share of angle bins with scan points
    points: int
    outline: Floats  # scanned outline, k x 3 world coordinates (empty if no points)


@dataclass(frozen=True)
class DriveResult:
    sections: list[Section]
    floor_included: bool
    design_volume: float
    actual_volume: float
    overbreak_volume: float
    underbreak_volume: float

    @property
    def overbreak_percent(self) -> float:
        return 100 * self.overbreak_volume / self.design_volume if self.design_volume else math.nan


def _frames(line: Floats, interval: float) -> list[tuple[float, Floats, Floats]]:
    seg = np.hypot(*np.diff(line[:, :2], axis=0).T)
    ch = np.r_[0.0, np.cumsum(seg)]
    if ch[-1] <= 0:
        raise ExcavationError("the centreline has no plan length")
    stations = np.union1d(np.arange(0.0, ch[-1], interval), [ch[-1]])
    out = []
    for c in stations:
        j = min(int(np.searchsorted(ch, c, side="right")) - 1, len(line) - 2)
        while j < len(seg) - 1 and seg[j] == 0:
            j += 1
        t = 0.0 if seg[j] == 0 else (c - ch[j]) / seg[j]
        o = line[j] + t * (line[j + 1] - line[j])
        f = (line[j + 1, :2] - line[j, :2]) / seg[j]
        out.append((float(c), o, f))
    return out


def drive_conformance(  # noqa: PLR0913, PLR0915 - keyword-only options, one pass per section
    cloud: Floats,
    centreline: Floats,
    profile: Floats,
    *,
    interval: float,
    slice_width: float,
    search: float,
    bin_deg: float = 2.0,
    include_floor: bool = False,
) -> DriveResult:
    if interval <= 0 or slice_width <= 0 or search <= 0 or not 0 < bin_deg <= 30:
        raise ExcavationError("interval, slice width and search must be positive; bin 0-30 deg")
    pts = np.asarray(cloud, np.float64)
    line = np.asarray(centreline, np.float64)
    if len(line) < 2:
        raise ExcavationError("the centreline needs at least two points")
    centre = _centroid(profile)
    nb = round(360 / bin_deg)
    theta = (np.arange(nb) + 0.5) * 2 * np.pi / nb
    dth = 2 * np.pi / nb
    r_d, edge = _ray_radius(profile, centre, theta)
    # Floor edges: both ends at the lowest v of the profile.
    v0 = profile[:, 1].min()
    nxt = np.roll(profile, -1, axis=0)
    floor_edge = (np.abs(profile[:, 1] - v0) < 1e-9) & (np.abs(nxt[:, 1] - v0) < 1e-9)
    use = np.ones(nb, bool) if include_floor else ~floor_edge[edge]
    design_area = float(0.5 * (r_d**2).sum() * dth)
    sections: list[Section] = []
    for c, o, f in _frames(line, interval):
        right = np.array([f[1], -f[0]])
        rel = pts - o
        along = rel[:, :2] @ f
        near = np.abs(along) <= slice_width / 2
        u = rel[near, :2] @ right
        v = rel[near, 2]
        du, dv = u - centre[0], v - centre[1]
        r = np.hypot(du, dv)
        ang = np.mod(np.arctan2(dv, du), 2 * np.pi)
        k = np.minimum((ang / dth).astype(np.int64), nb - 1)
        keep = np.abs(r - r_d[k]) <= search
        k, r = k[keep], r[keep]
        r_s = np.full(nb, np.nan)
        if len(k):
            order = np.argsort(k, kind="stable")
            ks, rs = k[order], r[order]
            starts = np.searchsorted(ks, np.arange(nb))
            ends = np.searchsorted(ks, np.arange(nb), side="right")
            for b in np.nonzero(ends > starts)[0]:
                r_s[b] = float(np.median(rs[starts[b] : ends[b]]))
        have = np.isfinite(r_s) & use
        coverage = float(have.sum() / use.sum())
        if have.sum() < 3:
            sections.append(
                Section(
                    c,
                    o,
                    design_area,
                    math.nan,
                    math.nan,
                    math.nan,
                    math.nan,
                    math.nan,
                    coverage,
                    int(keep.sum()),
                    np.zeros((0, 3)),
                )
            )
            continue
        idx = np.nonzero(have)[0]
        # Circular interpolation over empty bins.
        filled = np.interp(np.arange(nb), np.r_[idx - nb, idx, idx + nb], np.tile(r_s[idx], 3))
        filled[~use] = r_d[~use]  # floor left out: taken as designed
        diff = filled**2 - r_d**2
        actual = float(0.5 * (filled**2).sum() * dth)
        over = float(0.5 * np.clip(diff[use], 0, None).sum() * dth)
        under = float(0.5 * np.clip(-diff[use], 0, None).sum() * dth)
        radial = filled - r_d
        uu = centre[0] + filled[use] * np.cos(theta[use])
        vv = centre[1] + filled[use] * np.sin(theta[use])
        outline = np.column_stack([o[0] + uu * right[0], o[1] + uu * right[1], o[2] + vv])
        sections.append(
            Section(
                c,
                o,
                design_area,
                actual,
                over,
                under,
                float(max(radial[have].max(), 0.0)),
                float(max(-radial[have].min(), 0.0)),
                coverage,
                int(keep.sum()),
                outline,
            )
        )

    def vol(attr: str) -> float:
        total = 0.0
        for a, b in itertools.pairwise(sections):
            x, y = getattr(a, attr), getattr(b, attr)
            if math.isfinite(x) and math.isfinite(y):
                total += 0.5 * (x + y) * (b.chainage - a.chainage)
        return total

    return DriveResult(
        sections, include_floor, vol("design_area"), vol("actual_area"), vol("overbreak"),
        vol("underbreak"),
    )  # fmt: skip


def drive_lines(r: DriveResult) -> list[str]:
    floor = "included" if r.floor_included else "left out"
    out = [
        f"sections: {len(r.sections)}; floor {floor}",
        f"design volume    : {r.design_volume:,.1f} m3",
        f"actual volume    : {r.actual_volume:,.1f} m3",
        f"overbreak volume : {r.overbreak_volume:,.1f} m3 ({r.overbreak_percent:.1f} % of design)",
        f"underbreak volume: {r.underbreak_volume:,.1f} m3",
        "chainage,design_m2,actual_m2,over_m2,under_m2,max_over_m,max_under_m,coverage,points",
    ]
    for s in r.sections:
        out.append(
            f"{s.chainage:.2f},{s.design_area:.3f},{s.actual_area:.3f},{s.overbreak:.3f},"
            f"{s.underbreak:.3f},{s.max_over:.3f},{s.max_under:.3f},{s.coverage:.2f},{s.points}"
        )
    return out


def drive_strings(r: DriveResult) -> list[String]:
    return [String(s.outline, True, "TARAMA_PROFIL") for s in r.sections if len(s.outline) >= 3]


# -- stope reconciliation --------------------------------------------------------------------

WALLS = ("hangingwall", "footwall", "back", "floor", "ends")


@dataclass(frozen=True)
class StopeReconciliation:
    design_volume: float
    scan_volume: float
    overbreak: float
    underbreak: float
    wall_area: float
    wall_areas: dict[str, float]
    wall_overbreak: dict[str, float]  # sampled, scaled to the exact total

    @property
    def dilution_percent(self) -> float:
        return 100 * self.overbreak / self.design_volume

    @property
    def ore_loss_percent(self) -> float:
        return 100 * self.underbreak / self.design_volume

    @property
    def elos(self) -> float:
        return self.overbreak / self.wall_area

    def wall_elos(self, wall: str) -> float:
        a = self.wall_areas.get(wall, 0.0)
        return self.wall_overbreak.get(wall, 0.0) / a if a > 0 else math.nan


def _face_groups(s: Solid, hw_dip_direction: float) -> tuple[npt.NDArray[np.int64], Floats]:
    v = s.vertices[s.triangles]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    area = 0.5 * np.linalg.norm(n, axis=1)
    n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
    if properties(s).volume < 0:
        n = -n
    az = math.radians(hw_dip_direction)
    # The hangingwall face's outward normal leans toward the dip direction.
    hw = np.array([math.sin(az), math.cos(az)])
    horiz = n[:, :2] @ hw
    g = np.full(len(n), 4)
    g[horiz >= math.cos(math.radians(45)) * np.hypot(n[:, 0], n[:, 1])] = 0
    g[horiz <= -math.cos(math.radians(45)) * np.hypot(n[:, 0], n[:, 1])] = 1
    g[n[:, 2] > 0.7] = 2
    g[n[:, 2] < -0.7] = 3
    return g, area


def _surface_samples(s: Solid, spacing: float) -> tuple[Floats, npt.NDArray[np.int64]]:
    """Points on every design triangle about ``spacing`` apart, with their triangle."""
    v = s.vertices[s.triangles]
    edge = np.max(np.linalg.norm(v - np.roll(v, 1, axis=1), axis=2), axis=1)
    pts, owner = [], []
    for k, tri in enumerate(v):
        n = max(1, min(200, math.ceil(edge[k] / spacing)))
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        ok = (i + j) <= n
        a, b = i[ok] / n, j[ok] / n
        pts.append(tri[0] + a[:, None] * (tri[1] - tri[0]) + b[:, None] * (tri[2] - tri[0]))
        owner.append(np.full(len(a), k))
    return np.vstack(pts), np.concatenate(owner)


def _difference_volume(a: Solid, b: Solid, tol: float) -> tuple[float, Solid | None]:
    try:
        d = boolean(a, b, Boolean.DIFFERENCE, tol)
    except SolidError as exc:
        if "is empty" in str(exc):
            return 0.0, None
        raise
    return abs(properties(d).volume), d


def reconcile_stope(
    design: Solid,
    scan: Solid,
    *,
    hw_dip_direction: float,
    cell: float,
    tolerance: float = 0.001,
) -> StopeReconciliation:
    """Overbreak/underbreak volumes, dilution, ore loss and ELOS (see module text)."""
    if cell <= 0:
        raise ExcavationError("the sampling cell must be positive")
    dv, sv = abs(properties(design).volume), abs(properties(scan).volume)
    if dv <= 0:
        raise ExcavationError("the design stope has no volume")
    over, over_solid = _difference_volume(scan, design, tolerance)
    under, _ = _difference_volume(design, scan, tolerance)
    groups, area = _face_groups(design, hw_dip_direction)
    wall_areas = {w: float(area[groups == i].sum()) for i, w in enumerate(WALLS)}
    wall_over = dict.fromkeys(WALLS, 0.0)
    if over_solid is not None and over > 0:
        lo, hi = over_solid.vertices.min(axis=0), over_solid.vertices.max(axis=0)
        axes = [np.arange(lo[i] + cell / 2, hi[i], cell) for i in range(3)]
        if all(len(a) for a in axes):
            grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
            inside = grid[over_solid.inside(grid)]
            if len(inside):
                from scipy.spatial import cKDTree  # noqa: PLC0415 - heavy import

                surf, owner = _surface_samples(design, cell)
                _, nearest = cKDTree(surf).query(inside)
                counts = np.bincount(groups[owner[nearest]], minlength=len(WALLS)).astype(float)
                counts *= over / counts.sum()
                wall_over = {w: float(counts[i]) for i, w in enumerate(WALLS)}
    return StopeReconciliation(dv, sv, over, under, float(area.sum()), wall_areas, wall_over)


def stope_lines(r: StopeReconciliation, density: float | None = None) -> list[str]:
    out = [
        f"design volume    : {r.design_volume:,.1f} m3",
        f"scanned volume   : {r.scan_volume:,.1f} m3",
        f"overbreak        : {r.overbreak:,.1f} m3 (unplanned dilution {r.dilution_percent:.1f} %)",
        f"underbreak       : {r.underbreak:,.1f} m3 (ore loss {r.ore_loss_percent:.1f} %)",
        f"ELOS             : {r.elos:.2f} m over {r.wall_area:,.1f} m2 of design faces",
    ]
    if density:
        out.append(
            f"tonnes at {density} t/m3: overbreak {r.overbreak * density:,.0f} t, "
            f"underbreak {r.underbreak * density:,.0f} t"
        )
    out.append("wall,area_m2,overbreak_m3,elos_m")
    for w in WALLS:
        out.append(f"{w},{r.wall_areas[w]:.1f},{r.wall_overbreak[w]:.1f},{r.wall_elos(w):.3f}")
    return out


def write_lines_csv(lines: Sequence[str], path: str | Path, header_at: int) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        for line in lines[header_at:]:
            w.writerow(line.split(","))
