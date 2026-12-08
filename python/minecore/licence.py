"""Mining licence (ruhsat) boundaries and boundary checks (OC18).

A licence boundary is entered as its corner coordinates in the licence's own
CRS (Turkey: ED50 6-degree UTM, e.g. EPSG:23035/23036/23037/23038, or ITRF96
3-degree TM, EPSG:5253-5259), from a corner list or a polygon in a GIS file.
Corner lists may be written "Y, X" (Turkish surveying: Y = easting, X =
northing) or "X, Y"; the order is the user's choice, or detected only when
the values can only be read one way (northings in Turkey are 3.9-4.7 million,
eastings well below one million).

Boundary edges are straight lines in the licence CRS. Before the corners are
moved into the project system the edges are densified (user step), so a
licence entered in ED50 UTM keeps its straight edges in a TUREF TM project
within a millimetre. Areas: plan (grid) area in the licence CRS, as on the
licence document; area in the project system; ellipsoidal area on the
licence CRS's ellipsoid (geodesic polygon, Karney 2013, via PROJ ``Geod``).

The check treats the licence as a vertical prism (licence limits extend
downwards). For each project object it reports, exactly:

* polylines (strings, desurveyed drillhole traces, solid edges, surface
  outlines): plan length outside the boundary (every crossing with a
  boundary edge is found), and the minimum plan clearance to the boundary
  (segment-to-segment distance; negative once anything is outside, then the
  largest distance outside, from the vertices and points every ``step`` m);
* closed strings and surface footprints: plan area outside (polygon
  difference, ``stringops.boolean``);
* solids: volume outside (exact boolean of the solid with the licence prism);
* blocks: count, volume and tonnes of blocks with their centroid outside, and
  of blocks inside but closer to the boundary than the safety distance;
* collars: outside, or nearer than the safety distance.

The safety distance (sınır emniyet mesafesi) is a user input; MineCore has no
regulatory default. An object is "outside" when any part leaves the
boundary, "near" when it is inside but closer than the safety distance.
"""

from __future__ import annotations

import csv
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pyproj

from minecore._core import MineCoreError
from minecore.coords import (
    CoordinateTransformer,
    CrsDefinition,
    UnreferencedSystem,
    describe_operation,
)
from minecore.project import Project
from minecore.strings import String, StringError, save_strings

Floats = npt.NDArray[np.float64]
KIND = "licence"
Order = Literal["auto", "yx", "xy"]


class LicenceError(MineCoreError):
    """Invalid licence data."""


# -- corners ------------------------------------------------------------------------------


def _numbers(row: Sequence[str]) -> list[float]:
    out = []
    for cell in row:
        text = cell.strip().replace(" ", "")
        if not text:
            continue
        if text.count(",") == 1 and "." not in text:
            text = text.replace(",", ".")
        try:
            out.append(float(text))
        except ValueError:
            continue
    return out


def read_corners(path: str | Path) -> tuple[list[str], Floats]:
    """Corner labels and the two coordinate columns, as written in the file.

    Each data row holds an optional label then two numbers; header and blank
    rows are skipped. Delimiters: comma, semicolon, tab or spaces."""
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    labels: list[str] = []
    values: list[list[float]] = []
    sample = text[:2048]
    delim = ";" if sample.count(";") > sample.count("\t") else "\t" if "\t" in sample else None
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        cells = line.split(delim) if delim else line.replace(",", " ").split()
        if delim is None and line.count(",") >= 2:
            cells = line.split(",")
        nums = _numbers(cells)
        if len(nums) < 2:
            continue
        first = cells[0].strip()
        first_is_number = bool(_numbers([first]))
        if not first_is_number:
            labels.append(first)
            values.append(nums[:2])
        elif len(nums) >= 3:
            labels.append(first)
            values.append(nums[1:3])
        else:
            labels.append(str(len(labels) + 1))
            values.append(nums[:2])
    if len(values) < 3:
        raise LicenceError(f"{Path(path).name}: a licence boundary needs at least 3 corners")
    return labels, np.array(values, np.float64)


def east_north(values: Floats, order: Order) -> Floats:
    """Columns as (east, north). ``yx``: first column is Y (easting)."""
    if order == "yx":
        return values.copy()
    if order == "xy":
        return values[:, ::-1].copy()
    a, b = values[:, 0], values[:, 1]
    first_north = bool(np.all((a > 3.0e6) & (a < 5.5e6)) and np.all(b < 1.5e6))
    second_north = bool(np.all((b > 3.0e6) & (b < 5.5e6)) and np.all(a < 1.5e6))
    if first_north == second_north:
        raise LicenceError(
            "the coordinate order cannot be told from the values; say whether the first "
            "column is Y (easting) or X (northing)"
        )
    return values[:, ::-1].copy() if first_north else values.copy()


def _simple_ring(ring: Floats) -> None:
    n = len(ring)
    a, b = ring, np.roll(ring, -1, axis=0)
    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue
            if _segments_cross(a[i], b[i], a[j], b[j]):
                raise LicenceError(f"boundary edges {i + 1} and {j + 1} cross each other")


def _segments_cross(p: Floats, q: Floats, r: Floats, s: Floats) -> bool:
    def orient(a: Floats, b: Floats, c: Floats) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    d1, d2 = orient(r, s, p), orient(r, s, q)
    d3, d4 = orient(p, q, r), orient(p, q, s)
    return d1 * d2 < 0 and d3 * d4 < 0


def signed_area(ring: Floats) -> float:
    x, y = ring[:, 0] - ring[0, 0], ring[:, 1] - ring[0, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def densify(ring: Floats, step: float) -> Floats:
    """Closed ring with points added every ``step`` along each edge (corners kept)."""
    out = []
    for a, b in zip(ring, np.roll(ring, -1, axis=0), strict=True):
        n = max(1, math.ceil(float(np.hypot(*(b - a))) / step))
        t = np.arange(n)[:, None] / n
        out.append(a + t * (b - a))
    return np.vstack(out)


# -- licence object -----------------------------------------------------------------------


@dataclass(frozen=True)
class Licence:
    name: str
    number: str
    crs: CrsDefinition | None  # None: corners are in project coordinates
    labels: tuple[str, ...]
    corners: Floats  # n x 2 east, north in the licence CRS
    ring: Floats  # m x 2 in project coordinates (densified)
    area_licence: float  # m2, plan area in the licence CRS
    area_project: float  # m2, plan area in project coordinates
    area_ellipsoid: float | None  # m2
    operation: tuple[str, ...] = ()

    def describe(self) -> list[str]:
        lines = [
            f"licence   : {self.name}" + (f" (no {self.number})" if self.number else ""),
            f"corners   : {len(self.corners)}"
            + (f" in {self.crs.describe()}" if self.crs else " in project coordinates"),
            f"area      : {self.area_licence / 1e4:,.4f} ha in the licence CRS (plan)",
            f"            {self.area_project / 1e4:,.4f} ha in project coordinates",
        ]
        if self.area_ellipsoid is not None:
            lines.append(f"            {self.area_ellipsoid / 1e4:,.4f} ha on the ellipsoid")
        lines += [f"transform : {s}" for s in self.operation]
        return lines


def _ellipsoid_area(crs: CrsDefinition, ring: Floats, step: float) -> float | None:
    parsed = crs.to_pyproj()
    geodetic = parsed.geodetic_crs
    if geodetic is None or not parsed.is_projected:
        return None
    t = pyproj.Transformer.from_crs(parsed, geodetic, always_xy=True)
    dense = densify(ring, step)
    lon, lat = t.transform(dense[:, 0], dense[:, 1])
    ell = geodetic.ellipsoid
    if ell is None:
        return None
    geod = pyproj.Geod(a=ell.semi_major_metre, b=ell.semi_minor_metre)
    area, _ = geod.polygon_area_perimeter(lon, lat)
    return abs(float(area))


def make_licence(  # noqa: PLR0913 - keyword-only options
    project: Project,
    name: str,
    corners: Floats,
    *,
    crs: str | None,
    labels: Sequence[str] | None = None,
    number: str = "",
    step: float = 10.0,
) -> Licence:
    """Licence from east, north corners in ``crs`` (None: project coordinates)."""
    if not name.strip():
        raise LicenceError("the licence needs a name")
    if step <= 0:
        raise LicenceError("the densification step must be positive")
    c = np.asarray(corners, np.float64)[:, :2]
    if len(c) > 3 and np.allclose(c[0], c[-1], atol=1e-6):
        c = c[:-1]
    if len(c) < 3:
        raise LicenceError("a licence boundary needs at least 3 corners")
    _simple_ring(c)
    if abs(signed_area(c)) <= 1e-6:
        raise LicenceError("the corners enclose no area")
    labels = tuple(labels or (str(i + 1) for i in range(len(c))))[: len(c)]
    definition = CrsDefinition.from_user_input(crs) if crs else None
    op: tuple[str, ...] = ()
    if definition is None:
        ring = c.copy()
    else:
        working = project.coordinate_system()
        if working is None or isinstance(working, UnreferencedSystem):
            raise LicenceError(
                "the project has no georeferenced coordinate system; set one first, or "
                "enter the corners in project coordinates"
            )
        dense = densify(c, step)
        t = CoordinateTransformer.for_points(definition, working, dense[:, 0], dense[:, 1])
        x, y, _ = t.forward(dense[:, 0], dense[:, 1])
        ring = np.column_stack([x, y])
        op = (f"{definition.describe()} -> project", *describe_operation(t.operation))
    return Licence(
        name.strip(),
        number.strip(),
        definition,
        labels,
        c,
        ring,
        abs(signed_area(c)),
        abs(signed_area(ring)),
        None if definition is None else _ellipsoid_area(definition, c, step),
        op,
    )


def save_licence(project: Project, lic: Licence) -> None:
    meta: dict[str, Any] = {
        "format": 1,
        "number": lic.number,
        "crs": None
        if lic.crs is None
        else {"name": lic.crs.name, "wkt": lic.crs.wkt, "authority": lic.crs.authority},
        "labels": list(lic.labels),
        "corners": lic.corners.tolist(),
        "ring": lic.ring.tolist(),
        "area_licence": lic.area_licence,
        "area_project": lic.area_project,
        "area_ellipsoid": lic.area_ellipsoid,
        "operation": list(lic.operation),
    }
    existing = [r for r in project.objects(KIND) if r.name == lic.name]
    if existing:
        project.update_object(
            existing[0].object_id, metadata=meta, description=f"Update licence {lic.name!r}"
        )
    else:
        project.register_object(KIND, lic.name, metadata=meta)
    z = np.zeros((len(lic.ring), 1))
    save_strings(project, lic.name, [String(np.hstack([lic.ring, z]), True, "RUHSAT")])


def licence_names(project: Project) -> list[str]:
    return [r.name for r in project.objects(KIND)]


def load_licence(project: Project, name: str) -> Licence:
    for r in project.objects(KIND):
        if r.name == name:
            m = r.metadata
            crs = (
                None
                if m["crs"] is None
                else CrsDefinition(m["crs"]["name"], m["crs"]["wkt"], m["crs"]["authority"])
            )
            return Licence(
                r.name,
                m["number"],
                crs,
                tuple(m["labels"]),
                np.array(m["corners"]),
                np.array(m["ring"]),
                m["area_licence"],
                m["area_project"],
                m["area_ellipsoid"],
                tuple(m["operation"]),
            )
    raise LicenceError(f"no licence named {name!r}")


def corners_in(lic: Licence, crs: str) -> tuple[Floats, list[str]]:
    """The licence corners converted to another CRS (e.g. ED50 UTM <-> ITRF96 TM)."""
    if lic.crs is None:
        raise LicenceError("the licence corners have no CRS")
    target = CrsDefinition.from_user_input(crs)
    if target.same_as(lic.crs):
        return lic.corners.copy(), ["identity"]
    from minecore.coords import ProjectedSystem  # noqa: PLC0415

    t = CoordinateTransformer.for_points(
        lic.crs, ProjectedSystem(target), lic.corners[:, 0], lic.corners[:, 1]
    )
    x, y, _ = t.forward(lic.corners[:, 0], lic.corners[:, 1])
    return np.column_stack([x, y]), [
        f"{lic.crs.describe()} -> {target.describe()}",
        *describe_operation(t.operation),
    ]


# -- geometry kernels ---------------------------------------------------------------------


def inside(ring: Floats, pts: Floats) -> npt.NDArray[np.bool_]:
    """Even-odd point-in-polygon for many points (plan)."""
    p = np.asarray(pts, np.float64)[:, :2]
    res = np.zeros(len(p), bool)
    a, b = ring, np.roll(ring, -1, axis=0)
    for (x1, y1), (x2, y2) in zip(a, b, strict=True):
        cross = (y1 > p[:, 1]) != (y2 > p[:, 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            xs = x1 + (p[:, 1] - y1) * (x2 - x1) / (y2 - y1)
        res ^= cross & (p[:, 0] < xs)
    return res


def boundary_distance(ring: Floats, pts: Floats) -> Floats:
    """Plan distance from each point to the nearest boundary edge."""
    p = np.asarray(pts, np.float64)[:, :2]
    a, b = ring, np.roll(ring, -1, axis=0)
    best = np.full(len(p), np.inf)
    for s, e in zip(a, b, strict=True):
        d = e - s
        l2 = float(d @ d)
        t = np.clip(((p - s) @ d) / l2, 0.0, 1.0) if l2 > 0 else np.zeros(len(p))
        q = s + t[:, None] * d
        best = np.minimum(best, np.hypot(*(p - q).T))
    return best


def signed_clearance(ring: Floats, pts: Floats) -> Floats:
    """Positive inside, negative outside."""
    d = boundary_distance(ring, pts)
    return np.where(inside(ring, pts), d, -d)


def _seg_seg_distance(p0: Floats, p1: Floats, q0: Floats, q1: Floats) -> Floats:
    """Plan distance of segments p (k x 2) to one segment q; 0 where they cross."""

    def pt_seg(x: Floats, a: Floats, b: Floats) -> Floats:
        d = b - a
        l2 = np.einsum("ij,ij->i", d, d) if d.ndim == 2 else float(d @ d)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.einsum("ij,ij->i", x - a, d) / l2 if d.ndim == 2 else ((x - a) @ d) / l2
        t = np.clip(np.nan_to_num(t), 0.0, 1.0)
        return np.asarray(np.hypot(*(x - (a + t[:, None] * d)).T), np.float64)

    k = len(p0)
    qa, qb = np.broadcast_to(q0, (k, 2)), np.broadcast_to(q1, (k, 2))
    d = np.minimum.reduce(
        [pt_seg(p0, qa, qb), pt_seg(p1, qa, qb), pt_seg(qa, p0, p1), pt_seg(qb, p0, p1)]
    )

    def orient(a: Floats, b: Floats, c: Floats) -> Floats:
        return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])

    crosses = (orient(qa, qb, p0) * orient(qa, qb, p1) <= 0) & (
        orient(p0, p1, qa) * orient(p0, p1, qb) <= 0
    )
    return np.where(crosses, 0.0, d)


def min_segment_clearance(ring: Floats, a: Floats, b: Floats) -> float:
    """Smallest plan distance between segments a->b and the boundary."""
    best = np.inf
    for s, e in zip(ring, np.roll(ring, -1, axis=0), strict=True):
        if len(a):
            best = min(best, float(_seg_seg_distance(a, b, s, e).min()))
    return best


def outside_length(ring: Floats, a: Floats, b: Floats) -> float:
    """Exact plan length of segments a->b lying outside the boundary."""
    if not len(a):
        return 0.0
    d = b - a
    params: list[Floats] = [np.zeros(len(a)), np.ones(len(a))]
    cuts = []
    for s, e in zip(ring, np.roll(ring, -1, axis=0), strict=True):
        r = e - s
        den = d[:, 0] * r[1] - d[:, 1] * r[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((s[0] - a[:, 0]) * r[1] - (s[1] - a[:, 1]) * r[0]) / den
            u = ((s[0] - a[:, 0]) * d[:, 1] - (s[1] - a[:, 1]) * d[:, 0]) / den
        ok = np.isfinite(t) & (t > 0) & (t < 1) & (u >= 0) & (u <= 1)
        cuts.append(np.where(ok, t, np.nan))
    allp = np.column_stack(params + cuts)
    allp = np.sort(allp, axis=1)  # NaN last
    total = 0.0
    plan = np.hypot(d[:, 0], d[:, 1])
    for j in range(allp.shape[1] - 1):
        t0, t1 = allp[:, j], allp[:, j + 1]
        ok = np.isfinite(t0) & np.isfinite(t1) & (t1 > t0)
        if not ok.any():
            continue
        mid = a[ok] + ((t0[ok] + t1[ok]) / 2)[:, None] * d[ok]
        out = ~inside(ring, mid)
        total += float(((t1[ok] - t0[ok]) * plan[ok])[out].sum())
    return total


# -- check --------------------------------------------------------------------------------


@dataclass
class Item:
    kind: str  # string, hole, collar, surface, solid, blocks
    name: str
    status: str  # inside, near, outside
    clearance: float  # m; negative = largest distance outside
    length_outside: float = 0.0
    area_outside: float = 0.0
    volume_outside: float = 0.0
    count_outside: int = 0
    count_near: int = 0
    tonnes_outside: float = 0.0
    tonnes_near: float = 0.0
    detail: str = ""


@dataclass
class CheckResult:
    licence: str
    safety: float
    items: list[Item] = field(default_factory=list)
    outside_pieces: list[Floats] = field(default_factory=list)  # for DXF
    notes: list[str] = field(default_factory=list)

    @property
    def problems(self) -> list[Item]:
        return [i for i in self.items if i.status != "inside"]


def _status(clearance: float, safety: float) -> str:
    if clearance < 0:
        return "outside"
    return "near" if clearance < safety else "inside"


def _polyline_item(  # noqa: PLR0913 - keyword-only options
    ring: Floats,
    kind: str,
    name: str,
    pts: Floats,
    *,
    closed: bool,
    safety: float,
    step: float,
    pieces: list[Floats],
) -> Item:
    p = pts if not closed else np.vstack([pts, pts[:1]])
    if len(p) == 1:
        c = float(signed_clearance(ring, p)[0])
        return Item(kind, name, _status(c, safety), c, count_outside=int(c < 0))
    a, b = p[:-1, :2], p[1:, :2]
    length = outside_length(ring, a, b)
    vin = inside(ring, p)
    if length > 1e-9 or not vin.all():
        dense = _densify_line(p, step)
        sc = signed_clearance(ring, dense)
        c = min(float(sc.min()), -1e-9)
        out = dense[sc < 0]
        if len(out):
            pieces.extend(_runs(dense, sc < 0))
    else:
        c = min_segment_clearance(ring, a, b)
    return Item(
        kind, name, _status(c, safety), c, length_outside=length, count_outside=int((~vin).sum())
    )


def _densify_line(p: Floats, step: float) -> Floats:
    out = [p[:1]]
    for a, b in itertools.pairwise(p):
        n = max(1, math.ceil(float(np.hypot(*(b[:2] - a[:2]))) / step))
        t = (np.arange(1, n + 1) / n)[:, None]
        out.append(a + t * (b - a))
    return np.vstack(out)


def _runs(p: Floats, mask: npt.NDArray[np.bool_]) -> list[Floats]:
    runs, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if (not m or i == len(mask) - 1) and start is not None:
            end = i + 1 if m else i
            if end - start >= 2:
                runs.append(p[start:end].copy())
            start = None
    return runs


def _area_outside(ring: Floats, rings: Sequence[Floats]) -> float:
    from minecore import stringops  # noqa: PLC0415

    z = np.zeros((len(ring), 1))
    lic = [String(np.hstack([ring, z]), True)]
    src = [String(np.hstack([r[:, :2], np.zeros((len(r), 1))]), True) for r in rings]
    try:
        diff = stringops.boolean(src, lic, "difference")
    except StringError:
        return math.nan
    return float(sum(signed_area(s.points[:, :2]) for s in diff))


def _prism(ring: Floats, z0: float, z1: float) -> Any:
    import manifold3d  # noqa: PLC0415

    from minecore.solids import Solid  # noqa: PLC0415

    r = ring if signed_area(ring) > 0 else ring[::-1]
    n = len(r)
    tri = np.asarray(manifold3d.triangulate([r - r.mean(axis=0)]), np.int64)
    verts = np.vstack([np.column_stack([r, np.full(n, z0)]), np.column_stack([r, np.full(n, z1)])])
    bottom = tri[:, ::-1]
    top = tri + n
    i = np.arange(n)
    j = (i + 1) % n
    sides = np.vstack([np.column_stack([i, j, j + n]), np.column_stack([i, j + n, i + n])])
    return Solid(verts, np.vstack([bottom, top, sides]))


def check(  # noqa: PLR0912, PLR0913, PLR0915 - one block per object kind
    project: Project,
    licence: str,
    *,
    safety: float = 0.0,
    step: float = 5.0,
    model: str | None = None,
    select: str | None = None,
    density: str | float | None = None,
    surfaces: Sequence[str] | None = None,
    solids: Sequence[str] | None = None,
    strings: Sequence[str] | None = None,
    drillholes: bool = True,
    tolerance: float = 1e-3,
) -> CheckResult:
    """Check project objects against a licence (see the module text).

    ``None`` for a layer list means every object of that kind; the licence's
    own string set is always left out."""
    from minecore import solidtools  # noqa: PLC0415
    from minecore.surfaceedit import boundary_rings  # noqa: PLC0415
    from minecore.viewtools import Scene  # noqa: PLC0415

    if safety < 0:
        raise LicenceError("the safety distance must not be negative")
    if step <= 0:
        raise LicenceError("the sampling step must be positive")
    lic = load_licence(project, licence)
    ring = lic.ring
    from minecore.strings import string_names  # noqa: PLC0415

    names = [
        n
        for n in (string_names(project) if strings is None else strings)
        if n not in licence_names(project)
    ]
    scene = Scene.load(
        project, model=model, surfaces=surfaces, solids=solids, strings=names, drillholes=drillholes
    )
    res = CheckResult(lic.name, safety)
    pieces = res.outside_pieces
    for n, ss in scene.strings.items():
        for k, s in enumerate(ss):
            label = f"{n} #{k + 1}" + (f" ({s.layer})" if s.layer else "")
            it = _polyline_item(
                ring,
                "string",
                label,
                s.points,
                closed=s.closed,
                safety=safety,
                step=step,
                pieces=pieces,
            )
            if s.closed and it.status == "outside" and len(s.points) >= 3:
                it.area_outside = _area_outside(ring, [s.points])
            res.items.append(it)
    for hole, geo in sorted(scene.holes.items()):
        c = float(signed_clearance(ring, np.array([geo.collar]))[0])
        trace = geo.trace(min(step, 5.0))
        it = _polyline_item(
            ring, "hole", hole, trace, closed=False, safety=safety, step=step, pieces=pieces
        )
        it.detail = f"collar {'outside' if c < 0 else 'inside'} ({c:,.1f} m)"
        res.items.append(it)
    for n, surf in scene.surfaces.items():
        rings = boundary_rings(surf.points, surf.triangles())
        items = [
            _polyline_item(
                ring, "surface", n, r, closed=True, safety=safety, step=step, pieces=pieces
            )
            for r in rings
        ]
        c = min(i.clearance for i in items)
        it = Item(
            "surface", n, _status(c, safety), c, length_outside=sum(i.length_outside for i in items)
        )
        if c < 0:
            it.area_outside = _area_outside(ring, rings)
        it.detail = "outline of the surface"
        res.items.append(it)
    for n, solid in scene.solids.items():
        t = solid.triangles
        e = np.unique(
            np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1), axis=0
        )
        v = solid.vertices
        a, b = v[e[:, 0], :2], v[e[:, 1], :2]
        vin = inside(ring, v)
        length = outside_length(ring, a, b)
        if length > 1e-9 or not vin.all():
            c = min(float(signed_clearance(ring, v).min()), -1e-9)
            z0, z1 = float(v[:, 2].min()) - 1.0, float(v[:, 2].max()) + 1.0
            total = solidtools.properties(solid).volume
            try:
                part = solidtools.boolean(
                    solid, _prism(ring, z0, z1), solidtools.Boolean.INTERSECTION, tolerance
                )
                vol = total - solidtools.properties(part).volume
            except MineCoreError as exc:
                if "is empty" in str(exc):
                    vol = total
                else:
                    vol = math.nan
                    res.notes.append(f"solid {n}: volume outside not computed ({exc})")
            it = Item(
                "solid",
                n,
                "outside",
                c,
                length_outside=length,
                volume_outside=vol,
                count_outside=int((~vin).sum()),
            )
        else:
            c = min_segment_clearance(ring, a, b)
            it = Item("solid", n, _status(c, safety), c)
        res.items.append(it)
    if scene.model is not None:
        grid = scene.model.grid
        cen = grid.centroids()
        keep = np.ones(len(cen), bool)
        if select:
            if select not in scene.model.attributes:
                raise LicenceError(f"block model has no attribute {select!r}")
            sv = np.asarray(scene.model.values(select), np.float64)
            keep = np.isfinite(sv) & (sv != 0)
        cen = cen[keep]
        sc = signed_clearance(ring, cen)
        out, near = sc < 0, (sc >= 0) & (sc < safety)
        rho: Floats | None = None
        if density is not None:
            if isinstance(density, str):
                if density not in scene.model.attributes:
                    raise LicenceError(f"block model has no density attribute {density!r}")
                rho = np.asarray(scene.model.values(density), np.float64)[keep]
            else:
                rho = np.full(len(cen), float(density))
        bv = grid.block_volume
        c = float(sc.min()) if len(sc) else math.inf
        it = Item(
            "blocks",
            scene.model.name + (f" [{select} != 0]" if select else ""),
            "outside" if out.any() else "near" if near.any() else "inside",
            c,
            volume_outside=float(out.sum() * bv),
            count_outside=int(out.sum()),
            count_near=int(near.sum()),
        )
        if rho is not None:
            it.tonnes_outside = float(np.nansum(rho[out]) * bv)
            it.tonnes_near = float(np.nansum(rho[near]) * bv)
        it.detail = f"{len(cen)} blocks checked by centroid"
        res.items.append(it)
    return res


STATUS_TR = {"inside": "içeride", "near": "sınıra yakın", "outside": "DIŞARIDA"}
KIND_TR = {"string": "çizgi", "hole": "kuyu", "surface": "yüzey", "solid": "katı", "blocks": "blok"}


def report_lines(r: CheckResult) -> list[str]:
    lines = [
        f"licence {r.licence}: safety distance {r.safety:g} m, {len(r.items)} objects, "
        f"{sum(i.status == 'outside' for i in r.items)} outside, "
        f"{sum(i.status == 'near' for i in r.items)} near"
    ]
    for i in r.items:
        parts = [f"{i.status:8}", f"{i.kind:8}", i.name, f"clearance {i.clearance:,.2f} m"]
        if i.length_outside:
            parts.append(f"length outside {i.length_outside:,.2f} m")
        if i.area_outside:
            parts.append(f"area outside {i.area_outside:,.1f} m2")
        if i.volume_outside:
            parts.append(f"volume outside {i.volume_outside:,.1f} m3")
        if i.kind == "blocks":
            parts.append(f"blocks outside {i.count_outside}, near {i.count_near}")
            if i.tonnes_outside or i.tonnes_near:
                parts.append(f"t outside {i.tonnes_outside:,.0f}, near {i.tonnes_near:,.0f}")
        if i.detail:
            parts.append(i.detail)
        lines.append("  " + " | ".join(parts))
    lines += [f"note: {n}" for n in r.notes]
    return lines


def write_csv(r: CheckResult, path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "kind",
                "name",
                "status",
                "clearance_m",
                "length_outside_m",
                "area_outside_m2",
                "volume_outside_m3",
                "count_outside",
                "count_near",
                "tonnes_outside",
                "tonnes_near",
                "detail",
            ]
        )
        for i in r.items:
            w.writerow(
                [
                    i.kind,
                    i.name,
                    i.status,
                    f"{i.clearance:.3f}",
                    f"{i.length_outside:.3f}",
                    f"{i.area_outside:.3f}",
                    f"{i.volume_outside:.3f}",
                    i.count_outside,
                    i.count_near,
                    f"{i.tonnes_outside:.1f}",
                    f"{i.tonnes_near:.1f}",
                    i.detail,
                ]
            )
