"""3D view tools that run headless: clipping box, object identification, labels (E-CD-04).

The workbench 3D view and the ``minecore view`` commands use the same code, so
what the window shows inside a clipping box is what the report counts.

Clipping box
    ``ClipBox(centre, size, azimuth)``: a box of full lengths ``size`` along
    its own axes, turned in plan by ``azimuth`` degrees clockwise (the block
    model convention, ADR-0009: axis 1 points east at azimuth 0, axis 2
    north). Clipping is exact: polylines are cut at the box faces
    (``clip_polyline``), triangle meshes are cut triangle by triangle against
    the six face planes (``clip_mesh``), blocks are kept when their centroid
    lies inside (whole blocks are shown, as in plan and section filters).
    ``box_report`` gives, per layer, what lies inside: drillhole length,
    sample length and length-weighted statistics, block count, volume, mean
    and tonnes, surface true and plan area, solid volume (exact Manifold
    intersection with the box, ADR-0012) and shell area, string length.

Identification (picking)
    ``identify(scene, point, tolerance)`` lists every object within the
    tolerance of a 3D point, nearest first: the block holding the point with
    all its attributes, the drillhole (depth along the hole and the interval
    rows of every interval table at that depth), surfaces (exact nearest point
    on the triangles and the surface elevation at the point's x, y), solids
    (inside or not, distance to the shell) and strings (segment, nearest
    vertex, chainage).

Labels
    ``make_labels(scene, options, box)``: hole names, end-of-hole depths,
    depth ticks, interval values, string names and vertex elevations, object
    names and block values, each with its 3D anchor, optionally limited to a
    clipping box. They are drawn in the 3D view and written to DXF ``TEXT``
    or CSV by the CLI.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from minecore._core import MineCoreError
from minecore.blockmodel import BlockModel
from minecore.drillholes import DrillholeDatabase, FieldType, Flag, Role, ValidationReport, validate
from minecore.drillholes.workflow import HoleGeometry, hole_geometry
from minecore.project import Project
from minecore.solids import Solid, load_solid, solid_names
from minecore.strings import String, load_strings, string_names
from minecore.surfaces import Surface, load_surface, surface_names

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]

EPS = 1e-9


class ViewError(MineCoreError):
    """Invalid view request."""


# -- clipping box ------------------------------------------------------------------


@dataclass(frozen=True)
class ClipBox:
    centre: tuple[float, float, float]
    size: tuple[float, float, float]  # full lengths along the box axes
    azimuth: float = 0.0  # plan rotation, degrees clockwise (block model convention)

    def __post_init__(self) -> None:
        values = (*self.centre, *self.size, self.azimuth)
        if not all(math.isfinite(v) for v in values):
            raise ViewError("clipping box values must be finite")
        if not all(s > 0 for s in self.size):
            raise ViewError("clipping box sizes must be > 0")

    @classmethod
    def from_bounds(cls, lo: npt.ArrayLike, hi: npt.ArrayLike) -> ClipBox:
        a, b = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
        if not (b > a).all():
            raise ViewError("box maximum must exceed the minimum on every axis")
        c, s = 0.5 * (a + b), b - a
        return cls((float(c[0]), float(c[1]), float(c[2])), (float(s[0]), float(s[1]), float(s[2])))

    @property
    def axes(self) -> Floats:
        """Columns: world directions of the box axes (same as ``Grid.axes``)."""
        a = math.radians(self.azimuth)
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])

    @property
    def half(self) -> Floats:
        return 0.5 * np.asarray(self.size, np.float64)

    @property
    def volume(self) -> float:
        return float(np.prod(self.size))

    def to_local(self, points: Floats) -> Floats:
        result: Floats = (np.asarray(points, np.float64) - np.asarray(self.centre)) @ self.axes
        return result

    def contains(self, points: Floats) -> Bools:
        pts = np.asarray(points, np.float64).reshape(-1, 3)
        return np.asarray((np.abs(self.to_local(pts)) <= self.half + EPS).all(axis=1))

    def corners(self) -> Floats:
        h = self.half
        local = np.array(
            [[h[0] * (1 if b & 1 else -1), h[1] * (1 if b & 2 else -1), h[2] * (1 if b & 4 else -1)]
             for b in range(8)]
        )  # fmt: skip
        result: Floats = local @ self.axes.T + np.asarray(self.centre)
        return result

    def edges(self) -> list[Floats]:
        """The 12 box edges as 2-point polylines."""
        c = self.corners()
        pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7)]
        pairs += [(0, 4), (1, 5), (2, 6), (3, 7)]
        return [c[[a, b]] for a, b in pairs]

    def solid(self) -> Solid:
        """The box as a closed, outward-facing solid."""
        quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
        tris = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
        return Solid(self.corners(), np.asarray(tris, np.int64))

    def describe(self) -> str:
        c, s = self.centre, self.size
        text = f"centre {c[0]:.2f} {c[1]:.2f} {c[2]:.2f}, size {s[0]:g} x {s[1]:g} x {s[2]:g} m"
        return text + (f", azimuth {self.azimuth:g}" if self.azimuth else "")


def fit_box(points: Iterable[Floats], padding: float = 0.0, azimuth: float = 0.0) -> ClipBox:
    """Smallest box (in the box frame of ``azimuth``) holding all points, plus padding."""
    pts = [np.asarray(p, np.float64).reshape(-1, 3) for p in points]
    pts = [p[np.isfinite(p).all(axis=1)] for p in pts]
    allp = np.vstack([p for p in pts if len(p)]) if any(len(p) for p in pts) else None
    if allp is None:
        raise ViewError("nothing to fit the box to")
    frame = ClipBox((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), azimuth)
    loc = frame.to_local(allp)
    lo, hi = loc.min(axis=0) - padding, loc.max(axis=0) + padding
    size = np.maximum(hi - lo, 1e-3)
    centre = frame.axes @ (0.5 * (lo + hi))
    return ClipBox(
        (float(centre[0]), float(centre[1]), float(centre[2])),
        (float(size[0]), float(size[1]), float(size[2])),
        azimuth,
    )


def clip_polyline(points: Floats, box: ClipBox) -> list[Floats]:
    """Pieces of a polyline inside the box, cut exactly at its faces (Liang-Barsky)."""
    pts = np.asarray(points, np.float64)
    if len(pts) < 2:
        return []
    loc = box.to_local(pts)
    h = box.half
    p, d = loc[:-1], loc[1:] - loc[:-1]
    t0 = np.zeros(len(p))
    t1 = np.ones(len(p))
    for k in range(3):
        dk, pk = d[:, k], p[:, k]
        flat = np.abs(dk) < 1e-15
        out = flat & (np.abs(pk) > h[k] + EPS)
        t1[out] = -1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            ta = (-h[k] - pk) / dk
            tb = (h[k] - pk) / dk
        lo, hi = np.minimum(ta, tb), np.maximum(ta, tb)
        t0 = np.where(flat, t0, np.maximum(t0, lo))
        t1 = np.where(flat, t1, np.minimum(t1, hi))
    pieces: list[Floats] = []
    current: list[Floats] = []
    for i in range(len(p)):
        if t1[i] < t0[i] or (t1[i] - t0[i]) * np.linalg.norm(d[i]) < 1e-12:
            if len(current) >= 2:
                pieces.append(np.asarray(current))
            current = []
            continue
        a = pts[i] + t0[i] * (pts[i + 1] - pts[i])
        b = pts[i] + t1[i] * (pts[i + 1] - pts[i])
        if current and t0[i] > 1e-12:
            if len(current) >= 2:
                pieces.append(np.asarray(current))
            current = []
        if not current:
            current.append(a)
        current.append(b)
        if t1[i] < 1.0 - 1e-12:
            pieces.append(np.asarray(current))
            current = []
    if len(current) >= 2:
        pieces.append(np.asarray(current))
    return pieces


def _clip_polygon(poly: list[Floats], k: int, sign: float, h: float) -> list[Floats]:
    """Sutherland-Hodgman against the half-space ``sign * x_k <= h`` (local frame)."""
    out: list[Floats] = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        da, db = sign * a[k] - h, sign * b[k] - h
        if da <= 0:
            out.append(a)
        if (da < 0 < db) or (db < 0 < da):
            out.append(a + (da / (da - db)) * (b - a))
    return out


def clip_mesh(vertices: Floats, triangles: Ints, box: ClipBox) -> tuple[Floats, Ints]:
    """The part of a triangle mesh inside the box, cut exactly at the faces.

    Triangles wholly inside are kept as they are, triangles wholly outside one
    face plane are dropped, the rest are clipped polygon by polygon and fanned
    back into triangles (the box faces are not capped).
    """
    v = np.asarray(vertices, np.float64)
    t = np.asarray(triangles, np.int64).reshape(-1, 3)
    if not len(t):
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    loc = box.to_local(v)
    h = box.half
    inside_v = (np.abs(loc) <= h + EPS).all(axis=1)
    keep = inside_v[t].all(axis=1)
    lt = loc[t]  # m x 3 x 3
    outside = np.zeros(len(t), bool)
    for k in range(3):
        outside |= (lt[:, :, k] > h[k] + EPS).all(axis=1)
        outside |= (lt[:, :, k] < -h[k] - EPS).all(axis=1)
    cut = ~keep & ~outside
    used = np.unique(t[keep])
    remap = np.full(len(v), -1, np.int64)
    remap[used] = np.arange(len(used))
    out_v: list[Floats] = [v[used]]
    out_t: list[Ints] = [remap[t[keep]]]
    base = len(used)
    extra_v: list[Floats] = []
    extra_t: list[tuple[int, int, int]] = []
    for row in np.flatnonzero(cut):
        poly = [lt[row, 0], lt[row, 1], lt[row, 2]]
        for k in range(3):
            for sign in (1.0, -1.0):
                poly = _clip_polygon(poly, k, sign, h[k])
                if len(poly) < 3:
                    break
            if len(poly) < 3:
                break
        if len(poly) < 3:
            continue
        first = base + len(extra_v)
        extra_v.extend(poly)
        for j in range(1, len(poly) - 1):
            extra_t.append((first, first + j, first + j + 1))
    if extra_v:
        world = np.asarray(extra_v) @ box.axes.T + np.asarray(box.centre)
        out_v.append(world)
        out_t.append(np.asarray(extra_t, np.int64))
    verts = np.vstack(out_v)
    tris = np.vstack(out_t) if out_t else np.zeros((0, 3), np.int64)
    return verts, tris


def triangle_areas(vertices: Floats, triangles: Ints) -> tuple[Floats, Floats]:
    """True (3D) and plan areas of each triangle."""
    if not len(triangles):
        return np.zeros(0), np.zeros(0)
    local = vertices - vertices.min(axis=0)
    a, b, c = (local[triangles[:, i]] for i in range(3))
    n = np.cross(b - a, c - a)
    return 0.5 * np.linalg.norm(n, axis=1), 0.5 * np.abs(n[:, 2])


def polyline_length(points: Floats) -> float:
    p = np.asarray(points, np.float64)
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0


# -- scene -------------------------------------------------------------------------


@dataclass
class IntervalTable:
    name: str
    holes: list[str]
    start: Floats
    end: Floats
    columns: dict[str, list[Any]]  # field name -> values (numeric as float, else text)
    numeric: set[str]


@dataclass
class Scene:
    """Project objects loaded once for clipping, identification and labels."""

    holes: dict[str, HoleGeometry] = field(default_factory=dict)
    intervals: dict[str, IntervalTable] = field(default_factory=dict)
    model: BlockModel | None = None
    surfaces: dict[str, Surface] = field(default_factory=dict)
    solids: dict[str, Solid] = field(default_factory=dict)
    strings: dict[str, list[String]] = field(default_factory=dict)

    @classmethod
    def load(  # noqa: PLR0913 - one switch per layer
        cls,
        project: Project,
        *,
        db: DrillholeDatabase | None = None,
        report: ValidationReport | None = None,
        model: str | None = None,
        surfaces: Sequence[str] | None = None,
        solids: Sequence[str] | None = None,
        strings: Sequence[str] | None = None,
        drillholes: bool = True,
    ) -> Scene:
        """``None`` for a layer list means every object of that kind in the project."""
        scene = cls()
        if drillholes:
            if db is None:
                dbs = project.objects("drillhole_db")
                db = DrillholeDatabase(project, dbs[0].object_id) if dbs else None
            if db is not None and db.tables_with_role(Role.COLLAR):
                report = report or validate(db)
                scene.holes = hole_geometry(db, report)
                scene.intervals = _interval_tables(db, report)
        if model:
            scene.model = BlockModel.open(project, model)
        for n in surface_names(project) if surfaces is None else surfaces:
            scene.surfaces[n] = load_surface(project, n)
        for n in solid_names(project) if solids is None else solids:
            scene.solids[n] = load_solid(project, n)
        for n in string_names(project) if strings is None else strings:
            scene.strings[n] = load_strings(project, n)
        return scene

    def interval_path(self, hole: str, start: float, end: float) -> Floats:
        """Desurveyed path of a downhole interval through every survey station inside it."""
        g = self.holes[hole]
        st = g.station_depth[(g.station_depth > start) & (g.station_depth < end)]
        return g.at(np.concatenate([[start], st, [end]]))


def _interval_tables(db: DrillholeDatabase, report: ValidationReport) -> dict[str, IntervalTable]:
    out: dict[str, IntervalTable] = {}
    for info in db.tables_with_role(Role.INTERVAL):
        data = db.table(info.name)
        use = np.asarray(report.usable[info.name], bool)
        ids = np.array(data.column("hole_id").to_pylist(), dtype=object)[use]
        start = np.asarray(data.column("from").to_numpy(), np.float64)[use]
        end = np.asarray(data.column("to").to_numpy(), np.float64)[use]
        columns: dict[str, list[Any]] = {}
        numeric: set[str] = set()
        for spec in info.fields:
            if spec.name.endswith("_coverage") or spec.name.startswith("mid_"):
                continue
            raw = data.column(spec.name)
            if spec.type is FieldType.NUMERIC:
                vals = np.asarray(raw.to_numpy(zero_copy_only=False), np.float64)
                flags = np.asarray(data.column(spec.flag_column).to_numpy(zero_copy_only=False))
                vals = np.where(flags >= Flag.MISSING, np.nan, vals)
                columns[spec.name] = vals[use].tolist()
                numeric.add(spec.name)
            else:
                text = raw.cast("string").to_pylist()
                columns[spec.name] = [text[i] for i in np.flatnonzero(use)]
        out[info.name] = IntervalTable(info.name, ids.tolist(), start, end, columns, numeric)
    return out


# -- box report --------------------------------------------------------------------


@dataclass(frozen=True)
class SampleStats:
    table: str
    field: str
    intervals: int  # intervals with some length inside
    length: float  # length inside, m
    mean: float  # length-weighted over the length inside
    minimum: float
    maximum: float


@dataclass
class BoxReport:
    box: ClipBox
    holes: int = 0
    hole_length: float = 0.0
    samples: list[SampleStats] = field(default_factory=list)
    blocks: int = 0
    block_volume: float = 0.0
    block_attribute: str | None = None
    block_mean: float = math.nan
    block_tonnes: float = math.nan
    surfaces: dict[str, tuple[float, float]] = field(default_factory=dict)  # true, plan area
    solids: dict[str, tuple[float, float]] = field(default_factory=dict)  # volume, shell area
    strings: dict[str, tuple[int, float]] = field(default_factory=dict)  # pieces, length
    notes: list[str] = field(default_factory=list)


def clipped_hole(scene: Scene, hole: str, box: ClipBox) -> list[Floats]:
    g = scene.holes[hole]
    return clip_polyline(scene.interval_path(hole, 0.0, _hole_end(g)), box)


def _hole_end(g: HoleGeometry) -> float:
    return g.depth if math.isfinite(g.depth) else float(g.station_depth.max())


def interval_inside(scene: Scene, table: str, box: ClipBox) -> Floats:
    """Length of each interval row that lies inside the box."""
    t = scene.intervals[table]
    out = np.zeros(len(t.holes))
    for i, hole in enumerate(t.holes):
        if hole not in scene.holes or not t.end[i] > t.start[i]:
            continue
        path = scene.interval_path(hole, float(t.start[i]), float(t.end[i]))
        out[i] = sum(polyline_length(p) for p in clip_polyline(path, box))
    return out


def box_report(  # noqa: PLR0912, PLR0913, PLR0915 - one section per layer
    scene: Scene,
    box: ClipBox,
    *,
    drill: Sequence[tuple[str, str]] = (),
    attribute: str | None = None,
    density: str | float | None = None,
    tolerance: float = 1e-3,
) -> BoxReport:
    """What lies inside the box, layer by layer (see the module text)."""
    from minecore import solidtools  # noqa: PLC0415

    r = BoxReport(box)
    for hole in scene.holes:
        length = sum(polyline_length(p) for p in clipped_hole(scene, hole, box))
        if length > 0:
            r.holes += 1
            r.hole_length += length
    for table, fld in drill:
        if table not in scene.intervals:
            raise ViewError(f"no interval table {table!r}")
        itab = scene.intervals[table]
        if fld not in itab.numeric:
            raise ViewError(f"table {table!r} has no numeric field {fld!r}")
        inside = interval_inside(scene, table, box)
        vals = np.asarray(itab.columns[fld], np.float64)
        ok = (inside > 0) & np.isfinite(vals)
        w = inside[ok]
        r.samples.append(
            SampleStats(
                table,
                fld,
                int(ok.sum()),
                float(w.sum()),
                float((vals[ok] * w).sum() / w.sum()) if w.sum() > 0 else math.nan,
                float(vals[ok].min()) if ok.any() else math.nan,
                float(vals[ok].max()) if ok.any() else math.nan,
            )
        )
    if scene.model is not None:
        grid = scene.model.grid
        keep = box.contains(grid.centroids())
        r.blocks = int(keep.sum())
        r.block_volume = r.blocks * grid.block_volume
        if attribute:
            if attribute not in scene.model.attributes:
                raise ViewError(f"block model has no attribute {attribute!r}")
            vals = np.asarray(scene.model.values(attribute), np.float64)[keep]
            r.block_attribute = attribute
            ok = np.isfinite(vals)
            r.block_mean = float(vals[ok].mean()) if ok.any() else math.nan
            if density is not None:
                if isinstance(density, str):
                    if density not in scene.model.attributes:
                        raise ViewError(f"block model has no density attribute {density!r}")
                    rho = np.asarray(scene.model.values(density), np.float64)[keep]
                else:
                    rho = np.full(r.blocks, float(density))
                tonnes = rho * grid.block_volume
                r.block_tonnes = float(np.nansum(tonnes))
                wb = ok & np.isfinite(tonnes)
                if wb.any() and tonnes[wb].sum() > 0:
                    r.block_mean = float((vals[wb] * tonnes[wb]).sum() / tonnes[wb].sum())
        r.notes.append("blocks are counted by centroid inside the box")
    for name, surface in scene.surfaces.items():
        v, t = clip_mesh(surface.points, surface.triangles(), box)
        true, plan = triangle_areas(v, t)
        r.surfaces[name] = (float(true.sum()), float(plan.sum()))
    box_solid = box.solid()
    for name, solid in scene.solids.items():
        v, t = clip_mesh(solid.vertices, solid.triangles, box)
        area = float(triangle_areas(v, t)[0].sum())
        volume = 0.0
        if len(t):
            try:
                part = solidtools.boolean(
                    solid, box_solid, solidtools.Boolean.INTERSECTION, tolerance
                )
                volume = part.volume()
            except MineCoreError as exc:
                if "empty" not in str(exc):
                    volume = math.nan
                    r.notes.append(f"solid {name}: volume not computed ({exc})")
        r.solids[name] = (volume, area)
    for name, items in scene.strings.items():
        pieces = 0
        length = 0.0
        for st in items:
            pts = np.vstack([st.points, st.points[:1]]) if st.closed else st.points
            cut = clip_polyline(pts, box)
            pieces += len(cut)
            length += sum(polyline_length(p) for p in cut)
        r.strings[name] = (pieces, length)
    return r


# -- identification ----------------------------------------------------------------


@dataclass(frozen=True)
class Hit:
    kind: str  # block, hole, surface, solid, string
    name: str
    distance: float
    point: tuple[float, float, float]  # nearest point on the object
    info: dict[str, Any]

    def describe(self) -> str:
        details = ", ".join(f"{k}={_fmt(v)}" for k, v in self.info.items())
        return f"{self.kind} {self.name} (d={self.distance:.3f} m): {details}"


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return "-" if not math.isfinite(v) else f"{v:.6g}"
    return str(v)


def closest_on_segments(p: Floats, a: Floats, b: Floats) -> tuple[Floats, Floats]:
    """Nearest point on each segment a-b to p, and its parameter t in [0, 1]."""
    d = b - a
    dd = np.einsum("ij,ij->i", d, d)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(dd > 0, np.einsum("ij,ij->i", p - a, d) / dd, 0.0)
    t = np.clip(t, 0.0, 1.0)
    return a + t[:, None] * d, t


def closest_on_triangles(p: Floats, a: Floats, b: Floats, c: Floats) -> Floats:
    """Nearest point on each triangle (rows of a, b, c) to the point p (Ericson 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        v = np.where(denom != 0, vb / denom, 0.0)
        w = np.where(denom != 0, vc / denom, 0.0)
        out = a + v[:, None] * ab + w[:, None] * ac  # interior
        # edges
        t_ab = d1 / (d1 - d3)
        e_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        t_ac = d2 / (d2 - d6)
        e_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        t_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        e_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    out = np.where(e_bc[:, None], b + np.nan_to_num(t_bc)[:, None] * (c - b), out)
    out = np.where(e_ac[:, None], a + np.nan_to_num(t_ac)[:, None] * ac, out)
    out = np.where(e_ab[:, None], a + np.nan_to_num(t_ab)[:, None] * ab, out)
    # vertices
    out = np.where(((d6 >= 0) & (d5 <= d6))[:, None], c, out)
    out = np.where(((d3 >= 0) & (d4 <= d3))[:, None], b, out)
    out = np.where(((d1 <= 0) & (d2 <= 0))[:, None], a, out)
    return np.asarray(out, np.float64)


def _nearest_on_mesh(p: Floats, v: Floats, t: Ints, tol: float) -> tuple[float, Floats, int]:
    tri = v[t]
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    near = np.flatnonzero(((lo - tol <= p) & (p <= hi + tol)).all(axis=1))
    if not len(near):
        return math.inf, p, -1
    q = closest_on_triangles(p, tri[near, 0], tri[near, 1], tri[near, 2])
    dist = np.linalg.norm(q - p, axis=1)
    k = int(np.argmin(dist))
    return float(dist[k]), q[k], int(near[k])


def _values_at(scene: Scene, hole: str, depth: float) -> dict[str, Any]:
    info: dict[str, Any] = {}
    for t in scene.intervals.values():
        rows = [
            i
            for i, h in enumerate(t.holes)
            if h == hole and t.start[i] <= depth + EPS and depth < t.end[i] + EPS
        ]
        for i in rows[:1]:
            info[f"{t.name}.from-to"] = f"{t.start[i]:g}-{t.end[i]:g}"
            for name, col in t.columns.items():
                info[f"{t.name}.{name}"] = col[i]
    return info


def identify(  # noqa: PLR0912, PLR0915 - one pass per object kind
    scene: Scene, point: npt.ArrayLike, tolerance: float = 5.0
) -> list[Hit]:
    """Objects within ``tolerance`` m of ``point``, nearest first (see the module text)."""
    if not tolerance >= 0:
        raise ViewError("tolerance must be >= 0")
    p = np.asarray(point, np.float64).reshape(3)
    if not np.isfinite(p).all():
        raise ViewError("point must be finite")
    hits: list[Hit] = []
    if scene.model is not None:
        grid = scene.model.grid
        ijk = grid.cell_index(p[None, :])[0]
        if ((ijk >= 0) & (ijk < np.asarray(grid.count))).all():
            i, j, k = (int(x) for x in ijk)
            index = i + grid.count[0] * (j + grid.count[1] * k)
            centre = grid.to_world(((ijk + 0.5) * np.asarray(grid.size))[None, :])[0]
            info: dict[str, Any] = {"i": i, "j": j, "k": k, "block": index}
            info |= {"xc": float(centre[0]), "yc": float(centre[1]), "zc": float(centre[2])}
            for attr in scene.model.attributes:
                info[attr] = float(scene.model.values(attr)[index])
            hits.append(Hit("block", scene.model.name, 0.0, tuple(p), info))  # type: ignore[arg-type]
    for hole, g in scene.holes.items():
        end = _hole_end(g)
        depths = np.unique(np.concatenate([np.linspace(0.0, end, 200), g.station_depth]))
        depths = depths[depths <= end]
        pts = g.at(depths)
        if len(pts) < 2:
            continue
        q, t = closest_on_segments(p, pts[:-1], pts[1:])
        dist = np.linalg.norm(q - p, axis=1)
        s = int(np.argmin(dist))
        if dist[s] > tolerance:
            continue
        depth = float(depths[s] + t[s] * (depths[s + 1] - depths[s]))
        # refine on the true (curved) desurvey around the chord
        fine = np.linspace(depths[s], depths[s + 1], 41)
        fp = g.at(fine)
        fd = np.linalg.norm(fp - p, axis=1)
        f = int(np.argmin(fd))
        depth, q_best, d_best = float(fine[f]), fp[f], float(fd[f])
        info = {"depth": depth, "hole_depth": end, "x": q_best[0], "y": q_best[1], "z": q_best[2]}
        info |= _values_at(scene, hole, depth)
        hits.append(Hit("hole", hole, d_best, tuple(q_best), info))
    for name, surface in scene.surfaces.items():
        d, q, tri = _nearest_on_mesh(p, surface.points, surface.triangles(), tolerance)
        if d > tolerance:
            continue
        z, outside = surface.elevation(p[None, :2])
        info = {"triangle": tri, "x": q[0], "y": q[1], "z": q[2]}
        if not outside:
            info |= {"surface_z_at_xy": float(z[0]), "dz": float(p[2] - z[0])}
        hits.append(Hit("surface", name, d, tuple(q), info))
    for name, solid in scene.solids.items():
        d, q, tri = _nearest_on_mesh(p, solid.vertices, solid.triangles, tolerance)
        inside = bool(solid.inside(p[None, :])[0])
        if not inside and d > tolerance:
            continue
        if not math.isfinite(d):
            d, q, tri = _nearest_on_mesh(p, solid.vertices, solid.triangles, math.inf)
        info = {"inside": inside, "shell_distance": d, "triangle": tri, "volume": solid.volume()}
        hits.append(Hit("solid", name, 0.0 if inside else d, tuple(q), info))
    for name, items in scene.strings.items():
        for n, st in enumerate(items, start=1):
            pts = np.vstack([st.points, st.points[:1]]) if st.closed else st.points
            if len(pts) < 2:
                continue
            q, t = closest_on_segments(p, pts[:-1], pts[1:])
            dist = np.linalg.norm(q - p, axis=1)
            s = int(np.argmin(dist))
            if dist[s] > tolerance:
                continue
            seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            chain = float(seg[:s].sum() + t[s] * seg[s])
            vert = s if t[s] < 0.5 else (s + 1) % len(st.points)
            info = {
                "string": n,
                "segment": s + 1,
                "vertex": vert + 1,
                "vertex_z": float(st.points[vert, 2]),
                "chainage": chain,
                "length": float(seg.sum()),
                "closed": st.closed,
            }
            if st.layer:
                info["layer"] = st.layer
            hits.append(Hit("string", name, float(dist[s]), tuple(q[s]), info))
    hits.sort(key=lambda h: h.distance)
    return hits


# -- labels ------------------------------------------------------------------------


@dataclass(frozen=True)
class Label:
    position: tuple[float, float, float]
    text: str
    layer: str  # hole, depth, interval, string, object, block


@dataclass(frozen=True)
class LabelOptions:
    hole_names: bool = True
    hole_depth: bool = False  # end-of-hole depth at the toe
    depth_ticks: float = 0.0  # depth labels along holes every N m (0 = none)
    interval: tuple[str, str] | None = None  # table, field: value at each interval midpoint
    decimals: int = 2
    interval_minimum: float | None = None  # numeric: label only values >= this
    string_names: bool = False
    string_z_every: int = 0  # elevation at every N-th string vertex (0 = none)
    object_names: bool = False  # surface and solid names
    block_attribute: str | None = None  # value at block centroids
    block_limit: int = 5000

    def __post_init__(self) -> None:
        if self.depth_ticks < 0 or self.string_z_every < 0 or self.decimals < 0:
            raise ViewError("label spacing and decimals must be >= 0")


def _num(v: float, decimals: int) -> str:
    return f"{v:.{decimals}f}"


def make_labels(  # noqa: PLR0912, PLR0915 - one block per label kind
    scene: Scene,
    options: LabelOptions,
    box: ClipBox | None = None,
    keep: Bools | None = None,
) -> tuple[list[Label], list[str]]:
    """Labels and notes. ``keep``: optional block mask (e.g. the blocks shown)."""
    labels: list[Label] = []
    notes: list[str] = []

    def add(pos: Floats, text: str, layer: str) -> None:
        labels.append(Label((float(pos[0]), float(pos[1]), float(pos[2])), text, layer))

    for hole, g in scene.holes.items():
        end = _hole_end(g)
        if options.hole_names:
            add(np.asarray(g.collar), hole, "hole")
        if options.hole_depth:
            add(g.at(np.array([end]))[0], f"{hole} {end:.1f} m", "depth")
        if options.depth_ticks > 0:
            ticks = np.arange(options.depth_ticks, end + EPS, options.depth_ticks)
            for d, pos in zip(ticks, g.at(ticks), strict=True):
                add(pos, f"{d:g}", "depth")
    if options.interval is not None:
        table, fld = options.interval
        if table not in scene.intervals or fld not in scene.intervals[table].columns:
            raise ViewError(f"no interval field {table}/{fld}")
        t = scene.intervals[table]
        numeric = fld in t.numeric
        for i, hole in enumerate(t.holes):
            if hole not in scene.holes:
                continue
            value = t.columns[fld][i]
            if numeric:
                if not math.isfinite(value):
                    continue
                if options.interval_minimum is not None and value < options.interval_minimum:
                    continue
                text = _num(value, options.decimals)
            else:
                if value in (None, ""):
                    continue
                text = str(value)
            mid = 0.5 * (t.start[i] + t.end[i])
            add(scene.holes[hole].at(np.array([mid]))[0], text, "interval")
    for name, items in scene.strings.items():
        for n, st in enumerate(items, start=1):
            if options.string_names:
                add(st.points[0], f"{name}:{n}" if len(items) > 1 else name, "string")
            if options.string_z_every > 0:
                for pos in st.points[:: options.string_z_every]:
                    add(pos, _num(pos[2], options.decimals), "string")
    if options.object_names:
        for name, surface in scene.surfaces.items():
            c = surface.points[:, :2].mean(axis=0)
            k = int(np.argmin(np.linalg.norm(surface.points[:, :2] - c, axis=1)))
            add(surface.points[k], name, "object")
        for name, solid in scene.solids.items():
            add(solid.vertices[solid.vertices[:, 2].argmax()], name, "object")
    if options.block_attribute is not None:
        if scene.model is None or options.block_attribute not in scene.model.attributes:
            raise ViewError(f"no block attribute {options.block_attribute!r}")
        grid = scene.model.grid
        cent = grid.centroids()
        vals = np.asarray(scene.model.values(options.block_attribute), np.float64)
        mask = np.isfinite(vals) if keep is None else (keep & np.isfinite(vals))
        if box is not None:
            mask &= box.contains(cent)
        count = int(mask.sum())
        if count > options.block_limit:
            notes.append(
                f"{count:,} blocks exceed the label limit {options.block_limit:,}; "
                "narrow the box or section"
            )
        else:
            for pos, v in zip(cent[mask], vals[mask], strict=True):
                add(pos, _num(v, options.decimals), "block")
    if box is not None and labels:
        within = box.contains(np.array([lb.position for lb in labels]))
        labels = [lb for lb, ok in zip(labels, within, strict=True) if ok]
    return labels, notes


def report_lines(scene: Scene, r: BoxReport) -> list[str]:
    """The box report as text lines (CLI and workbench)."""
    lines = [f"box: {r.box.describe()}, volume {r.box.volume:,.0f} m3"]
    if scene.holes:
        lines.append(f"holes {r.holes}, length {r.hole_length:.2f} m")
    for s in r.samples:
        lines.append(
            f"{s.table}/{s.field}: {s.intervals} intervals, {s.length:.2f} m, mean {s.mean:.4g}"
            f" (length-weighted), min {s.minimum:.4g}, max {s.maximum:.4g}"
        )
    if scene.model is not None:
        text = f"blocks {r.blocks:,}, volume {r.block_volume:,.0f} m3"
        if r.block_attribute:
            text += f", mean {r.block_attribute} {r.block_mean:.4g}"
        if math.isfinite(r.block_tonnes):
            text += f", tonnes {r.block_tonnes:,.0f}"
        lines.append(text)
    for name, (true, plan) in r.surfaces.items():
        lines.append(f"surface {name}: area {true:,.2f} m2 (plan {plan:,.2f} m2)")
    for name, (volume, area) in r.solids.items():
        lines.append(f"solid {name}: volume inside {volume:,.3f} m3, shell area {area:,.2f} m2")
    for name, (pieces, length) in r.strings.items():
        lines.append(f"strings {name}: {pieces} pieces, length {length:,.2f} m")
    lines += [f"note: {note}" for note in r.notes]
    return lines


def write_clipped_dxf(scene: Scene, box: ClipBox, path: Any) -> int:
    """Clipped holes, strings, surfaces and solids plus the box edges, as DXF."""
    from minecore.io.dxf import Polyline, write_dxf  # noqa: PLC0415

    lines = [Polyline("KUTU", e, closed=False) for e in box.edges()]
    for hole in scene.holes:
        lines += [Polyline(f"SONDAJ_{hole}", p, False) for p in clipped_hole(scene, hole, box)]
    for name, items in scene.strings.items():
        for st in items:
            pts = np.vstack([st.points, st.points[:1]]) if st.closed else st.points
            lines += [Polyline(name, p, False) for p in clip_polyline(pts, box)]
    faces = []
    for name, surface in scene.surfaces.items():
        v, t = clip_mesh(surface.points, surface.triangles(), box)
        if len(t):
            faces.append((name, v[t]))
    for name, solid in scene.solids.items():
        v, t = clip_mesh(solid.vertices, solid.triangles, box)
        if len(t):
            faces.append((name, v[t]))
    return write_dxf(path, lines, faces)
