"""Plan and section drawing sheets at a true print scale (E-CD-05, catalogue TP04).

A sheet is one paper page (ISO A4-A0, landscape or portrait) with:

* a map viewport whose size on paper times the scale is exactly the ground
  window it shows (1 mm on paper = ``scale`` mm on the ground; sections may
  carry a vertical exaggeration chosen by the user);
* a coordinate grid at a user interval (lines or crosses) labelled at the
  frame: eastings and northings on plans, chainage and elevation on sections;
* a side column with the view heading, north arrow (plans), layer legend,
  colour bars, a key plan showing where a section lies, a scale bar and a
  title block whose fields are all the user's.

Views:

* ``PlanView``: looking down. With a level ``z`` the block model is sliced at
  that level and solids are cut there; strings, holes and samples are kept
  within the slab ``|z - level| <= width / 2``. Without a level strings and
  hole traces are drawn in full and surfaces as contours (user interval) or
  their footprint outline. ``index`` lines are drawn as a section index.
* ``SectionLine``: a vertical section along any plan line (start point,
  azimuth, length), not only north-south or east-west. The block model is cut
  exactly along the line (each block over the stretch the plane crosses, also
  for rotated models), surfaces are traced exactly (a breakpoint at every
  triangle edge), solids are cut by the plane, and strings, hole traces and
  samples are clipped to the slab around the plane and projected onto it.

``section_series`` makes parallel sections every ``spacing`` m (for example
every 25 m along strike) and ``draw_sheets`` writes them all at one common
scale, with an optional plan index page, as a multi-page PDF or one PNG/SVG
file per page.

Sheet frame: horizontal axis of a section points along the azimuth, the
viewer stands on the right-hand side of the line and looks across it, so the
looking direction is ``azimuth - 90``. ``section_series`` steps away from the
viewer (along the looking direction).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from minecore._core import MineCoreError
from minecore.blockmodel import BlockModel, Grid
from minecore.blockmodel.workflow import interval_samples
from minecore.drillholes import DrillholeDatabase
from minecore.drillholes.workflow import HoleGeometry, hole_geometry
from minecore.project import Project
from minecore.solids import Solid, load_solid
from minecore.strings import load_strings
from minecore.surfaces import Surface, load_surface

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

PAPER_MM = {  # landscape width, height (ISO 216)
    "A4": (297.0, 210.0),
    "A3": (420.0, 297.0),
    "A2": (594.0, 420.0),
    "A1": (841.0, 594.0),
    "A0": (1189.0, 841.0),
}
STANDARD_SCALES = (
    100,
    200,
    250,
    500,
    1000,
    1250,
    2000,
    2500,
    5000,
    10000,
    20000,
    25000,
    50000,
    100000,
)
MARGIN = 10.0  # mm, paper edge to frame
MIN_GRID_MM = 20.0  # auto grid: lines at least this far apart on paper
COLOURS = ("#d32f2f", "#1976d2", "#388e3c", "#7b1fa2", "#f57c00", "#00838f", "#5d4037")


class SheetError(MineCoreError):
    """Invalid sheet request."""


# -- views -------------------------------------------------------------------------


@dataclass(frozen=True)
class SectionLine:
    """Vertical section plane through a plan line."""

    x: float
    y: float
    azimuth: float  # degrees clockwise from grid north, direction of the chainage axis
    length: float
    name: str = "A"

    def __post_init__(self) -> None:
        if not (math.isfinite(self.length) and self.length > 0):
            raise SheetError("a section line needs a length > 0 m")
        if not all(math.isfinite(v) for v in (self.x, self.y, self.azimuth)):
            raise SheetError("the section line start and azimuth must be finite")

    @classmethod
    def through(cls, a: Sequence[float], b: Sequence[float], name: str = "A") -> SectionLine:
        dx, dy = float(b[0]) - float(a[0]), float(b[1]) - float(a[1])
        return cls(
            float(a[0]),
            float(a[1]),
            math.degrees(math.atan2(dx, dy)) % 360.0,
            math.hypot(dx, dy),
            name,
        )

    @property
    def direction(self) -> Floats:
        r = math.radians(self.azimuth)
        return np.array([math.sin(r), math.cos(r)])

    @property
    def normal(self) -> Floats:
        """Unit plan normal pointing to the viewer's side (right of the line)."""
        r = math.radians(self.azimuth)
        return np.array([math.cos(r), -math.sin(r)])

    @property
    def look_azimuth(self) -> float:
        return (self.azimuth - 90.0) % 360.0

    @property
    def end(self) -> Floats:
        return np.array([self.x, self.y]) + self.length * self.direction

    def offset(self, distance: float, name: str) -> SectionLine:
        """Parallel line ``distance`` m along the looking direction."""
        p = np.array([self.x, self.y]) - distance * self.normal
        return replace(self, x=float(p[0]), y=float(p[1]), name=name)

    def chainage(self, xy: Floats) -> Floats:
        return (np.asarray(xy)[..., :2] - [self.x, self.y]) @ self.direction

    def distance(self, xy: Floats) -> Floats:
        """Signed distance from the plane (positive on the viewer's side)."""
        return (np.asarray(xy)[..., :2] - [self.x, self.y]) @ self.normal


@dataclass(frozen=True)
class PlanView:
    z: float | None = None  # slice level; None = full plan projection
    index: tuple[SectionLine, ...] = ()
    name: str = "Plan"


View = PlanView | SectionLine


def section_series(
    first: SectionLine, spacing: float, count: int, prefix: str = "S"
) -> list[SectionLine]:
    """``count`` parallel sections ``spacing`` m apart, named prefix-01, prefix-02, ..."""
    if not (math.isfinite(spacing) and spacing > 0) or count < 1:
        raise SheetError("section spacing must be > 0 m and the count at least 1")
    width = max(2, len(str(count)))
    return [first.offset(k * spacing, f"{prefix}-{k + 1:0{width}d}") for k in range(count)]


# -- contents and page set-up ------------------------------------------------------


@dataclass(frozen=True)
class Layers:
    model: str | None = None
    attribute: str | None = None
    classes: tuple[float, ...] = ()  # class limits for the block colours (empty = continuous)
    drill: tuple[str, str] | None = None  # (table, numeric field) for samples
    holes: bool = False  # hole traces (also on when ``drill`` is set)
    hole_labels: bool = True
    surfaces: tuple[str, ...] = ()
    contour_interval: float = 0.0  # plan: surface contours every N m (0 = outline only)
    solids: tuple[str, ...] = ()
    strings: tuple[str, ...] = ()
    width: float = 10.0  # slab thickness (m) for strings, holes and samples

    def __post_init__(self) -> None:
        if not (math.isfinite(self.width) and self.width > 0):
            raise SheetError("the slab width must be > 0 m")
        if self.contour_interval < 0:
            raise SheetError("the contour interval must be >= 0 m")
        if list(self.classes) != sorted(self.classes) or len(set(self.classes)) != len(
            self.classes
        ):
            raise SheetError("class limits must be increasing")


@dataclass(frozen=True)
class TitleBlock:
    company: str = ""
    project: str = ""
    title: str = ""
    drawn_by: str = ""
    checked_by: str = ""
    sheet_no: str = ""
    coordinate_system: str = ""
    notes: str = ""
    drawing_date: str = ""  # empty = today


@dataclass(frozen=True)
class SheetSpec:
    paper: str = "A3"
    portrait: bool = False
    scale: int | None = None  # 1:scale; None = smallest standard scale that fits
    grid: float | None = None  # grid interval in m; None = automatic
    grid_style: str = "lines"  # "lines" or "crosses"
    exaggeration: float = 1.0  # sections: vertical exaggeration
    window: tuple[float, float, float, float] | None = None  # (h0, v0, h1, v1) ground window
    centre: tuple[float, float] | None = None  # centre of the window at a fixed scale
    title: TitleBlock = field(default_factory=TitleBlock)
    dpi: int = 200  # raster output only

    def __post_init__(self) -> None:
        if self.paper not in PAPER_MM:
            raise SheetError(f"paper must be one of {', '.join(PAPER_MM)}")
        if self.scale is not None and not self.scale > 0:
            raise SheetError("the scale must be > 0 (1:scale)")
        if self.grid is not None and not self.grid > 0:
            raise SheetError("the grid interval must be > 0 m")
        if self.grid_style not in ("lines", "crosses"):
            raise SheetError("grid style is 'lines' or 'crosses'")
        if not (math.isfinite(self.exaggeration) and self.exaggeration > 0):
            raise SheetError("the vertical exaggeration must be > 0")
        if self.window is not None and not (
            self.window[2] > self.window[0] and self.window[3] > self.window[1]
        ):
            raise SheetError("the window must be (h0, v0, h1, v1) with h1 > h0 and v1 > v0")

    @property
    def paper_mm(self) -> tuple[float, float]:
        w, h = PAPER_MM[self.paper]
        return (h, w) if self.portrait else (w, h)


@dataclass(frozen=True)
class Layout:
    """Sheet regions in mm from the paper's lower-left corner: (x, y, width, height)."""

    paper: tuple[float, float]
    viewport: tuple[float, float, float, float]
    column: tuple[float, float, float, float]


def layout(spec: SheetSpec) -> Layout:
    w, h = spec.paper_mm
    col_w = 70.0 if min(w, h) <= 210.0 else 85.0
    left, bottom, top = MARGIN + 16.0, MARGIN + 10.0, 8.0
    vp = (left, bottom, w - MARGIN - col_w - 4.0 - left, h - MARGIN - top - bottom)
    if vp[2] < 60 or vp[3] < 60:
        raise SheetError("the paper is too small for a sheet")
    return Layout((w, h), vp, (w - MARGIN - col_w, MARGIN, col_w, h - 2 * MARGIN))


def nice_interval(minimum: float) -> float:
    """Smallest 1, 2, 2.5 or 5 x 10^k that is >= ``minimum``."""
    if not minimum > 0:
        return 1.0
    k = math.floor(math.log10(minimum))
    for m in (1.0, 2.0, 2.5, 5.0, 10.0):
        if m * 10.0**k >= minimum * (1 - 1e-12):
            return m * 10.0**k
    return 10.0 ** (k + 1)  # pragma: no cover - the loop always returns


def fit_scale(extent_h: float, extent_v: float, vp_mm: tuple[float, float], ve: float) -> int:
    """Smallest standard scale at which a ground extent fits the viewport."""
    need = max(extent_h * 1000.0 / vp_mm[0], extent_v * ve * 1000.0 / vp_mm[1], 1e-9)
    for s in STANDARD_SCALES:
        if s >= need * (1 - 1e-9):
            return s
    return int(nice_interval(need))


# -- geometry ----------------------------------------------------------------------


def plane_cut(tri: Floats, d: Floats) -> Floats:
    """Segments (m x 2 x 3) where triangles (n x 3 x 3) cross the zero set of ``d`` (n x 3)."""
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)  # vertices on the plane count as positive
    pos = d > 0
    crossing = pos.any(axis=1) & ~pos.all(axis=1)
    t3, d3 = tri[crossing], d[crossing]
    out = np.zeros((len(t3), 2, 3))
    filled = np.zeros(len(t3), np.int64)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        hit = (d3[:, a] > 0) != (d3[:, b] > 0)
        s = d3[hit, a] / (d3[hit, a] - d3[hit, b])
        p = t3[hit, a] + s[:, None] * (t3[hit, b] - t3[hit, a])
        rows = np.flatnonzero(hit)
        out[rows, filled[rows]] = p
        filled[rows] += 1
    return np.asarray(out[filled == 2], np.float64)


def clip_to_slab(points: Floats, d: Floats, half: float) -> list[Floats]:
    """Pieces of a polyline (n x k) where ``|d| <= half``, cut exactly at the slab faces."""
    pieces: list[Floats] = []
    current: list[Floats] = []
    for i in range(len(points) - 1):
        p, q, dp = points[i], points[i + 1], float(d[i])
        dd = float(d[i + 1]) - dp
        t0, t1 = 0.0, 1.0
        if abs(dd) < 1e-15:
            if abs(dp) > half:
                t0, t1 = 1.0, 0.0
        else:
            ta, tb = (half - dp) / dd, (-half - dp) / dd
            t0, t1 = max(0.0, min(ta, tb)), min(1.0, max(ta, tb))
        if t1 < t0 or (t1 == t0 and current == []):
            if len(current) >= 2:
                pieces.append(np.asarray(current))
            current = []
            continue
        if t0 > 0.0 and current:
            if len(current) >= 2:
                pieces.append(np.asarray(current))
            current = []
        if not current:
            current.append(p + t0 * (q - p))
        current.append(p + t1 * (q - p))
        if t1 < 1.0:
            if len(current) >= 2:
                pieces.append(np.asarray(current))
            current = []
    if len(current) >= 2:
        pieces.append(np.asarray(current))
    return pieces


def piercings(points: Floats, d: Floats) -> Floats:
    """Points where a polyline crosses ``d = 0`` (k x columns)."""
    a, b = d[:-1], d[1:]
    hit = ((a > 0) & (b <= 0)) | ((a <= 0) & (b > 0))
    s = a[hit] / (a[hit] - b[hit])
    return points[:-1][hit] + s[:, None] * (points[1:][hit] - points[:-1][hit])


def _footprints(grid: Grid) -> Floats:
    nx, ny, _ = grid.count
    dx, dy, _ = grid.size
    jj, ii = np.divmod(np.arange(nx * ny), nx)
    local = np.stack(
        [
            np.column_stack([ii + a, jj + b, np.zeros(nx * ny)]) * np.array([dx, dy, 0.0])
            for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))
        ],
        axis=1,
    )
    return grid.to_world(local.reshape(-1, 3)).reshape(nx * ny, 4, 3)[:, :, :2]


def block_polygons(grid: Grid, view: View) -> tuple[Ints, Floats]:
    """Blocks shown in a view and their outlines in sheet coordinates (m x 4 x 2).

    Plan at a level: the footprints of the level's blocks. Section: each block
    column the plane crosses, over the chainage stretch it crosses, clipped to
    the section line, one polygon per level. Works for rotated models.
    """
    nx, ny, nz = grid.count
    dz, oz = grid.size[2], grid.origin[2]
    foot = _footprints(grid)
    if isinstance(view, PlanView):
        if view.z is None:
            return np.zeros(0, np.int64), np.zeros((0, 4, 2))
        k = math.floor((view.z - oz) / dz)
        if not 0 <= k < nz:
            return np.zeros(0, np.int64), np.zeros((0, 4, 2))
        return np.arange(nx * ny, dtype=np.int64) + k * nx * ny, foot
    d = view.distance(foot)
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    ch = view.chainage(foot)
    lo = np.full(nx * ny, np.inf)
    hi = np.full(nx * ny, -np.inf)
    for a in range(4):
        b = (a + 1) % 4
        cross = (d[:, a] > 0) != (d[:, b] > 0)
        t = np.where(cross, d[:, a] / np.where(cross, d[:, a] - d[:, b], 1.0), 0.0)
        o = ch[:, a] + t * (ch[:, b] - ch[:, a])
        lo = np.where(cross, np.minimum(lo, o), lo)
        hi = np.where(cross, np.maximum(hi, o), hi)
    lo, hi = np.maximum(lo, 0.0), np.minimum(hi, view.length)
    cols = np.flatnonzero(hi > lo + 1e-6)  # corner touches are not crossings
    lev = np.repeat(np.arange(nz), cols.size)
    c = np.tile(cols, nz)
    z0, z1 = oz + lev * dz, oz + (lev + 1) * dz
    polys = np.stack(
        [
            np.column_stack([lo[c], z0]),
            np.column_stack([hi[c], z0]),
            np.column_stack([hi[c], z1]),
            np.column_stack([lo[c], z1]),
        ],
        axis=1,
    )
    return (c + lev * nx * ny).astype(np.int64), polys


def solid_outline(solid: Solid, view: View) -> Floats:
    """Cut of a solid in sheet coordinates (m x 2 x 2); empty for a plan without a level."""
    tri = solid.vertices[solid.triangles]
    if isinstance(view, PlanView):
        if view.z is None:
            return np.zeros((0, 2, 2))
        return plane_cut(tri, tri[:, :, 2] - view.z)[:, :, :2]
    segs = plane_cut(tri, view.distance(tri))
    return np.stack([view.chainage(segs), segs[:, :, 2]], axis=-1)


def to_sheet(points: Floats, view: View) -> Floats:
    if isinstance(view, PlanView):
        return points[:, :2]
    return np.column_stack([view.chainage(points), points[:, 2]])


def slab_distance(points: Floats, view: View) -> Floats | None:
    if isinstance(view, PlanView):
        return None if view.z is None else points[:, 2] - view.z
    return view.distance(points)


def polyline_pieces(points: Floats, view: View, width: float) -> list[Floats]:
    """A 3D polyline clipped to the view's slab, in sheet coordinates."""
    d = slab_distance(points, view)
    pieces = [points] if d is None else clip_to_slab(points, d, width / 2)
    return [to_sheet(p, view) for p in pieces]


# -- page record -------------------------------------------------------------------


@dataclass
class Page:
    view: str
    scale: int
    grid: float
    window: tuple[float, float, float, float]  # (h0, v0, h1, v1) ground window shown
    viewport_mm: tuple[float, float, float, float]
    counts: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


@dataclass
class SheetResult:
    files: list[Path]
    pages: list[Page]


# -- drawing -----------------------------------------------------------------------


class _Data:
    """Project objects loaded once for all pages."""

    def __init__(self, project: Project, layers: Layers, db: DrillholeDatabase | None) -> None:
        self.model = BlockModel.open(project, layers.model) if layers.model else None
        self.values: Floats | None = None
        self.unit = ""
        if self.model is not None and layers.attribute:
            if layers.attribute not in self.model.attributes:
                raise SheetError(f"block model has no attribute {layers.attribute!r}")
            self.values = np.asarray(self.model.values(layers.attribute), np.float64)
            self.unit = self.model.attributes[layers.attribute].get("unit") or ""
        self.surfaces: dict[str, Surface] = {n: load_surface(project, n) for n in layers.surfaces}
        self.solids: dict[str, Solid] = {n: load_solid(project, n) for n in layers.solids}
        self.strings = {n: load_strings(project, n) for n in layers.strings}
        self.holes: dict[str, HoleGeometry] = {}
        self.traces: dict[str, Floats] = {}
        self.samples: tuple[Floats, Floats, str] | None = None
        if layers.holes or layers.drill:
            if db is None:
                dbs = project.objects("drillhole_db")
                if not dbs:
                    raise SheetError("the project has no drillhole database")
                db = DrillholeDatabase(project, dbs[0].object_id)
            self.holes = hole_geometry(db)
            self.traces = {h: g.trace(2.0) for h, g in self.holes.items()}
            if layers.drill:
                s = interval_samples(db, *layers.drill)
                ok = np.isfinite(s.values)
                self.samples = (s.xyz[ok], s.values[ok], s.unit or "")

    def extent(  # noqa: PLR0912 - one bounding box per layer
        self, view: View, layers: Layers
    ) -> tuple[float, float, float, float] | None:
        """Ground window (h0, v0, h1, v1) of everything drawn in the view."""
        boxes: list[Floats] = []
        if self.model is not None:
            if isinstance(view, PlanView):
                boxes.append(_footprints(self.model.grid).reshape(-1, 2))
            else:
                _, polys = block_polygons(self.model.grid, view)
                if len(polys):
                    boxes.append(polys.reshape(-1, 2))
        for s in self.surfaces.values():
            if isinstance(view, PlanView):
                boxes.append(s.points[:, :2])
            else:
                z = s.points[:, 2]
                boxes.append(np.array([[0.0, z.min()], [view.length, z.max()]]))
        for solid in self.solids.values():
            if isinstance(view, PlanView) and view.z is None:
                boxes.append(solid.vertices[:, :2])
            else:
                seg = solid_outline(solid, view)
                if len(seg):
                    boxes.append(seg.reshape(-1, 2))
        lines = [st.points for ss in self.strings.values() for st in ss]
        lines += list(self.traces.values())
        for pts in lines:
            for piece in polyline_pieces(pts, view, layers.width):
                boxes.append(piece)
        if not isinstance(view, PlanView):
            boxes = [b[(b[:, 0] >= -1e-9) & (b[:, 0] <= view.length + 1e-9)] for b in boxes]
            boxes = [b for b in boxes if len(b)]
            if boxes:
                boxes.append(np.array([[0.0, boxes[0][0, 1]], [view.length, boxes[0][0, 1]]]))
        if not boxes:
            return None
        allp = np.vstack(boxes)
        allp = allp[np.isfinite(allp).all(axis=1)]
        if not len(allp):
            return None
        lo, hi = allp.min(axis=0), allp.max(axis=0)
        return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])


def _window(
    spec: SheetSpec,
    extent: tuple[float, float, float, float] | None,
    vp: tuple[float, float],
    scale: int,
    ve: float,
) -> tuple[float, float, float, float]:
    w = vp[0] * scale / 1000.0
    h = vp[1] * scale / 1000.0 / ve
    if spec.centre is not None:
        cx, cy = spec.centre
    elif spec.window is not None:
        cx, cy = 0.5 * (spec.window[0] + spec.window[2]), 0.5 * (spec.window[1] + spec.window[3])
    elif extent is not None:
        cx, cy = 0.5 * (extent[0] + extent[2]), 0.5 * (extent[1] + extent[3])
    else:
        raise SheetError("nothing to draw: choose layers or give a window")
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def _required(
    spec: SheetSpec,
    extent: tuple[float, float, float, float] | None,
    vp: tuple[float, float],
    ve: float,
) -> int:
    box = spec.window or extent
    if box is None:
        raise SheetError("nothing to draw: choose layers or give a window")
    pad = 1.0 if spec.window else 1.08
    return fit_scale(max(box[2] - box[0], 1.0) * pad, max(box[3] - box[1], 1.0) * pad, vp, ve)


def draw_sheets(  # noqa: PLR0913 - project, what, how, where
    project: Project,
    views: Sequence[View],
    layers: Layers,
    spec: SheetSpec,
    path: Path,
    *,
    db: DrillholeDatabase | None = None,
) -> SheetResult:
    """Draw one page per view. All pages share one scale (the user's or the fitted one)."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg", force=False)
    from matplotlib.backends.backend_pdf import PdfPages  # noqa: PLC0415

    if not views:
        raise SheetError("give at least one view")
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in (".pdf", ".png", ".svg"):
        raise SheetError("the output must be .pdf, .png or .svg")
    data = _Data(project, layers, db)
    lay = layout(spec)
    vp = (lay.viewport[2], lay.viewport[3])
    extents = [data.extent(v, layers) for v in views]
    if spec.scale is not None:
        scales = [spec.scale] * len(views)
    else:
        plan_scale = [
            _required(spec, e, vp, 1.0)
            for v, e in zip(views, extents, strict=True)
            if isinstance(v, PlanView)
        ]
        sec_scale = [
            _required(spec, e, vp, spec.exaggeration)
            for v, e in zip(views, extents, strict=True)
            if not isinstance(v, PlanView)
        ]
        common = {True: max(plan_scale, default=0), False: max(sec_scale, default=0)}
        scales = [common[isinstance(v, PlanView)] for v in views]
    title = spec.title
    if not title.project:
        title = replace(title, project=project.info.name)
    sections = [v for v in views if isinstance(v, SectionLine)]
    pages: list[Page] = []
    figures = []
    for view, extent, scale in zip(views, extents, scales, strict=True):
        ve = 1.0 if isinstance(view, PlanView) else spec.exaggeration
        window = _window(spec, extent, vp, scale, ve)
        fig, page = _draw_page(data, view, layers, spec, title, lay, scale, window, sections)
        pages.append(page)
        figures.append(fig)
    files: list[Path] = []
    if suffix == ".pdf":
        with PdfPages(path) as pdf:
            for fig in figures:
                pdf.savefig(fig)
        files.append(path)
    elif len(figures) == 1:
        figures[0].savefig(path, dpi=spec.dpi)
        files.append(path)
    else:
        width = max(2, len(str(len(figures))))
        for n, fig in enumerate(figures, 1):
            p = path.with_name(f"{path.stem}_{n:0{width}d}{path.suffix}")
            fig.savefig(p, dpi=spec.dpi)
            files.append(p)
    return SheetResult(files, pages)


def _mm(
    fig_mm: tuple[float, float], box: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    return (box[0] / fig_mm[0], box[1] / fig_mm[1], box[2] / fig_mm[0], box[3] / fig_mm[1])


def _draw_page(  # noqa: PLR0912, PLR0913, PLR0915, PLR0917 - one page, one pass per layer
    data: _Data,
    view: Any,  # PlanView | SectionLine, narrowed by ``plan``
    layers: Layers,
    spec: SheetSpec,
    title: TitleBlock,
    lay: Layout,
    scale: int,
    window: tuple[float, float, float, float],
    sections: list[SectionLine],
) -> tuple[Any, Page]:
    from matplotlib.collections import LineCollection, PolyCollection  # noqa: PLC0415
    from matplotlib.colors import BoundaryNorm  # noqa: PLC0415
    from matplotlib.figure import Figure  # noqa: PLC0415
    from matplotlib.lines import Line2D  # noqa: PLC0415

    plan = isinstance(view, PlanView)
    ve = 1.0 if plan else spec.exaggeration
    paper = lay.paper
    fig = Figure(figsize=(paper[0] / 25.4, paper[1] / 25.4))
    page = Page(view.name, scale, 0.0, window, lay.viewport)
    # Frame.
    frame = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    frame.set_axis_off()
    frame.set_xlim(0, paper[0])
    frame.set_ylim(0, paper[1])
    frame.add_patch(_rect(MARGIN, MARGIN, paper[0] - 2 * MARGIN, paper[1] - 2 * MARGIN, 0.8))
    ax = fig.add_axes(_mm(paper, lay.viewport))
    ax.set_xlim(window[0], window[2])
    ax.set_ylim(window[1], window[3])
    ax.set_aspect("auto")
    for side in ax.spines.values():
        side.set_linewidth(0.8)
    handles: list[Any] = []
    colour_bars: list[tuple[Any, str]] = []
    # Block model.
    if data.model is not None:
        flat, polys = block_polygons(data.model.grid, view)
        if data.values is not None and len(flat):
            vals = data.values[flat]
            ok = np.isfinite(vals)
            coll = PolyCollection(list(polys[ok]), cmap="viridis", alpha=0.85)
            coll.set_array(vals[ok])
            if layers.classes:
                bounds = list(layers.classes)
                lo_v = min(float(vals[ok].min()) if ok.any() else bounds[0], bounds[0])
                hi_v = max(float(vals[ok].max()) if ok.any() else bounds[-1], bounds[-1])
                edges = sorted({lo_v, *bounds, hi_v})
                if len(edges) < 2:
                    edges = [edges[0] - 0.5, edges[0] + 0.5]
                import matplotlib as mpl  # noqa: PLC0415

                coll.set_cmap(mpl.colormaps["viridis"].resampled(len(edges) - 1))
                coll.set_norm(BoundaryNorm(edges, len(edges) - 1, clip=True))
            coll.set_edgecolor("face")
            coll.set_linewidth(0.2)
            ax.add_collection(coll)
            colour_bars.append(
                (coll, f"Blok: {layers.attribute}" + (f" ({data.unit})" if data.unit else ""))
            )
            page.counts["blocks"] = int(ok.sum())
        elif len(flat):
            ax.add_collection(
                PolyCollection(list(polys), facecolors="none", edgecolors="#9e9e9e", linewidths=0.2)
            )
            page.counts["blocks"] = len(flat)
        else:
            page.counts["blocks"] = 0
            page.notes.append(
                "block model: give a plan level (z)"
                if plan and view.z is None
                else "block model: not cut by this view"
            )
    # Surfaces.
    colour = 0
    for name, surf in data.surfaces.items():
        c = "#6d4c41" if colour == 0 else COLOURS[colour % len(COLOURS)]
        colour += 1
        n = 0
        if plan:
            from minecore import surfacetools as st  # noqa: PLC0415

            if layers.contour_interval > 0:
                lines = st.contours(surf, layers.contour_interval)
                ax.add_collection(
                    LineCollection(
                        [cn.points[:, :2] for cn in lines],
                        colors=c,
                        linewidths=[0.8 if cn.index else 0.3 for cn in lines],
                    )
                )
                for cn in lines:
                    if cn.index:
                        spacing = 120.0 * scale / 1000.0  # a label every 120 mm on paper
                        for xyz, ang in st.label_points(cn, spacing):
                            ax.text(
                                xyz[0],
                                xyz[1],
                                f"{cn.level:g}",
                                fontsize=5,
                                color=c,
                                rotation=ang,
                                ha="center",
                                va="center",
                                clip_on=True,
                                bbox={"fc": "white", "ec": "none", "pad": 0.3},
                            )
                n = len(lines)
            else:
                from minecore.surfaceedit import boundary_rings  # noqa: PLC0415

                rings = boundary_rings(surf.points, surf.triangles())
                ax.add_collection(
                    LineCollection(
                        [np.vstack([r[:, :2], r[:1, :2]]) for r in rings],
                        colors=c,
                        linewidths=0.8,
                        linestyles="--",
                    )
                )
                n = len(rings)
        else:
            from minecore.surfacetools import profile  # noqa: PLC0415

            prof = profile({name: surf}, np.array([[view.x, view.y], view.end]))
            z = prof.z[name]
            ax.plot(prof.chainage, z, color=c, linewidth=1.1)
            n = int(np.isfinite(z).sum())
        page.counts[f"surface:{name}"] = n
        handles.append(Line2D([], [], color=c, linewidth=1.1, label=f"Yüzey: {name}"))
    # Solids.
    for name, solid in data.solids.items():
        c = COLOURS[colour % len(COLOURS)]
        colour += 1
        # A plan without a level shows the solid's plan silhouette.
        segs = _silhouette(solid) if plan and view.z is None else solid_outline(solid, view)
        if len(segs):
            ax.add_collection(LineCollection(list(segs), colors=c, linewidths=1.2))
        page.counts[f"solid:{name}"] = len(segs)
        handles.append(Line2D([], [], color=c, linewidth=1.2, label=f"Katı: {name}"))
    # Strings.
    for name, items in data.strings.items():
        c = COLOURS[colour % len(COLOURS)]
        colour += 1
        pieces: list[Floats] = []
        pierce: list[Floats] = []
        for s in items:
            pts = np.vstack([s.points, s.points[:1]]) if s.closed else s.points
            pieces += polyline_pieces(pts, view, layers.width)
            d = slab_distance(pts, view)
            if d is not None:
                p = piercings(pts, d)
                if len(p):
                    pierce.append(to_sheet(p, view))
        if pieces:
            ax.add_collection(LineCollection(pieces, colors=c, linewidths=0.9))
        if pierce:
            pp = np.vstack(pierce)
            ax.plot(pp[:, 0], pp[:, 1], "x", color=c, markersize=4, markeredgewidth=0.8)
        page.counts[f"strings:{name}"] = len(pieces)
        handles.append(Line2D([], [], color=c, linewidth=0.9, label=f"Çizgi: {name}"))
    # Drillholes.
    if data.traces:
        shown = 0
        segs_all: list[Floats] = []
        for hole, tr in data.traces.items():
            pieces = polyline_pieces(tr, view, layers.width)
            if not pieces:
                continue
            shown += 1
            segs_all += pieces
            collar = np.asarray(data.holes[hole].collar)[None, :]
            d = slab_distance(collar, view)
            inside = d is None or abs(float(d[0])) <= layers.width / 2
            anchor = to_sheet(collar, view)[0] if inside else pieces[0][0]
            if inside:
                ax.plot(*anchor, "o", color="black", markersize=2.2, zorder=6)
            if layers.hole_labels:
                ax.annotate(
                    hole,
                    anchor,
                    xytext=(2, 2),
                    textcoords="offset points",
                    fontsize=5,
                    zorder=7,
                    clip_on=True,
                )
        if segs_all:
            ax.add_collection(LineCollection(segs_all, colors="#424242", linewidths=0.6))
        page.counts["holes"] = shown
        handles.append(
            Line2D(
                [], [], color="#424242", linewidth=0.6, marker="o", markersize=2.5, label="Sondaj"
            )
        )
    if data.samples is not None:
        xyz, vals, unit = data.samples
        d = slab_distance(xyz, view)
        keep = np.ones(len(xyz), bool) if d is None else np.abs(d) <= layers.width / 2
        if plan and view.z is None:
            keep[:] = False
            page.notes.append("samples: give a plan level (z) to show them")
        if not plan:
            ch = view.chainage(xyz)
            keep &= (ch >= 0) & (ch <= view.length)
        if keep.any():
            xy = to_sheet(xyz[keep], view)
            sc = ax.scatter(
                xy[:, 0],
                xy[:, 1],
                c=vals[keep],
                cmap="plasma",
                s=7,
                edgecolors="black",
                linewidths=0.2,
                zorder=5,
            )
            colour_bars.append(
                (
                    sc,
                    f"Sondaj: {layers.drill[1] if layers.drill else ''}"
                    + (f" ({unit})" if unit else ""),
                )
            )
        page.counts["samples"] = int(keep.sum())
    # Section index on plans.
    if plan:
        for line in view.index:
            a, b = np.array([line.x, line.y]), line.end
            ax.plot([a[0], b[0]], [a[1], b[1]], color="#c62828", linewidth=1.0, zorder=8)
            for p, lab in ((a, line.name), (b, line.name + "'")):
                ax.annotate(
                    lab,
                    (float(p[0]), float(p[1])),
                    xytext=(0, 3),
                    textcoords="offset points",
                    fontsize=6,
                    color="#c62828",
                    ha="center",
                    zorder=8,
                    fontweight="bold",
                )
            # Arrow in the looking direction at the line's middle.
            m = 0.5 * (a + b)
            arrow = -line.normal * (6.0 * scale / 1000.0)
            ax.annotate(
                "", m + arrow, m, arrowprops={"arrowstyle": "->", "color": "#c62828", "lw": 0.8}
            )
        page.counts["index_lines"] = len(view.index)
    # Grid and labels.
    interval_h = spec.grid or nice_interval(MIN_GRID_MM * scale / 1000.0)
    interval_v = spec.grid or nice_interval(MIN_GRID_MM * scale / 1000.0 / ve)
    page.grid = interval_h
    xs = interval_h * np.arange(
        math.ceil(window[0] / interval_h), math.floor(window[2] / interval_h) + 1
    )
    ys = interval_v * np.arange(
        math.ceil(window[1] / interval_v), math.floor(window[3] / interval_v) + 1
    )
    if spec.grid_style == "lines":
        for x in xs:
            ax.axvline(x, color="#9e9e9e", linewidth=0.25, zorder=0.5)
        for y in ys:
            ax.axhline(y, color="#9e9e9e", linewidth=0.25, zorder=0.5)
    else:
        arm_h = 2.5 * scale / 1000.0
        arm_v = arm_h / ve
        for x in xs:
            for y in ys:
                ax.plot([x - arm_h, x + arm_h], [y, y], color="#616161", linewidth=0.3)
                ax.plot([x, x], [y - arm_v, y + arm_v], color="#616161", linewidth=0.3)
    ax.set_xticks(xs)
    ax.set_yticks(ys)
    if plan:
        ax.set_xticklabels([f"{x:.0f}E" for x in xs], fontsize=6)
        ax.set_yticklabels([f"{y:.0f}N" for y in ys], fontsize=6, rotation=90, va="center")
    else:
        ax.set_xticklabels([f"{x:g}" for x in xs], fontsize=6)
        ax.set_yticklabels([f"{y:g}" for y in ys], fontsize=6)
        ax.set_xlabel("Mesafe (m)", fontsize=6, labelpad=1)
        ax.set_ylabel("Kot Z (m)", fontsize=6, labelpad=1)
    ax.tick_params(length=2, pad=1, top=True, right=True)
    ax.set_xlim(window[0], window[2])
    ax.set_ylim(window[1], window[3])
    # View heading over the viewport.
    vx, vy, vw, vh = lay.viewport
    if plan:
        heading = "PLAN" + (
            "" if view.z is None else f" - Z = {view.z:g} m (dilim {layers.width:g} m)"
        )
    else:
        a, b = np.array([view.x, view.y]), view.end
        heading = (
            f"KESİT {view.name} - {view.name}'   başlangıç {a[0]:.1f}E {a[1]:.1f}N, "
            f"azimut {view.azimuth:.1f}°, uzunluk {view.length:.1f} m, "
            f"bakış {view.look_azimuth:.1f}°,"
            f" dilim ±{layers.width / 2:g} m" + (f", düşey abartma {ve:g}x" if ve != 1 else "")
        )
        frame.text(vx, vy + vh + 1.5, view.name, fontsize=8, fontweight="bold", ha="left")
        frame.text(
            vx + vw, vy + vh + 1.5, view.name + "'", fontsize=8, fontweight="bold", ha="right"
        )
    frame.text(vx + vw / 2, vy + vh + 1.5, heading, fontsize=7, ha="center", va="bottom")
    # Side column.
    cx, cy, cw, ch_ = lay.column
    frame.add_patch(_rect(cx, cy, cw, ch_, 0.6))
    top = cy + ch_
    # North arrow (plans) or looking direction (sections).
    if plan:
        _north_arrow(frame, cx + cw / 2, top - 22.0)
        top -= 30.0
    else:
        frame.text(cx + 3, top - 6, f"Bakış yönü {view.look_azimuth:.1f}°", fontsize=7)
        top -= 10.0
    # Legend.
    if handles:
        n = len(handles)
        h_mm = 5.0 + 4.0 * n
        leg_ax = fig.add_axes(_mm(paper, (cx + 1, top - h_mm, cw - 2, h_mm)))
        leg_ax.set_axis_off()
        leg_ax.legend(
            handles=handles,
            loc="upper left",
            fontsize=6,
            frameon=False,
            title="Lejant",
            title_fontsize=7,
        )
        top -= h_mm + 1.0
    for mappable, label in colour_bars:
        cb_ax = fig.add_axes(_mm(paper, (cx + 4, top - 7.0, cw - 8, 3.0)))
        cb = fig.colorbar(mappable, cax=cb_ax, orientation="horizontal")
        norm = mappable.norm
        if isinstance(norm, BoundaryNorm):
            cb.set_ticks(list(norm.boundaries))
            cb.set_ticklabels([f"{b:.4g}" for b in norm.boundaries])
        cb.ax.tick_params(labelsize=5, length=1.5)
        cb.set_label(label, fontsize=6, labelpad=1)
        top -= 14.0
    # Title block at the bottom, then scale bar and key plan above it.
    tb_h = 58.0
    _title_block(frame, cx, cy, cw, tb_h, title, scale, ve, page_no=None)
    sb_y = cy + tb_h + 3.0
    _scale_bar(frame, cx + 4.0, sb_y, cw - 8.0, scale)
    key_bottom = sb_y + 14.0
    if not plan and data is not None:
        key_h = min(cw - 4.0, top - key_bottom - 2.0)
        if key_h > 25.0:
            _key_plan(fig, paper, (cx + 2, key_bottom, cw - 4, key_h), data, view, sections)
    return fig, page


def _rect(x: float, y: float, w: float, h: float, lw: float) -> Any:
    from matplotlib.patches import Rectangle  # noqa: PLC0415

    return Rectangle((x, y), w, h, fill=False, linewidth=lw, edgecolor="black")


def _silhouette(solid: Solid) -> Floats:
    """Plan outline edges of a closed solid: edges between up- and down-facing triangles."""
    v, t = solid.vertices, solid.triangles
    p = v[t]
    nz = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 2]
    up = nz > 0
    edges = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    face = np.tile(np.arange(len(t)), 3)
    key = np.sort(edges, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, face, edges = key[order], face[order], edges[order]
    same = (key[1:] == key[:-1]).all(axis=1)
    pairs = np.flatnonzero(same)
    out = pairs[up[face[pairs]] != up[face[pairs + 1]]]
    single = np.ones(len(key), bool)
    single[pairs] = False
    single[pairs + 1] = False
    rows = np.r_[out, np.flatnonzero(single)]
    return np.asarray(v[edges[rows]][:, :, :2], np.float64)


def _north_arrow(frame: Any, x: float, y: float) -> None:
    from matplotlib.patches import Polygon  # noqa: PLC0415

    s = 8.0
    frame.add_patch(
        Polygon(
            [(x, y + s), (x - s * 0.4, y - s * 0.6), (x, y - s * 0.25)],
            closed=True,
            facecolor="black",
            edgecolor="black",
            lw=0.6,
        )
    )
    frame.add_patch(
        Polygon(
            [(x, y + s), (x + s * 0.4, y - s * 0.6), (x, y - s * 0.25)],
            closed=True,
            facecolor="white",
            edgecolor="black",
            lw=0.6,
        )
    )
    frame.text(x, y + s + 1.5, "K", fontsize=9, fontweight="bold", ha="center", va="bottom")
    frame.text(x, y - s - 1.5, "Grid kuzeyi", fontsize=5, ha="center", va="top")


def nice_floor(maximum: float) -> float:
    """Largest 1, 2, 2.5 or 5 x 10^k that is <= ``maximum``."""
    k = math.floor(math.log10(maximum))
    for m in (5.0, 2.5, 2.0, 1.0):
        if m * 10.0**k <= maximum * (1 + 1e-12):
            return m * 10.0**k
    return 0.5 * 10.0**k  # pragma: no cover - m = 1 always fits


def scale_bar_length(width_mm: float, scale: int) -> tuple[float, int]:
    """Ground length of a 5-segment scale bar that fits 90 % of ``width_mm``."""
    segment = nice_floor(width_mm * 0.9 * scale / 1000.0 / 5.0)
    return 5.0 * segment, 5


def _scale_bar(frame: Any, x: float, y: float, width: float, scale: int) -> None:
    from matplotlib.patches import Rectangle  # noqa: PLC0415

    ground, n = scale_bar_length(width, scale)
    seg_mm = ground / n * 1000.0 / scale
    for k in range(n):
        frame.add_patch(
            Rectangle(
                (x + k * seg_mm, y + 4.0),
                seg_mm,
                1.6,
                linewidth=0.5,
                edgecolor="black",
                facecolor="black" if k % 2 == 0 else "white",
            )
        )
    for k in (0, n):
        frame.text(x + k * seg_mm, y + 6.4, f"{ground * k / n:g}", fontsize=5, ha="center")
    frame.text(x + n * seg_mm + 1.5, y + 4.0, "m", fontsize=5)
    frame.text(x, y + 0.5, f"Ölçek 1:{scale:,}".replace(",", "."), fontsize=7, fontweight="bold")


def _title_block(  # noqa: PLR0913, PLR0917 - the fields of one block
    frame: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    tb: TitleBlock,
    scale: int,
    ve: float,
    page_no: str | None,
) -> None:
    frame.add_patch(_rect(x, y, w, h, 0.8))
    rows = [
        ("Şirket", tb.company),
        ("Proje", tb.project),
        ("Pafta", tb.title),
        ("Ölçek", f"1:{scale:,}".replace(",", ".") + (f" (düşey {ve:g}x)" if ve != 1 else "")),
        ("Koord. sistemi", tb.coordinate_system),
        ("Çizen / Kontrol", " / ".join(v for v in (tb.drawn_by, tb.checked_by) if v)),
        ("Tarih", tb.drawing_date or date.today().isoformat()),
        ("Pafta no", page_no or tb.sheet_no),
        ("Not", tb.notes),
    ]
    step = h / len(rows)
    for i, (label, value) in enumerate(rows):
        yy = y + h - (i + 1) * step
        if i:
            frame.plot([x, x + w], [yy + step, yy + step], color="black", linewidth=0.3)
        frame.text(x + 1.5, yy + step / 2, label, fontsize=5, va="center", color="#424242")
        frame.text(
            x + 24.0,
            yy + step / 2,
            value,
            fontsize=6,
            va="center",
            fontweight="bold" if label == "Pafta" else "normal",
        )
    frame.plot([x + 22.5, x + 22.5], [y, y + h], color="black", linewidth=0.3)
    frame.text(x + w - 1.0, y - 3.0, "MineCore", fontsize=4, ha="right", color="#757575")


def _key_plan(  # noqa: PLR0913, PLR0917 - figure, place, contents
    fig: Any,
    paper: tuple[float, float],
    box: tuple[float, float, float, float],
    data: _Data,
    view: SectionLine,
    sections: list[SectionLine],
) -> None:
    from matplotlib.collections import LineCollection  # noqa: PLC0415

    ax = fig.add_axes(_mm(paper, box))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Anahtar plan", fontsize=6, pad=1.5)
    pts: list[Floats] = []
    if data.model is not None:
        foot = _footprints(data.model.grid)
        hull = foot[[0, data.model.grid.count[0] - 1, -1, -data.model.grid.count[0]]]
        ring = np.array([hull[0, 0], hull[1, 1], hull[2, 2], hull[3, 3], hull[0, 0]])
        ax.plot(ring[:, 0], ring[:, 1], color="#9e9e9e", linewidth=0.5)
        pts.append(ring)
    lines = [s.points[:, :2] for ss in data.strings.values() for s in ss]
    if lines:
        ax.add_collection(LineCollection(lines, colors="#bdbdbd", linewidths=0.3))
        pts += lines
    if data.holes:
        c = np.array([g.collar for g in data.holes.values()])
        ax.plot(c[:, 0], c[:, 1], ".", color="#616161", markersize=1.0)
        pts.append(c[:, :2])
    for s in data.surfaces.values():
        lo, hi = s.points[:, :2].min(axis=0), s.points[:, :2].max(axis=0)
        pts.append(np.array([lo, hi]))
    for line in sections:
        a, b = np.array([line.x, line.y]), line.end
        current = line is view
        ax.plot(
            [a[0], b[0]],
            [a[1], b[1]],
            color="#c62828" if current else "#ef9a9a",
            linewidth=1.2 if current else 0.4,
        )
        pts.append(np.array([a, b]))
    a, b = np.array([view.x, view.y]), view.end
    ax.annotate(view.name, a, fontsize=5, color="#c62828", ha="center", va="bottom")
    ax.annotate(view.name + "'", b, fontsize=5, color="#c62828", ha="center", va="bottom")
    allp = np.vstack(pts)
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    pad = 0.06 * max(hi - lo)
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    for side in ax.spines.values():
        side.set_linewidth(0.5)
