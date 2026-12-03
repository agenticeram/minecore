"""Point clouds: LAS/LAZ/XYZ input and output, cleaning, ground filtering,
surfaces and deviation from a design (catalogue OC11, OC14; E-OL-06, E-CD-06).

A cloud is x, y, z (float64, project coordinates) plus per-point attributes
(LAS names: ``intensity``, ``classification``, ``return_number``,
``number_of_returns``, ``red``, ``green``, ``blue``, ``gps_time``, and
``dz`` once compared with a surface). It is stored in the project as one
Parquet table (object kind ``point_cloud``).

Tools, every limit a user input:

* ``read_las`` / ``write_las``: ASPRS LAS 1.0-1.4 and LAZ (laspy + lazrs,
  BSD-2 / MIT, ADR-0013); ``read_las(thin=...)`` reads in chunks and thins
  while reading, so drone clouds larger than memory can be brought in.
* ``read_xyz`` / ``write_xyz``: delimited text, header names or x y z first.
* ``crop``: inside closed rings (even-odd, holes), z range.
* ``thin``: one real point per plan cell (lowest, highest, median, nearest to
  the cell centre) or per 3D voxel (nearest to the voxel centre).
* ``outliers``: statistical outlier test on the mean distance to the k
  nearest neighbours (mean + n x std of all points).
* ``classify_ground``: Simple Morphological Filter (Pingel, Clarke and
  McBride 2013, ISPRS J. 77:21-30): minimum-elevation grid, progressive
  opening with growing windows and a slope-scaled height threshold,
  provisional ground grid, then each point is ground when it lies within
  ``threshold + scalar x local slope`` of that grid. Square windows are used
  (separable min/max filters) instead of the paper's disks, for speed.
* ``cloud_surface``: thinned (ground) points to a TIN ``Surface``.
* ``deviation``: vertical distance of every point from a surface (design or
  earlier survey), statistics, user classes, a mean-dz grid (ESRI ASCII) and
  the volume above / below the surface from that grid.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pyarrow as pa
from scipy import ndimage
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree

from minecore._core import MineCoreError
from minecore.project import Project, bulk
from minecore.surfaces import Surface, inside_rings

Floats = npt.NDArray[np.float64]
Bools = npt.NDArray[np.bool_]
Ints = npt.NDArray[np.int64]

KIND = "point_cloud"
GROUND = 2  # ASPRS class codes
UNCLASSIFIED = 1
THIN_MODES = ("lowest", "highest", "median", "centre")
LAS_FIELDS = (
    "intensity",
    "classification",
    "return_number",
    "number_of_returns",
    "red",
    "green",
    "blue",
    "gps_time",
)


class PointCloudError(MineCoreError):
    """Invalid point cloud input or operation."""


@dataclass(frozen=True)
class PointCloud:
    xyz: Floats  # n x 3
    attributes: dict[str, npt.NDArray[np.generic]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        p = np.asarray(self.xyz, np.float64)
        if p.ndim != 2 or p.shape[1] != 3:
            raise PointCloudError("a point cloud needs n x 3 coordinates")
        if not np.isfinite(p).all():
            raise PointCloudError("point coordinates must be finite")
        object.__setattr__(self, "xyz", p)
        for name, values in self.attributes.items():
            if len(values) != len(p):
                raise PointCloudError(f"attribute {name!r} has {len(values)} values, not {len(p)}")

    def __len__(self) -> int:
        return len(self.xyz)

    def subset(self, keep: Bools | Ints) -> PointCloud:
        return PointCloud(self.xyz[keep], {k: v[keep] for k, v in self.attributes.items()})

    def with_attribute(self, name: str, values: npt.NDArray[np.generic]) -> PointCloud:
        return PointCloud(self.xyz, {**self.attributes, name: values})

    @property
    def has_rgb(self) -> bool:
        return all(c in self.attributes for c in ("red", "green", "blue"))

    def bounds(self) -> tuple[Floats, Floats]:
        if not len(self):
            raise PointCloudError("the point cloud is empty")
        return self.xyz.min(axis=0), self.xyz.max(axis=0)


def concat(clouds: Iterable[PointCloud]) -> PointCloud:
    parts = [c for c in clouds if len(c)]
    if not parts:
        return PointCloud(np.zeros((0, 3)))
    names = set(parts[0].attributes)
    for c in parts[1:]:
        names &= set(c.attributes)
    return PointCloud(
        np.vstack([c.xyz for c in parts]),
        {n: np.concatenate([c.attributes[n] for c in parts]) for n in sorted(names)},
    )


# -- file input / output ----------------------------------------------------------


@dataclass(frozen=True)
class LasInfo:
    version: str
    point_format: int
    points_in_file: int
    points_read: int
    scale: tuple[float, float, float]
    crs: str | None  # CRS name from the file's VLRs, if any


def _from_las_points(points: object) -> PointCloud:
    xyz = np.column_stack(
        [np.asarray(getattr(points, c), np.float64) for c in ("x", "y", "z")]
    ).reshape(-1, 3)
    names = set(points.point_format.dimension_names)  # type: ignore[attr-defined]
    attrs = {f: np.asarray(points[f]).copy() for f in LAS_FIELDS if f in names}  # type: ignore[index]
    extra = list(points.point_format.extra_dimension_names)  # type: ignore[attr-defined]
    for f in extra:
        attrs[f] = np.asarray(points[f]).copy()  # type: ignore[index]
    return PointCloud(xyz, attrs)


def read_las(
    path: Path,
    *,
    thin_cell: float | None = None,
    thin_mode: str = "lowest",
    chunk: int = 2_000_000,
) -> tuple[PointCloud, LasInfo]:
    """Read a LAS/LAZ file; with ``thin_cell`` keep one point per plan cell while reading.

    Chunked thinning is exact for ``lowest``, ``highest`` and ``centre``: the
    grid is anchored on the file's minimum x, y, and a cell's winner over the
    whole file is the winner among the chunks' winners.
    """
    import laspy  # noqa: PLC0415

    if thin_cell is not None and thin_mode not in ("lowest", "highest", "centre"):
        raise PointCloudError("thinning while reading supports lowest, highest or centre")
    try:
        reader = laspy.open(str(path))
    except Exception as exc:
        raise PointCloudError(f"{path.name}: not a readable LAS/LAZ file ({exc})") from exc
    with reader:
        h = reader.header
        origin = np.array([h.mins[0], h.mins[1], h.mins[2]], np.float64)
        try:
            crs = h.parse_crs()
            crs_name = None if crs is None else str(crs.name)
        except Exception:
            crs_name = None
        parts: list[PointCloud] = []
        for points in reader.chunk_iterator(chunk):
            part = _from_las_points(points)
            if thin_cell is not None and len(part):
                part = thin(part, thin_cell, thin_mode, origin=origin)
            parts.append(part)
        cloud = concat(parts)
        if thin_cell is not None and len(parts) > 1:
            cloud = thin(cloud, thin_cell, thin_mode, origin=origin)
        info = LasInfo(
            version=f"{h.version.major}.{h.version.minor}",
            point_format=int(h.point_format.id),
            points_in_file=int(h.point_count),
            points_read=len(cloud),
            scale=(float(h.scales[0]), float(h.scales[1]), float(h.scales[2])),
            crs=crs_name,
        )
    return cloud, info


def write_las(path: Path, cloud: PointCloud, *, scale: float = 0.001) -> None:
    """LAS 1.2 (point format 1, or 3 with colour); ``.laz`` is compressed.

    ``scale`` (m) is the coordinate resolution stored in the file. Attributes
    without a LAS field (``dz``, ...) are written as extra bytes (float64).
    """
    import laspy  # noqa: PLC0415

    if not len(cloud):
        raise PointCloudError("nothing to write: the point cloud is empty")
    if not scale > 0:
        raise PointCloudError("the LAS scale must be > 0")
    fmt = 3 if cloud.has_rgb else 1
    header = laspy.LasHeader(point_format=fmt, version="1.2")
    lo = cloud.xyz.min(axis=0)
    header.offsets = np.floor(lo)
    header.scales = np.array([scale, scale, scale])
    extra = [k for k in cloud.attributes if k not in LAS_FIELDS]
    for name in extra:
        header.add_extra_dim(laspy.ExtraBytesParams(name=name, type=np.float64))
    las = laspy.LasData(header)
    las.x, las.y, las.z = cloud.xyz[:, 0], cloud.xyz[:, 1], cloud.xyz[:, 2]
    names = set(las.point_format.dimension_names)
    for k, v in cloud.attributes.items():
        if k in LAS_FIELDS and k in names:
            value = np.clip(v, 0, 31) if k == "classification" else v
            las[k] = np.asarray(value).astype(las[k].dtype)
        elif k in extra:
            las[k] = np.asarray(v, np.float64)
    try:
        las.write(str(path))
    except Exception as exc:
        raise PointCloudError(f"{path.name}: cannot write ({exc})") from exc


_XYZ_NAMES = {
    "x": ("x", "east", "easting", "dogu", "doğu"),
    "y": ("y", "north", "northing", "kuzey"),
    "z": ("z", "elev", "elevation", "rl", "kot", "h"),
    "intensity": ("intensity", "i", "yogunluk"),
    "classification": ("classification", "class", "sinif", "sınıf"),
    "red": ("red", "r"),
    "green": ("green", "g"),
    "blue": ("blue", "b"),
}


def read_xyz(path: Path) -> PointCloud:
    """Delimited text (comma, semicolon, tab or space). With a header the
    columns are found by name; without one the first three are x, y, z."""
    from pyarrow import csv as pacsv  # noqa: PLC0415

    head = path.open("r", encoding="utf-8-sig", errors="replace").readline()
    delim = next((d for d in (";", "\t", ",") if d in head), " ")
    first = [c for c in head.strip().split(delim) if c != ""]
    try:
        [float(c.replace(",", ".")) for c in first]
        has_header = False
    except ValueError:
        has_header = True
    try:
        table = pacsv.read_csv(
            path,
            read_options=pacsv.ReadOptions(
                autogenerate_column_names=not has_header, encoding="utf-8-sig"
            ),
            parse_options=pacsv.ParseOptions(delimiter=delim, ignore_empty_lines=True),
        )
    except Exception as exc:
        raise PointCloudError(f"{path.name}: cannot read as delimited text ({exc})") from exc
    cols = {c.strip().lower(): c for c in table.column_names if c.strip()}
    found: dict[str, str] = {}
    if has_header:
        for key, aliases in _XYZ_NAMES.items():
            hit = next((cols[a] for a in aliases if a in cols), None)
            if hit is not None:
                found[key] = hit
    if not all(k in found for k in "xyz"):
        names = [c for c in table.column_names if c.strip()]
        if len(names) < 3:
            raise PointCloudError(f"{path.name}: fewer than three columns")
        found = dict(zip("xyz", names[:3], strict=True))
    xyz = np.column_stack(
        [table.column(found[k]).to_numpy(zero_copy_only=False).astype(np.float64) for k in "xyz"]
    )
    good = np.isfinite(xyz).all(axis=1)
    attrs: dict[str, npt.NDArray[np.generic]] = {}
    for key in ("intensity", "classification", "red", "green", "blue"):
        if key in found:
            v = table.column(found[key]).to_numpy(zero_copy_only=False)
            attrs[key] = np.nan_to_num(np.asarray(v, np.float64)).astype(
                np.uint8 if key == "classification" else np.uint16
            )
    cloud = PointCloud(xyz[good], {k: v[good] for k, v in attrs.items()})
    if not len(cloud):
        raise PointCloudError(f"{path.name}: no numeric x, y, z rows")
    return cloud


def write_xyz(path: Path, cloud: PointCloud) -> None:
    names = list(cloud.attributes)
    cols: dict[str, npt.NDArray[np.generic]] = {
        "x": cloud.xyz[:, 0],
        "y": cloud.xyz[:, 1],
        "z": cloud.xyz[:, 2],
    }
    cols.update({n: cloud.attributes[n] for n in names})
    from pyarrow import csv as pacsv  # noqa: PLC0415

    pacsv.write_csv(pa.table(cols), path)


def read_cloud(path: Path, **kwargs: object) -> tuple[PointCloud, LasInfo | None]:
    if path.suffix.lower() in (".las", ".laz"):
        return read_las(path, **kwargs)  # type: ignore[arg-type]
    cloud = read_xyz(path)
    cell = kwargs.get("thin_cell")
    if cell is not None:
        cloud = thin(cloud, float(cell), str(kwargs.get("thin_mode", "lowest")))  # type: ignore[arg-type]
    return cloud, None


def write_cloud(path: Path, cloud: PointCloud, *, scale: float = 0.001) -> None:
    if path.suffix.lower() in (".las", ".laz"):
        write_las(path, cloud, scale=scale)
    else:
        write_xyz(path, cloud)


# -- project storage ------------------------------------------------------------------


def save_cloud(project: Project, name: str, cloud: PointCloud, note: str = "") -> str:
    cols: dict[str, object] = {"x": cloud.xyz[:, 0], "y": cloud.xyz[:, 1], "z": cloud.xyz[:, 2]}
    cols.update(cloud.attributes)
    table = pa.table(cols)
    existing = [r for r in project.objects(KIND) if r.name == name]
    record = (
        existing[0] if existing else project.register_object(KIND, name, metadata={"format": 1})
    )
    ref = bulk.write_table(project.path, record.object_id, "points", table)
    metadata: dict[str, object] = {"format": 1, "points": len(cloud), **ref.to_json()}
    if note:
        metadata["note"] = note
    project.update_object(record.object_id, metadata=metadata, description=f"Store {name!r}")
    return record.object_id


def load_cloud(project: Project, name: str) -> PointCloud:
    for record in project.objects(KIND):
        if record.name == name:
            table = bulk.read_table(project.path, bulk.FileRef.from_json(record.metadata))
            xyz = np.column_stack([table.column(c).to_numpy() for c in "xyz"])
            attrs = {
                c: table.column(c).to_numpy(zero_copy_only=False)
                for c in table.column_names
                if c not in ("x", "y", "z")
            }
            return PointCloud(xyz, attrs)
    raise PointCloudError(f"no point cloud named {name!r}")


def cloud_names(project: Project) -> list[str]:
    return [r.name for r in project.objects(KIND)]


def cloud_sizes(project: Project) -> dict[str, int]:
    return {r.name: int(r.metadata.get("points", 0)) for r in project.objects(KIND)}


# -- summary ------------------------------------------------------------------------


@dataclass(frozen=True)
class CloudSummary:
    points: int
    lower: tuple[float, float, float]
    upper: tuple[float, float, float]
    occupied_area: float  # m2 of 1 m cells holding at least one point
    density: float  # points per m2 of occupied area
    classes: dict[int, int]
    attributes: tuple[str, ...]


def summary(cloud: PointCloud, cell: float = 1.0) -> CloudSummary:
    lo, hi = cloud.bounds()
    keys, _, _ = _cell_keys(cloud.xyz[:, :2], cell, lo[:2])
    cells = len(np.unique(keys))
    classes: dict[int, int] = {}
    if "classification" in cloud.attributes:
        u, c = np.unique(cloud.attributes["classification"], return_counts=True)
        classes = {int(a): int(b) for a, b in zip(u, c, strict=True)}
    area = cells * cell * cell
    return CloudSummary(
        points=len(cloud),
        lower=(float(lo[0]), float(lo[1]), float(lo[2])),
        upper=(float(hi[0]), float(hi[1]), float(hi[2])),
        occupied_area=area,
        density=len(cloud) / area,
        classes=classes,
        attributes=tuple(cloud.attributes),
    )


# -- cleaning -----------------------------------------------------------------------


def crop(
    cloud: PointCloud,
    rings: list[Floats] | tuple[Floats, ...] = (),
    *,
    zmin: float | None = None,
    zmax: float | None = None,
    outside: bool = False,
) -> PointCloud:
    """Points inside the rings (even-odd: a ring inside another is a hole) and
    the z range; ``outside`` keeps the rest instead."""
    keep = np.ones(len(cloud), bool)
    if rings:
        keep &= inside_rings(cloud.xyz[:, :2], [np.asarray(r)[:, :2] for r in rings])
    if zmin is not None:
        keep &= cloud.xyz[:, 2] >= zmin
    if zmax is not None:
        keep &= cloud.xyz[:, 2] <= zmax
    return cloud.subset(~keep if outside else keep)


def _cell_keys(
    xy: Floats, cell: float, origin: Floats
) -> tuple[Ints, npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    ij = np.floor((xy - origin[: xy.shape[1]]) / cell).astype(np.int64)
    ij -= ij.min(axis=0) if len(ij) else 0
    dims = ij.max(axis=0) + 1 if len(ij) else np.ones(xy.shape[1], np.int64)
    key = np.zeros(len(ij), np.int64)
    for d in range(xy.shape[1]):
        key = key * int(dims[d]) + ij[:, d]
    return key, ij, dims


def thin(
    cloud: PointCloud,
    cell: float,
    mode: str = "lowest",
    *,
    three_d: bool = False,
    origin: Floats | None = None,
) -> PointCloud:
    """One real point per plan cell (or 3D voxel when ``three_d``).

    ``mode``: lowest, highest, median (lower median of z) or centre (nearest
    to the cell centre in plan, or the voxel centre in 3D). Voxels always use
    ``centre``. ``origin`` anchors the grid (default: the cloud's minimum).
    """
    if not cell > 0:
        raise PointCloudError("the thinning cell must be > 0")
    if mode not in THIN_MODES:
        raise PointCloudError(f"thinning mode must be one of {', '.join(THIN_MODES)}")
    if not len(cloud):
        return cloud
    dim = 3 if three_d else 2
    o = cloud.xyz.min(axis=0) if origin is None else np.asarray(origin, np.float64)
    # Absolute cell indices (not shifted) so chunks anchored on one origin agree.
    ij = np.floor((cloud.xyz[:, :dim] - o[:dim]) / cell).astype(np.int64)
    lo = ij.min(axis=0)
    rel = ij - lo
    dims = rel.max(axis=0) + 1
    key = np.zeros(len(ij), np.int64)
    for d in range(dim):
        key = key * int(dims[d]) + rel[:, d]
    if three_d or mode == "centre":
        centre = o[:dim] + (ij + 0.5) * cell
        score = np.sum((cloud.xyz[:, :dim] - centre) ** 2, axis=1)
    elif mode == "highest":
        score = -cloud.xyz[:, 2]
    else:
        score = cloud.xyz[:, 2]
    order = np.lexsort((score, key))
    k = key[order]
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    if mode == "median" and not three_d:
        counts = np.diff(np.r_[starts, len(k)])
        pick = order[starts + (counts - 1) // 2]
    else:
        pick = order[starts]
    return cloud.subset(np.sort(pick))


def outliers(cloud: PointCloud, neighbours: int = 8, n_std: float = 3.0) -> Bools:
    """Statistical outliers: mean distance to the k nearest points above
    mean + ``n_std`` x standard deviation over the cloud."""
    if neighbours < 1:
        raise PointCloudError("neighbours must be >= 1")
    if len(cloud) <= neighbours:
        return np.zeros(len(cloud), bool)
    local = cloud.xyz - cloud.xyz.mean(axis=0)
    dist, _ = cKDTree(local).query(local, k=neighbours + 1, workers=-1)
    mean = dist[:, 1:].mean(axis=1)
    limit = mean.mean() + n_std * mean.std()
    return np.asarray(mean > limit, bool)


# -- ground filter (SMRF) -------------------------------------------------------------


@dataclass(frozen=True)
class GroundParameters:
    cell: float = 1.0  # m
    slope: float = 0.15  # rise / run of the terrain the filter keeps as ground
    window: float = 18.0  # m, largest object (building, vehicle, tree crown) to remove
    threshold: float = 0.5  # m
    scalar: float = 1.25  # m added per unit slope

    def check(self) -> None:
        if not (self.cell > 0 and self.slope >= 0 and self.window >= self.cell):
            raise PointCloudError("ground filter: cell > 0, slope >= 0, window >= cell")
        if not (self.threshold >= 0 and self.scalar >= 0):
            raise PointCloudError("ground filter: threshold and scalar must be >= 0")


@dataclass(frozen=True)
class GroundResult:
    ground: Bools
    parameters: GroundParameters
    object_cells: int
    grid_cells: int

    @property
    def ground_count(self) -> int:
        return int(self.ground.sum())


def _fill_nearest(grid: Floats) -> Floats:
    empty = ~np.isfinite(grid)
    if not empty.any():
        return grid
    if empty.all():
        raise PointCloudError("the grid has no data")
    idx = ndimage.distance_transform_edt(empty, return_distances=False, return_indices=True)
    return np.asarray(grid[tuple(idx)], np.float64)


def _fill_linear(grid: Floats) -> Floats:
    good = np.isfinite(grid)
    if good.all():
        return grid
    rows, cols = np.nonzero(good)
    if len(rows) >= 3:
        try:
            interp = LinearNDInterpolator(np.column_stack([rows, cols]), grid[good])
            er, ec = np.nonzero(~good)
            out = grid.copy()
            out[er, ec] = interp(np.column_stack([er, ec]))
            return _fill_nearest(out)
        except Exception:
            pass
    return _fill_nearest(grid)


def _bilinear(grid: Floats, fx: Floats, fy: Floats) -> Floats:
    """Grid value at fractional cell coordinates (cell centres at i + 0.5)."""
    coords = np.vstack([fy - 0.5, fx - 0.5])
    return np.asarray(ndimage.map_coordinates(grid, coords, order=1, mode="nearest"), np.float64)


def classify_ground(cloud: PointCloud, params: GroundParameters | None = None) -> GroundResult:
    """Simple Morphological Filter (see the module notes). Returns the ground mask."""
    p = params or GroundParameters()
    p.check()
    if len(cloud) < 3:
        raise PointCloudError("too few points for the ground filter")
    lo = cloud.xyz.min(axis=0)
    fx = (cloud.xyz[:, 0] - lo[0]) / p.cell
    fy = (cloud.xyz[:, 1] - lo[1]) / p.cell
    ix, iy = fx.astype(np.int64), fy.astype(np.int64)
    nx, ny = int(ix.max()) + 1, int(iy.max()) + 1
    if nx * ny > 60_000_000:
        raise PointCloudError(
            f"the ground grid would have {nx * ny:,} cells; use a larger cell or crop the cloud"
        )
    zmin = np.full((ny, nx), np.inf)
    np.minimum.at(zmin, (iy, ix), cloud.xyz[:, 2])
    zmin[~np.isfinite(zmin)] = np.nan
    occupied = np.isfinite(zmin)
    surface = _fill_nearest(zmin)
    objects = np.zeros_like(occupied)
    radius = max(1, math.ceil(p.window / p.cell))
    last = surface
    for r in range(1, radius + 1):
        opened = ndimage.grey_opening(last, size=(2 * r + 1, 2 * r + 1))
        objects |= (last - opened) > p.slope * r * p.cell
        last = opened
    provisional = np.where(occupied & ~objects, zmin, np.nan)
    dem = _fill_linear(provisional)
    gy, gx = np.gradient(dem, p.cell)
    slope = np.hypot(gx, gy)
    z_dem = _bilinear(dem, fx, fy)
    s = _bilinear(slope, fx, fy)
    ground = np.abs(cloud.xyz[:, 2] - z_dem) <= p.threshold + p.scalar * s
    return GroundResult(np.asarray(ground, bool), p, int((objects & occupied).sum()), nx * ny)


def set_ground(cloud: PointCloud, ground: Bools) -> PointCloud:
    """Classification 2 (ground) for ``ground``; other points keep a non-ground
    class, ground-classed ones become 1 (unclassified)."""
    old = cloud.attributes.get("classification")
    cls = (
        np.full(len(cloud), UNCLASSIFIED, np.uint8)
        if old is None
        else np.asarray(old, np.uint8).copy()
    )
    cls[(cls == GROUND) & ~ground] = UNCLASSIFIED
    cls[ground] = GROUND
    return cloud.with_attribute("classification", cls)


# -- surface and deviation -------------------------------------------------------------


def cloud_surface(
    cloud: PointCloud,
    cell: float,
    *,
    mode: str = "lowest",
    ground_only: bool = True,
    max_edge: float | None = None,
) -> Surface:
    """A TIN through one point per ``cell`` (ground points only when the cloud is
    classified and ``ground_only``). ``max_edge`` trims long triangles (gaps)."""
    src = cloud
    if ground_only and "classification" in cloud.attributes:
        src = cloud.subset(np.asarray(cloud.attributes["classification"]) == GROUND)
        if len(src) < 3:
            raise PointCloudError("the cloud has fewer than three ground points")
    points = thin(src, cell, mode)
    return Surface(points.xyz, (), max_edge)


@dataclass(frozen=True)
class ClassRow:
    label: str
    count: int
    share: float


@dataclass(frozen=True)
class DzGrid:
    x0: float  # lower-left corner
    y0: float
    cell: float
    values: Floats  # ny x nx, row 0 = south, nan = no points

    def write_asc(self, path: Path) -> None:
        ny, nx = self.values.shape
        lines = [
            f"ncols {nx}",
            f"nrows {ny}",
            f"xllcorner {self.x0:.4f}",
            f"yllcorner {self.y0:.4f}",
            f"cellsize {self.cell:.6g}",
            "NODATA_value -9999",
        ]
        body = np.where(np.isfinite(self.values), self.values, -9999.0)[::-1]
        text = "\n".join(" ".join(f"{v:.4f}" for v in row) for row in body)
        path.write_text("\n".join(lines) + "\n" + text + "\n", encoding="ascii")


@dataclass(frozen=True)
class Deviation:
    dz: Floats  # per point, cloud z - surface z; nan where the surface is absent
    inside: int
    outside: int
    mean: float
    std: float
    rms: float
    minimum: float
    maximum: float
    p05: float
    p50: float
    p95: float
    tolerance: float
    within: float  # share of compared points with |dz| <= tolerance
    classes: list[ClassRow]
    grid: DzGrid | None
    above_volume: float  # m3, cloud above the surface (grid cells x mean dz)
    below_volume: float  # m3, cloud below the surface
    above_area: float
    below_area: float


def _class_rows(dz: Floats, limits: list[float]) -> list[ClassRow]:
    edges = sorted(limits)
    rows: list[ClassRow] = []
    n = max(len(dz), 1)
    bounds = [-math.inf, *edges, math.inf]
    for a, b in itertools.pairwise(bounds):
        count = int(((dz >= a) & (dz < b)).sum())
        if math.isinf(a):
            label = f"< {b:g}"
        elif math.isinf(b):
            label = f">= {a:g}"
        else:
            label = f"{a:g} .. {b:g}"
        rows.append(ClassRow(label, count, count / n))
    return rows


def deviation(
    cloud: PointCloud,
    surface: Surface,
    *,
    tolerance: float = 0.2,
    limits: list[float] | None = None,
    cell: float | None = None,
) -> Deviation:
    """Vertical deviation of each point from ``surface`` (+ = point above).

    ``tolerance`` (m) gives the share within +-tolerance; ``limits`` are class
    edges in m; ``cell`` (m) builds the mean-dz grid and the volumes above and
    below the surface (cell area x mean dz of the points in the cell).
    """
    if not tolerance >= 0:
        raise PointCloudError("the tolerance must be >= 0")
    if not len(cloud):
        raise PointCloudError("the point cloud is empty")
    xy = cloud.xyz[:, :2]
    z, _ = surface.elevation(xy)
    inside = surface.contains(xy)
    dz = np.where(inside, cloud.xyz[:, 2] - z, np.nan)
    d = dz[inside]
    if not len(d):
        raise PointCloudError("no point of the cloud lies over the surface")
    q = np.percentile(d, [5, 50, 95])
    grid = None
    above = below = above_a = below_a = 0.0
    if cell is not None:
        if not cell > 0:
            raise PointCloudError("the grid cell must be > 0")
        pts = xy[inside]
        x0 = math.floor(pts[:, 0].min() / cell) * cell
        y0 = math.floor(pts[:, 1].min() / cell) * cell
        ix = np.floor((pts[:, 0] - x0) / cell).astype(np.int64)
        iy = np.floor((pts[:, 1] - y0) / cell).astype(np.int64)
        nx, ny = int(ix.max()) + 1, int(iy.max()) + 1
        if nx * ny > 50_000_000:
            raise PointCloudError("the deviation grid is too large; use a larger cell")
        total = np.zeros((ny, nx))
        count = np.zeros((ny, nx))
        np.add.at(total, (iy, ix), d)
        np.add.at(count, (iy, ix), 1.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(count > 0, total / count, np.nan)
        grid = DzGrid(x0, y0, cell, mean)
        cells = mean[np.isfinite(mean)]
        a = cell * cell
        above = float(cells[cells > 0].sum() * a)
        below = float(0.0 - cells[cells < 0].sum() * a)
        above_a = float((cells > 0).sum() * a)
        below_a = float((cells < 0).sum() * a)
    return Deviation(
        dz=dz,
        inside=int(inside.sum()),
        outside=int((~inside).sum()),
        mean=float(d.mean()),
        std=float(d.std()),
        rms=float(np.sqrt(np.mean(d * d))),
        minimum=float(d.min()),
        maximum=float(d.max()),
        p05=float(q[0]),
        p50=float(q[1]),
        p95=float(q[2]),
        tolerance=tolerance,
        within=float((np.abs(d) <= tolerance).mean()),
        classes=_class_rows(d, limits or [-tolerance, tolerance]),
        grid=grid,
        above_volume=above,
        below_volume=below,
        above_area=above_a,
        below_area=below_a,
    )
