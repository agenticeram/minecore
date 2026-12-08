"""GIS layers in and out of a project (OC17).

``import_layer`` reads a Shapefile, GeoPackage layer, KML or GeoJSON file,
transforms it from the file's CRS (or one the user names) into the project's
working coordinate system and stores its lines and polygon rings as a string
set. ``export_layer`` writes string sets, drillhole collars and traces,
surface outlines and licence boundaries to any of the four formats, in the
project CRS or another CRS the user names (KML is always WGS 84).

Nothing is assumed about a CRS: a file without one (a Shapefile without a
``.prj``) needs the user's CRS, or the explicit statement that the file is
already in project coordinates (``as_is``). Every transformation reports the
PROJ operation and its published accuracy. Elevations are carried unchanged
(no geoid model is applied; KML altitudes are written as given).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt

from minecore._core import MineCoreError
from minecore.coords import (
    CoordinateTransformer,
    CrsDefinition,
    LocalGridSystem,
    ProjectedSystem,
    UnreferencedSystem,
    describe_operation,
)
from minecore.io import gis as g
from minecore.project import Project
from minecore.strings import String, load_strings, save_strings

Floats = npt.NDArray[np.float64]


class GisLayerError(MineCoreError):
    """A GIS layer cannot be brought into or out of the project."""


@dataclass
class ImportResult:
    name: str
    strings: int
    lines: int
    rings: int
    points_skipped: int
    operation: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _working(project: Project) -> ProjectedSystem | LocalGridSystem | UnreferencedSystem | None:
    return project.coordinate_system()


def file_crs(layer: g.Layer, crs: str | None) -> CrsDefinition | None:
    """The CRS to use: the user's, else the file's, else None."""
    text = crs or layer.crs
    return None if text is None else CrsDefinition.from_user_input(text)


def _transformer(
    project: Project, external: CrsDefinition, x: Floats, y: Floats
) -> CoordinateTransformer:
    working = _working(project)
    if working is None or isinstance(working, UnreferencedSystem):
        raise GisLayerError(
            "the project has no georeferenced coordinate system; set one, or take the "
            "coordinates as they are (as-is)"
        )
    return CoordinateTransformer.for_points(external, working, x, y)


def to_project(
    project: Project, features: Sequence[g.Feature], external: CrsDefinition | None
) -> tuple[list[g.Feature], list[str]]:
    """Features moved from ``external`` into the project; ``None`` = as they are."""
    if external is None or not features:
        return list(features), []
    pts = np.vstack([p for f in features for p in f.parts])
    t = _transformer(project, external, pts[:, 0], pts[:, 1])
    x, y, _ = t.forward(pts[:, 0], pts[:, 1])
    moved = pts.copy()
    moved[:, 0], moved[:, 1] = x, y
    out, k = [], 0
    for f in features:
        parts = []
        for p in f.parts:
            parts.append(moved[k : k + len(p)])
            k += len(p)
        out.append(g.Feature(f.kind, tuple(parts), f.attributes))
    return out, [f"{external.describe()} -> project", *describe_operation(t.operation)]


def import_layer(  # noqa: PLR0913 - keyword-only options
    project: Project,
    path: str | Path,
    name: str,
    *,
    layer: str | None = None,
    crs: str | None = None,
    as_is: bool = False,
    layer_field: str | None = None,
) -> ImportResult:
    """Store the lines and polygon rings of a GIS layer as string set ``name``."""
    src = g.read_layer(path, layer)
    external = None if as_is else file_crs(src, crs)
    if external is None and not as_is:
        raise GisLayerError(
            f"{Path(path).name} does not say its coordinate system; give the CRS "
            "(for example EPSG:5254 for ITRF96 TM30, EPSG:23036 for ED50 UTM 36N) or "
            "take the coordinates as they are"
        )
    feats, op = to_project(project, src.features, external)
    strings: list[String] = []
    lines = rings = skipped = 0
    for f in feats:
        tag = f.attributes.get(layer_field) if layer_field else None
        label = "" if tag is None else str(tag)
        if f.kind == "point":
            skipped += len(np.vstack(f.parts))
            continue
        for p in f.parts:
            if f.kind == "line" and len(p) >= 2:
                strings.append(String(p.copy(), False, label))
                lines += 1
            elif f.kind == "polygon" and len(p) >= 3:
                strings.append(String(p.copy(), True, label))
                rings += 1
    if not strings:
        raise GisLayerError(f"{Path(path).name}: the layer has no lines or polygons")
    save_strings(project, name, strings)
    notes = list(src.notes)
    if skipped:
        notes.append(f"{skipped} points were not imported (string sets hold lines and polygons)")
    if not src.has_z:
        notes.append("the layer has no elevations; z = 0")
    return ImportResult(name, len(strings), lines, rings, skipped, op, notes)


# -- export -----------------------------------------------------------------------------


def string_features(name: str, strings: Sequence[String], polygons: bool = True) -> list[g.Feature]:
    """One feature per string (closed strings of a set grouped into one polygon feature
    when ``polygons``, so islands become holes)."""
    out: list[g.Feature] = []
    closed = [s for s in strings if s.closed and len(s.points) >= 3]
    for s in strings:
        if s.closed and polygons and len(s.points) >= 3:
            continue
        p = s.points
        plan = float(np.hypot(*np.diff(p[:, :2], axis=0).T).sum()) if len(p) > 1 else 0.0
        out.append(
            g.Feature(
                "line",
                (np.vstack([p, p[:1]]) if s.closed else p,),
                {
                    "set": name,
                    "layer": s.layer,
                    "closed": int(s.closed),
                    "length_m": round(plan, 3),
                    "z_min": float(p[:, 2].min()),
                    "z_max": float(p[:, 2].max()),
                },
            )
        )
    if polygons and closed:
        for rings in g._polygons([s.points for s in closed]):
            area = sum(g._ring_area(r) for r in rings)
            layer = next(
                (
                    s.layer
                    for s in closed
                    if np.array_equal(s.points[:, :2], rings[0][:, :2])
                    or np.array_equal(s.points[::-1, :2], rings[0][:, :2])
                ),
                "",
            )
            out.append(
                g.Feature(
                    "polygon",
                    tuple(rings),
                    {
                        "set": name,
                        "layer": layer,
                        "closed": 1,
                        "area_m2": round(area, 3),
                        "z_min": float(min(r[:, 2].min() for r in rings)),
                        "z_max": float(max(r[:, 2].max() for r in rings)),
                    },
                )
            )
    return out


def collar_features(project: Project) -> list[g.Feature]:
    from minecore.viewtools import Scene  # noqa: PLC0415 - heavy import

    scene = Scene.load(project, surfaces=[], solids=[], strings=[])
    out = []
    for hole, geo in sorted(scene.holes.items()):
        end = geo.depth if np.isfinite(geo.depth) else float(geo.station_depth.max())
        out.append(
            g.Feature(
                "point",
                (np.array([geo.collar]),),
                {
                    "name": hole,
                    "depth_m": round(float(end), 3),
                    "azimuth": float(geo.azimuth[0]),
                    "dip": float(geo.dip[0]),
                },
            )
        )
    return out


def trace_features(project: Project, step: float = 5.0) -> list[g.Feature]:
    from minecore.viewtools import Scene  # noqa: PLC0415 - heavy import

    scene = Scene.load(project, surfaces=[], solids=[], strings=[])
    return [
        g.Feature("line", (geo.trace(step),), {"name": hole})
        for hole, geo in sorted(scene.holes.items())
    ]


def surface_features(project: Project, names: Sequence[str]) -> list[g.Feature]:
    from minecore.surfaceedit import boundary_rings  # noqa: PLC0415
    from minecore.surfaces import load_surface  # noqa: PLC0415

    out = []
    for n in names:
        s = load_surface(project, n)
        rings = boundary_rings(s.points, s.triangles())
        out.append(
            g.Feature(
                "polygon",
                tuple(rings),
                {
                    "name": n,
                    "area_m2": round(
                        sum(g._ring_area(r) for poly in g._polygons(rings) for r in poly), 3
                    ),
                },
            )
        )
    return out


def _from_project(
    project: Project, features: list[g.Feature], target: CrsDefinition
) -> tuple[list[g.Feature], list[str]]:
    working = _working(project)
    if working is None or isinstance(working, UnreferencedSystem):
        raise GisLayerError(
            "the project has no georeferenced coordinate system, so it cannot be "
            "exported in another CRS; export in project coordinates instead"
        )
    t = CoordinateTransformer(target, working)
    pts = np.vstack([p for f in features for p in f.parts])
    x, y, _ = t.inverse(pts[:, 0], pts[:, 1])
    moved = pts.copy()
    moved[:, 0], moved[:, 1] = x, y
    out, k = [], 0
    for f in features:
        parts = []
        for p in f.parts:
            parts.append(moved[k : k + len(p)])
            k += len(p)
        out.append(g.Feature(f.kind, tuple(parts), f.attributes))
    return out, [f"project -> {target.describe()}", *describe_operation(t.operation)]


def project_crs(project: Project) -> CrsDefinition | None:
    working = _working(project)
    if isinstance(working, ProjectedSystem):
        return working.crs
    return None


def write_features(  # noqa: PLR0912 - one branch per format
    project: Project,
    path: str | Path,
    features: list[g.Feature],
    *,
    crs: str | None = None,
    layer: str | None = None,
) -> list[str]:
    """Write features held in project coordinates; returns report lines."""
    p = Path(path)
    fmt = g.file_format(p)
    if not features:
        raise GisLayerError("nothing to export")
    name = layer or p.stem
    if fmt == "kml" or (fmt == "geojson" and crs is None):
        target: CrsDefinition | None = CrsDefinition.from_user_input(g.WGS84)
    else:
        target = CrsDefinition.from_user_input(crs) if crs else None
    lines: list[str] = []
    if target is not None and not (project_crs(project) and target.same_as(project_crs(project))):  # type: ignore[arg-type]
        features, lines = _from_project(project, features, target)
    out_crs = target or project_crs(project)
    if fmt == "shp":
        kinds = sorted({f.kind for f in features})
        esri = None if out_crs is None else out_crs.to_pyproj().to_wkt("WKT1_ESRI")
        if len(kinds) == 1:
            g.write_shapefile(p, features, esri)
            written = [p.name]
        else:
            written = []
            for kind in kinds:
                q = p.with_name(f"{p.stem}_{kind}.shp")
                g.write_shapefile(q, [f for f in features if f.kind == kind], esri)
                written.append(q.name)
        lines.append(f"written: {', '.join(written)}")
    elif fmt == "gpkg":
        epsg = None
        if out_crs is not None and out_crs.authority and out_crs.authority.startswith("EPSG:"):
            epsg = int(out_crs.authority.split(":")[1])
        g.write_geopackage(
            p,
            name,
            features,
            crs_wkt=None if out_crs is None else out_crs.to_pyproj().to_wkt("WKT1_GDAL"),
            srs_name=out_crs.name if out_crs else "undefined",
            epsg=epsg,
        )
        lines.append(f"written: {p.name} layer {name!r}")
    elif fmt == "kml":
        g.write_kml(p, name, features)
        lines.append(f"written: {p.name}")
    else:
        legacy = None
        if (
            target is not None
            and crs is not None
            and not target.same_as(CrsDefinition.from_user_input(g.WGS84))
        ):
            legacy = target.authority or target.name
        elif crs is None and target is None and out_crs is not None:
            legacy = out_crs.authority or out_crs.name
        g.write_geojson(p, name, features, legacy)
        lines.append(f"written: {p.name}")
    if out_crs is None:
        lines.append("note: coordinates are project coordinates with no CRS attached")
    lines.append(f"features: {len(features)}")
    return lines


def export_layer(  # noqa: PLR0913 - one switch per layer kind
    project: Project,
    path: str | Path,
    *,
    string_sets: Sequence[str] = (),
    collars: bool = False,
    traces: bool = False,
    surfaces: Sequence[str] = (),
    crs: str | None = None,
    layer: str | None = None,
    polygons: bool = True,
) -> list[str]:
    feats: list[g.Feature] = []
    for n in string_sets:
        feats += string_features(n, load_strings(project, n), polygons)
    if collars:
        feats += collar_features(project)
    if traces:
        feats += trace_features(project)
    if surfaces:
        feats += surface_features(project, surfaces)
    return write_features(project, path, feats, crs=crs, layer=layer)
