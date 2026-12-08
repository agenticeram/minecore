"""GIS vector layers: ESRI Shapefile, OGC GeoPackage, KML and GeoJSON (OC17).

All four formats are read and written with the standard library only, from
their published specifications:

* ESRI Shapefile Technical Description (ESRI white paper, July 1998): ``.shp``
  / ``.shx`` geometry, dBASE III ``.dbf`` attributes, ``.prj`` (ESRI WKT) and
  ``.cpg`` (attribute encoding; MineCore writes UTF-8).
* OGC GeoPackage Encoding Standard 1.3 (OGC 12-128r18): an SQLite file with
  ``gpkg_spatial_ref_sys``, ``gpkg_contents``, ``gpkg_geometry_columns`` and
  one feature table per layer, geometries as GeoPackage binary (header plus
  ISO WKB).
* OGC KML 2.2: Placemarks with Point, LineString, Polygon and MultiGeometry;
  coordinates are always WGS 84 longitude, latitude, altitude.
* GeoJSON (RFC 7946): WGS 84 longitude/latitude. A legacy ``crs`` member
  (GeoJSON 2008) is read, and written when the user exports in another CRS.

The neutral form is a list of :class:`Feature`: a point set, a set of
polylines or a polygon (rings under the even-odd rule, outer ring first).
Rings are stored open (no repeated closing point). Coordinates are x, y, z
in the file's CRS; z is 0 where a file has none (``has_z`` tells).
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import sqlite3
import struct
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from minecore._core import MineCoreError

Floats = npt.NDArray[np.float64]
Kind = Literal["point", "line", "polygon"]
Value = str | float | int | None

FORMATS = {".shp": "shp", ".gpkg": "gpkg", ".kml": "kml", ".geojson": "geojson", ".json": "geojson"}
WGS84 = "EPSG:4326"


class GisError(MineCoreError):
    """A GIS file cannot be read or written."""


@dataclass(frozen=True)
class Feature:
    """One GIS feature. ``parts``: points (one n x 3 array), polylines, or rings."""

    kind: Kind
    parts: tuple[Floats, ...]
    attributes: dict[str, Value] = field(default_factory=dict)


@dataclass
class Layer:
    """Features of one layer and the CRS text found in the file (WKT, or None)."""

    name: str
    features: list[Feature]
    crs: str | None
    has_z: bool = True
    notes: list[str] = field(default_factory=list)


def file_format(path: str | Path) -> str:
    ext = Path(path).suffix.lower()
    if ext not in FORMATS:
        raise GisError(f"{Path(path).name}: unknown GIS format; use .shp, .gpkg, .kml or .geojson")
    return FORMATS[ext]


def _xyz(points: Sequence[Sequence[float]]) -> Floats:
    arr = np.zeros((len(points), 3))
    for i, p in enumerate(points):
        arr[i, : min(3, len(p))] = p[:3]
    return arr


def _open_ring(r: Floats) -> Floats:
    if len(r) > 1 and np.allclose(r[0, :2], r[-1, :2], rtol=0, atol=1e-12):
        return r[:-1]
    return r


def _ring_area(r: Floats) -> float:
    x, y = r[:, 0] - r[0, 0], r[:, 1] - r[0, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _bbox(features: Sequence[Feature]) -> tuple[Floats, Floats]:
    pts = np.vstack([p for f in features for p in f.parts if len(p)])
    return pts.min(axis=0), pts.max(axis=0)


# -- WKB (ISO, read also EWKB flags) ---------------------------------------------------

_WKB_BASE = {1: "point", 2: "line", 3: "polygon", 4: "point", 5: "line", 6: "polygon"}


class _Reader:
    def __init__(self, data: bytes, pos: int = 0) -> None:
        self.data, self.pos = data, pos

    def take(self, fmt: str) -> tuple[Any, ...]:
        size = struct.calcsize(fmt)
        if self.pos + size > len(self.data):
            raise GisError("geometry record is truncated")
        out = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += size
        return out


def _wkb_type(code: int) -> tuple[int, bool, bool]:
    has_z = bool(code & 0x80000000)
    has_m = bool(code & 0x40000000)
    code &= 0x0FFFFFFF
    dim, base = divmod(code, 1000)
    has_z = has_z or dim in (1, 3)
    has_m = has_m or dim in (2, 3)
    return base, has_z, has_m


def _read_wkb(r: _Reader) -> tuple[int, list[Floats]]:
    (order,) = r.take("B")
    e = "<" if order == 1 else ">"
    (code,) = r.take(e + "I")
    base, has_z, has_m = _wkb_type(code)
    if code & 0x20000000:  # EWKB SRID
        r.take(e + "i")
    nd = 2 + has_z + has_m

    def coords(n: int) -> Floats:
        vals = np.array(r.take(e + "d" * (n * nd)), np.float64).reshape(n, nd)
        out = np.zeros((n, 3))
        out[:, :2] = vals[:, :2]
        if has_z:
            out[:, 2] = vals[:, 2]
        return out

    if base == 1:
        p = coords(1)
        return 1, ([] if np.isnan(p).any() else [p])
    if base == 2:
        (n,) = r.take(e + "I")
        return 2, [coords(n)]
    if base == 3:
        (nr,) = r.take(e + "I")
        rings = []
        for _ in range(nr):
            (n,) = r.take(e + "I")
            rings.append(_open_ring(coords(n)))
        return 3, rings
    if base in (4, 5, 6, 7):
        (k,) = r.take(e + "I")
        parts: list[Floats] = []
        kinds = set()
        for _ in range(k):
            sub, ps = _read_wkb(r)
            kinds.add(sub)
            parts.extend(ps)
        if base == 7 and len(kinds) > 1:
            raise GisError("mixed geometry collections are not supported")
        sub = {4: 1, 5: 2, 6: 3}.get(base, next(iter(kinds), 1))
        if sub == 1 and parts:
            return 1, [np.vstack(parts)]
        return sub, parts
    raise GisError(f"WKB geometry type {code} is not supported (curves, surfaces, TIN)")


def _feature_from_wkb(data: bytes, attributes: dict[str, Value]) -> Feature | None:
    base, parts = _read_wkb(_Reader(data))
    parts = [p for p in parts if len(p)]
    if not parts:
        return None
    kind: Kind = _WKB_BASE[base]  # type: ignore[assignment]
    return Feature(kind, tuple(parts), attributes)


def _wkb(f: Feature) -> bytes:
    def pts(a: Floats) -> bytes:
        return struct.pack("<I", len(a)) + a.astype("<f8").tobytes()

    if f.kind == "point":
        pp = np.vstack(f.parts)
        if len(pp) == 1:
            return struct.pack("<BI", 1, 1001) + bytes(pp[0].astype("<f8").tobytes())
        body = b"".join(struct.pack("<BI", 1, 1001) + p.astype("<f8").tobytes() for p in pp)
        return struct.pack("<BII", 1, 1004, len(pp)) + body
    if f.kind == "line":
        lines = [struct.pack("<BI", 1, 1002) + pts(p) for p in f.parts]
        if len(lines) == 1:
            return lines[0]
        return struct.pack("<BII", 1, 1005, len(lines)) + b"".join(lines)
    polys = _polygons(f.parts)
    enc = []
    for rings in polys:
        closed = [np.vstack([r, r[:1]]) for r in rings]
        enc.append(struct.pack("<BII", 1, 1003, len(closed)) + b"".join(pts(r) for r in closed))
    if len(enc) == 1:
        return enc[0]
    return struct.pack("<BII", 1, 1006, len(enc)) + b"".join(enc)


def _contains(ring: Floats, p: Floats) -> bool:
    x, y = ring[:, 0], ring[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cross = (y > p[1]) != (y2 > p[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        xs = x + (p[1] - y) * (x2 - x) / (y2 - y)
    return bool(np.count_nonzero(cross & (p[0] < xs)) % 2)


def _polygons(rings: Sequence[Floats]) -> list[list[Floats]]:
    """Group even-odd rings into polygons (outer CCW, holes CW), largest first."""
    order = sorted(range(len(rings)), key=lambda i: -abs(_ring_area(rings[i])))
    depth: dict[int, int] = {}
    parent: dict[int, int] = {}
    for k, i in enumerate(order):
        probe = rings[i][0]
        owners = [j for j in order[:k] if _contains(rings[j], probe)]
        depth[i] = len(owners)
        if owners:
            parent[i] = owners[-1]  # smallest containing ring
    out: dict[int, list[Floats]] = {}
    for i in order:
        r = rings[i]
        a = _ring_area(r)
        if depth[i] % 2 == 0:
            out[i] = [r if a > 0 else r[::-1]]
        else:
            out[parent[i]].append(r if a < 0 else r[::-1])
    return list(out.values())


# -- Shapefile --------------------------------------------------------------------------

_SHP_KIND: dict[int, Kind] = {
    1: "point",
    11: "point",
    21: "point",
    8: "point",
    18: "point",
    28: "point",
    3: "line",
    13: "line",
    23: "line",
    5: "polygon",
    15: "polygon",
    25: "polygon",
}


def _read_dbf(path: Path, encoding: str) -> list[dict[str, Value]]:
    data = path.read_bytes()
    if len(data) < 32:
        raise GisError(f"{path.name}: not a dBASE file")
    n, header, size = struct.unpack_from("<IHH", data, 4)
    fields = []
    pos = 32
    while pos < header - 1 and data[pos] != 0x0D:
        name = data[pos : pos + 11].split(b"\0")[0].decode(encoding, "replace").strip()
        ftype = chr(data[pos + 11])
        length, decimals = data[pos + 16], data[pos + 17]
        fields.append((name, ftype, length, decimals))
        pos += 32
    rows: list[dict[str, Value]] = []
    for k in range(n):
        start = header + k * size
        rec = data[start : start + size]
        if not rec or rec[:1] == b"*":
            rows.append({})
            continue
        off = 1
        row: dict[str, Value] = {}
        for name, ftype, length, decimals in fields:
            raw = rec[off : off + length].decode(encoding, "replace").strip()
            off += length
            if ftype in "NF":
                if not raw or raw.startswith("*"):
                    row[name] = None
                else:
                    num = float(raw)
                    row[name] = int(num) if decimals == 0 and num.is_integer() else num
            elif ftype == "L":
                row[name] = None if raw in ("", "?") else str(raw.upper() in ("T", "Y"))
            else:
                row[name] = raw
        rows.append(row)
    return rows


def read_shapefile(path: Path) -> Layer:  # noqa: PLR0915 - one pass per record type
    data = path.read_bytes()
    if len(data) < 100 or struct.unpack_from(">i", data, 0)[0] != 9994:
        raise GisError(f"{path.name}: not an ESRI shapefile")
    shape_type = struct.unpack_from("<i", data, 32)[0]
    has_z = shape_type in (11, 13, 15, 18)
    encoding = "utf-8"
    cpg = path.with_suffix(".cpg")
    if cpg.exists():
        text = cpg.read_text(errors="replace").strip().lower()
        encoding = {"utf8": "utf-8", "1254": "cp1254", "ansi 1254": "cp1254"}.get(text, text)
    try:
        "".encode(encoding)
    except LookupError:
        encoding = "utf-8"
    dbf = path.with_suffix(".dbf")
    rows = _read_dbf(dbf, encoding) if dbf.exists() else []
    prj = path.with_suffix(".prj")
    crs = prj.read_text(errors="replace").strip() if prj.exists() else None
    feats: list[Feature] = []
    notes: list[str] = []
    pos, k = 100, 0
    while pos + 8 <= len(data):
        length = struct.unpack_from(">i", data, pos + 4)[0] * 2
        rec = _Reader(data[pos + 8 : pos + 8 + length])
        pos += 8 + length
        attrs = rows[k] if k < len(rows) else {}
        k += 1
        (st,) = rec.take("<i")
        if st == 0:
            continue
        if st not in _SHP_KIND:
            notes.append(f"record {k}: shape type {st} (MultiPatch) skipped")
            continue
        z = st in (11, 13, 15, 18)
        if st in (1, 11, 21):
            xy = rec.take("<2d")
            zz = rec.take("<d")[0] if z else 0.0
            feats.append(Feature("point", (np.array([[xy[0], xy[1], zz]]),), attrs))
            continue
        rec.take("<4d")
        if st in (8, 18, 28):
            (n,) = rec.take("<i")
            pts = np.zeros((n, 3))
            pts[:, :2] = np.array(rec.take(f"<{2 * n}d")).reshape(n, 2)
            if z:
                rec.take("<2d")
                pts[:, 2] = rec.take(f"<{n}d")
            feats.append(Feature("point", (pts,), attrs))
            continue
        nparts, n = rec.take("<2i")
        starts = [*list(rec.take(f"<{nparts}i")), n]
        pts = np.zeros((n, 3))
        pts[:, :2] = np.array(rec.take(f"<{2 * n}d")).reshape(n, 2)
        if z:
            rec.take("<2d")
            pts[:, 2] = rec.take(f"<{n}d")
        parts = [pts[starts[i] : starts[i + 1]] for i in range(nparts)]
        kind = _SHP_KIND[st]
        if kind == "polygon":
            parts = [_open_ring(p) for p in parts if len(p) >= 3]
        feats.append(Feature(kind, tuple(p for p in parts if len(p) >= 2), attrs))
    return Layer(path.stem, feats, crs, has_z, notes)


def _dbf_fields(features: Sequence[Feature]) -> list[tuple[str, str, str, int]]:
    names: list[str] = []
    for f in features:
        names.extend(k for k in f.attributes if k not in names)
    out: list[tuple[str, str, str, int]] = []
    used: set[str] = set()
    for name in names:
        vals = [f.attributes.get(name) for f in features]
        short = name.encode("utf-8")[:10].decode("utf-8", "ignore") or "F"
        base, n = short, 1
        while short.upper() in used:
            short = f"{base[:8]}_{n}"
            n += 1
        used.add(short.upper())
        if all(isinstance(v, int) or v is None for v in vals):
            out.append((name, short, "N", 0))
        elif all(isinstance(v, (int, float)) or v is None for v in vals):
            out.append((name, short, "F", 1))
        else:
            out.append((name, short, "C", 0))
    return out


def _write_dbf(path: Path, features: Sequence[Feature]) -> None:
    spec = _dbf_fields(features)
    cols: list[tuple[str, str, str, int, int]] = []
    for name, short, ftype, _dec in spec:
        vals = [f.attributes.get(name) for f in features]
        if ftype == "N":
            width = max([len(str(v)) for v in vals if v is not None] + [1])
            cols.append((name, short, "N", min(width, 18), 0))
        elif ftype == "F":
            cols.append((name, short, "N", 19, 6))
        else:
            width = max([len(str(v).encode()) for v in vals if v is not None] + [1])
            cols.append((name, short, "C", min(width, 254), 0))
    record = 1 + sum(c[3] for c in cols)
    header = 32 + 32 * len(cols) + 1
    today = _dt.date.today()
    out = bytearray(
        struct.pack(
            "<BBBBIHH20x",
            3,
            today.year - 1900,
            today.month,
            today.day,
            len(features),
            header,
            record,
        )
    )
    for _, short, ftype, width, dec in cols:
        out += struct.pack("<11sc4xBB14x", short.encode(), ftype.encode(), width, dec)
    out += b"\x0d"
    for f in features:
        out += b" "
        for name, _, ftype, width, dec in cols:
            v = f.attributes.get(name)
            if v is None:
                text = b""
            elif ftype == "N" and dec:
                text = f"{float(v):.{dec}f}".encode()
                if len(text) > width:
                    text = f"{float(v):.{width - 7}e}".encode()
            elif ftype == "N":
                text = str(int(v)).encode()
            else:
                text = str(v).encode()[:width]
                text = text.decode("utf-8", "ignore").encode()
            out += text.rjust(width) if ftype == "N" else text.ljust(width)
    out += b"\x1a"
    path.write_bytes(bytes(out))


def write_shapefile(path: Path, features: Sequence[Feature], crs_wkt_esri: str | None) -> None:
    kinds = {f.kind for f in features}
    if len(kinds) != 1:
        raise GisError(
            "a shapefile holds one geometry type; export points, lines and polygons "
            "to separate files"
        )
    kind = kinds.pop()
    multi = kind == "point" and any(len(np.vstack(f.parts)) > 1 for f in features)
    st = {"point": 18 if multi else 11, "line": 13, "polygon": 15}[kind]
    recs: list[bytes] = []
    for f in features:
        if kind == "point" and not multi:
            p = f.parts[0][0]
            body = struct.pack("<i3dd", st, p[0], p[1], p[2], 0.0)
        else:
            if kind == "polygon":
                parts = []
                for rings in _polygons(f.parts):
                    # ESRI: outer rings clockwise, holes counter-clockwise, closed.
                    parts += [np.vstack([r, r[:1]])[::-1] for r in rings]
            elif kind == "point":
                parts = [np.vstack(f.parts)]
            else:
                parts = list(f.parts)
            pts = np.vstack(parts)
            lo, hi = pts.min(axis=0), pts.max(axis=0)
            body = struct.pack("<i4d", st, lo[0], lo[1], hi[0], hi[1])
            if kind == "point":
                body += struct.pack("<i", len(pts))
            else:
                starts = np.cumsum([0] + [len(p) for p in parts[:-1]])
                body += struct.pack("<2i", len(parts), len(pts))
                body += struct.pack(f"<{len(parts)}i", *starts.tolist())
            body += pts[:, :2].astype("<f8").tobytes()
            body += struct.pack("<2d", lo[2], hi[2]) + pts[:, 2].astype("<f8").tobytes()
            body += struct.pack("<2d", 0.0, 0.0) + np.zeros(len(pts), "<f8").tobytes()
        recs.append(body)
    lo, hi = _bbox(features)

    def header(length_bytes: int) -> bytes:
        return struct.pack(">7i", 9994, 0, 0, 0, 0, 0, length_bytes // 2) + struct.pack(
            "<2i8d", 1000, st, lo[0], lo[1], hi[0], hi[1], lo[2], hi[2], 0.0, 0.0
        )

    shp = bytearray()
    shx = bytearray()
    offset = 100
    for i, body in enumerate(recs):
        shx += struct.pack(">2i", offset // 2, len(body) // 2)
        shp += struct.pack(">2i", i + 1, len(body) // 2) + body
        offset += 8 + len(body)
    path.write_bytes(header(100 + len(shp)) + bytes(shp))
    path.with_suffix(".shx").write_bytes(header(100 + len(shx)) + bytes(shx))
    _write_dbf(path.with_suffix(".dbf"), features)
    path.with_suffix(".cpg").write_text("UTF-8")
    if crs_wkt_esri:
        path.with_suffix(".prj").write_text(crs_wkt_esri)


# -- GeoPackage -------------------------------------------------------------------------

_GPKG_APP_ID = 0x47504B47
_GPKG_TYPES = {"point": "GEOMETRY", "line": "GEOMETRY", "polygon": "GEOMETRY"}


def gpkg_layers(path: Path) -> list[str]:
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as con:
        try:
            rows = con.execute(
                "SELECT table_name FROM gpkg_contents WHERE data_type = 'features'"
            ).fetchall()
        except sqlite3.DatabaseError as exc:
            raise GisError(f"{path.name}: not a GeoPackage ({exc})") from None
    return [r[0] for r in rows]


def _gpkg_geometry(blob: bytes) -> bytes | None:
    if blob[:2] != b"GP":
        return blob  # plain WKB (non-conforming writers)
    flags = blob[3]
    if flags & 0x10:  # extended geometry
        raise GisError("GeoPackage extended geometry types are not supported")
    if flags & 0x20:
        return None
    env = (flags >> 1) & 0x07
    size = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}.get(env)
    if size is None:
        raise GisError("damaged GeoPackage geometry header")
    return blob[8 + size :]


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def read_geopackage(path: Path, layer: str | None = None) -> Layer:
    names = gpkg_layers(path)
    if not names:
        raise GisError(f"{path.name}: the GeoPackage has no feature layers")
    if layer is None:
        if len(names) > 1:
            raise GisError(f"{path.name}: choose a layer: {', '.join(names)}")
        layer = names[0]
    if layer not in names:
        raise GisError(f"{path.name}: no layer {layer!r}; layers: {', '.join(names)}")
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as con:
        geom_col, srs_id, z = con.execute(
            "SELECT column_name, srs_id, z FROM gpkg_geometry_columns WHERE table_name = ?",
            (layer,),
        ).fetchone()
        row = con.execute(
            "SELECT definition FROM gpkg_spatial_ref_sys WHERE srs_id = ?", (srs_id,)
        ).fetchone()
        crs = None if row is None or row[0] in (None, "undefined") else str(row[0])
        if crs is None and srs_id == 4326:
            crs = WGS84
        cur = con.execute(f"SELECT * FROM {_q(layer)}")
        cols = [d[0] for d in cur.description]
        feats: list[Feature] = []
        for rec in cur:
            attrs: dict[str, Value] = {}
            blob = None
            for c, v in zip(cols, rec, strict=True):
                if c == geom_col:
                    blob = v
                elif c != "fid" and not isinstance(v, bytes):
                    attrs[c] = v
            if blob is None:
                continue
            wkb = _gpkg_geometry(bytes(blob))
            f = None if wkb is None else _feature_from_wkb(wkb, attrs)
            if f is not None:
                feats.append(f)
    return Layer(layer, feats, crs, bool(z))


def write_geopackage(  # noqa: PLR0913 - keyword-only CRS options
    path: Path,
    layer: str,
    features: Sequence[Feature],
    *,
    crs_wkt: str | None,
    srs_name: str,
    epsg: int | None,
) -> None:
    """Write one layer; an existing GeoPackage keeps its other layers."""
    con = sqlite3.connect(path)
    try:
        con.execute(f"PRAGMA application_id = {_GPKG_APP_ID}")
        con.execute("PRAGMA user_version = 10300")
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS gpkg_spatial_ref_sys (
              srs_name TEXT NOT NULL, srs_id INTEGER PRIMARY KEY,
              organization TEXT NOT NULL, organization_coordsys_id INTEGER NOT NULL,
              definition TEXT NOT NULL, description TEXT);
            CREATE TABLE IF NOT EXISTS gpkg_contents (
              table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT NULL,
              identifier TEXT UNIQUE, description TEXT DEFAULT '',
              last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
              min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE, srs_id INTEGER,
              CONSTRAINT fk_gc_r_srs_id FOREIGN KEY (srs_id)
                REFERENCES gpkg_spatial_ref_sys(srs_id));
            CREATE TABLE IF NOT EXISTS gpkg_geometry_columns (
              table_name TEXT NOT NULL, column_name TEXT NOT NULL,
              geometry_type_name TEXT NOT NULL, srs_id INTEGER NOT NULL,
              z TINYINT NOT NULL, m TINYINT NOT NULL,
              CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name),
              CONSTRAINT fk_gc_tn FOREIGN KEY (table_name) REFERENCES gpkg_contents(table_name),
              CONSTRAINT fk_gc_srs FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys (srs_id));
            INSERT OR IGNORE INTO gpkg_spatial_ref_sys VALUES
              ('Undefined cartesian SRS', -1, 'NONE', -1, 'undefined', 'undefined cartesian'),
              ('Undefined geographic SRS', 0, 'NONE', 0, 'undefined', 'undefined geographic');
            """
        )
        if crs_wkt is None:
            srs_id = -1
        else:
            srs_id = epsg if epsg is not None else 100000
            if epsg is None:
                row = con.execute(
                    "SELECT srs_id FROM gpkg_spatial_ref_sys WHERE definition = ?", (crs_wkt,)
                ).fetchone()
                if row is not None:
                    srs_id = int(row[0])
                else:
                    srs_id = max(
                        100000,
                        1
                        + (
                            con.execute("SELECT max(srs_id) FROM gpkg_spatial_ref_sys").fetchone()[
                                0
                            ]
                            or 0
                        ),
                    )
            con.execute(
                "INSERT OR IGNORE INTO gpkg_spatial_ref_sys VALUES (?, ?, ?, ?, ?, ?)",
                (srs_name, srs_id, "EPSG" if epsg else "NONE", epsg or srs_id, crs_wkt, srs_name),
            )
        con.execute(f"DROP TABLE IF EXISTS {_q(layer)}")
        con.execute("DELETE FROM gpkg_geometry_columns WHERE table_name = ?", (layer,))
        con.execute("DELETE FROM gpkg_contents WHERE table_name = ?", (layer,))
        spec = _dbf_fields(features)
        sqltype = {"N": "INTEGER", "F": "REAL", "C": "TEXT"}
        cols = ", ".join(f"{_q(name)} {sqltype[t]}" for name, _, t, _ in spec)
        con.execute(
            f"CREATE TABLE {_q(layer)} (fid INTEGER PRIMARY KEY AUTOINCREMENT, geom BLOB"
            + (f", {cols})" if cols else ")")
        )
        lo, hi = _bbox(features)
        con.execute(
            "INSERT INTO gpkg_contents (table_name, data_type, identifier, min_x, min_y, "
            "max_x, max_y, srs_id) VALUES (?, 'features', ?, ?, ?, ?, ?, ?)",
            (layer, layer, lo[0], lo[1], hi[0], hi[1], srs_id),
        )
        con.execute(
            "INSERT INTO gpkg_geometry_columns VALUES (?, 'geom', 'GEOMETRY', ?, 1, 0)",
            (layer, srs_id),
        )
        names = [name for name, *_ in spec]
        marks = ", ".join("?" for _ in range(len(names) + 1))
        insert = (
            f"INSERT INTO {_q(layer)} (geom{''.join(', ' + _q(n) for n in names)}) VALUES ({marks})"
        )
        for f in features:
            pts = np.vstack(f.parts)
            a, b = pts.min(axis=0), pts.max(axis=0)
            # header: magic, version 0, flags (little endian, xyz envelope = 2)
            head = b"GP" + struct.pack(
                "<BBi6d", 0, 0b0101, srs_id, a[0], b[0], a[1], b[1], a[2], b[2]
            )
            con.execute(insert, (head + _wkb(f), *[f.attributes.get(n) for n in names]))
        con.commit()
    finally:
        con.close()


# -- KML ----------------------------------------------------------------------------------

_KML_NS = "http://www.opengis.net/kml/2.2"


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _kml_coords(text: str | None) -> Floats:
    pts = []
    for tok in (text or "").split():
        vals = [float(v) for v in tok.split(",") if v]
        if len(vals) >= 2:
            pts.append(vals)
    return _xyz(pts)


def _kml_geometries(el: ET.Element) -> list[tuple[Kind, list[Floats]]]:
    out: list[tuple[Kind, list[Floats]]] = []
    for g in el:
        tag = _local(g.tag)
        if tag == "Point":
            c = next((x for x in g.iter() if _local(x.tag) == "coordinates"), None)
            out.append(("point", [_kml_coords(c.text if c is not None else "")]))
        elif tag in ("LineString", "LinearRing"):
            c = next((x for x in g.iter() if _local(x.tag) == "coordinates"), None)
            p = _kml_coords(c.text if c is not None else "")
            out.append(("polygon", [_open_ring(p)]) if tag == "LinearRing" else ("line", [p]))
        elif tag == "Polygon":
            rings = [
                _open_ring(_kml_coords(c.text)) for c in g.iter() if _local(c.tag) == "coordinates"
            ]
            out.append(("polygon", [r for r in rings if len(r) >= 3]))
        elif tag == "MultiGeometry":
            out.extend(_kml_geometries(g))
    return out


def read_kml(path: Path) -> Layer:
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise GisError(f"{path.name}: not a KML file ({exc})") from None
    feats: list[Feature] = []
    for pm in root.iter():
        if _local(pm.tag) != "Placemark":
            continue
        attrs: dict[str, Value] = {}
        for child in pm:
            tag = _local(child.tag)
            if tag in ("name", "description") and child.text:
                attrs[tag] = child.text.strip()
        for d in pm.iter():
            if _local(d.tag) == "Data":
                v = next((x.text for x in d if _local(x.tag) == "value"), None)
                attrs[d.get("name", "")] = v
            elif _local(d.tag) == "SimpleData":
                attrs[d.get("name", "")] = d.text
        geoms = _kml_geometries(pm)
        by_kind: dict[Kind, list[Floats]] = {}
        for kind, parts in geoms:
            by_kind.setdefault(kind, []).extend(p for p in parts if len(p))
        for kind, parts in by_kind.items():
            feats.append(Feature(kind, tuple(parts), dict(attrs)))
    return Layer(path.stem, feats, WGS84, True)


def _kml_text(p: Floats) -> str:
    return " ".join(f"{x:.9f},{y:.9f},{z:.3f}" for x, y, z in p)


def write_kml(path: Path, name: str, features: Sequence[Feature]) -> None:
    """Coordinates must already be WGS 84 longitude, latitude (degrees)."""
    ET.register_namespace("", _KML_NS)
    k = f"{{{_KML_NS}}}"
    root = ET.Element(k + "kml")
    doc = ET.SubElement(root, k + "Document")
    ET.SubElement(doc, k + "name").text = name
    for f in features:
        pm = ET.SubElement(doc, k + "Placemark")
        label = f.attributes.get("name")
        if label is not None:
            ET.SubElement(pm, k + "name").text = str(label)
        ext = ET.SubElement(pm, k + "ExtendedData")
        for key, v in f.attributes.items():
            d = ET.SubElement(ext, k + "Data", name=key)
            ET.SubElement(d, k + "value").text = "" if v is None else str(v)
        multi = ET.SubElement(pm, k + "MultiGeometry")

        def geom(tag: str, parent: ET.Element = multi) -> ET.Element:
            g = ET.SubElement(parent, k + tag)
            ET.SubElement(g, k + "altitudeMode").text = "absolute"
            return g

        if f.kind == "point":
            for p in np.vstack(f.parts):
                ET.SubElement(geom("Point"), k + "coordinates").text = _kml_text(p[None])
        elif f.kind == "line":
            for p in f.parts:
                ET.SubElement(geom("LineString"), k + "coordinates").text = _kml_text(p)
        else:
            for rings in _polygons(f.parts):
                poly = geom("Polygon")
                for i, r in enumerate(rings):
                    b = ET.SubElement(
                        poly, k + ("outerBoundaryIs" if i == 0 else "innerBoundaryIs")
                    )
                    lr = ET.SubElement(b, k + "LinearRing")
                    ET.SubElement(lr, k + "coordinates").text = _kml_text(np.vstack([r, r[:1]]))
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


# -- GeoJSON ------------------------------------------------------------------------------


def _gj_geometry(g: dict[str, Any]) -> list[tuple[Kind, list[Floats]]]:  # noqa: PLR0911
    t = g.get("type")
    c: Any = g.get("coordinates") or []
    if t == "Point":
        return [("point", [_xyz([c])])] if c else []
    if t == "MultiPoint":
        return [("point", [_xyz(c)])] if c else []
    if t == "LineString":
        return [("line", [_xyz(c)])]
    if t == "MultiLineString":
        return [("line", [_xyz(p) for p in c])]
    if t == "Polygon":
        return [("polygon", [_open_ring(_xyz(r)) for r in c])]
    if t == "MultiPolygon":
        return [("polygon", [_open_ring(_xyz(r)) for poly in c for r in poly])]
    if t == "GeometryCollection":
        return [x for sub in g.get("geometries", []) for x in _gj_geometry(sub)]
    raise GisError(f"GeoJSON geometry type {t!r} is not supported")


def read_geojson(path: Path) -> Layer:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise GisError(f"{path.name}: not a GeoJSON file ({exc})") from None
    crs = WGS84
    name = (data.get("crs") or {}).get("properties", {}).get("name")
    if name:
        crs = str(name)
        if crs.startswith("urn:ogc:def:crs:"):
            urn = crs.split(":")
            crs = f"{urn[4]}:{urn[-1]}" if urn[-1] != "CRS84" else WGS84
    items = data.get("features") if data.get("type") == "FeatureCollection" else [data]
    feats: list[Feature] = []
    for item in items or []:
        geom = item.get("geometry") if item.get("type") == "Feature" else item
        if not geom:
            continue
        props = {
            k: v
            for k, v in (item.get("properties") or {}).items()
            if not isinstance(v, (dict, list))
        }
        by_kind: dict[Kind, list[Floats]] = {}
        for kind, parts in _gj_geometry(geom):
            by_kind.setdefault(kind, []).extend(p for p in parts if len(p))
        for kind, parts in by_kind.items():
            feats.append(Feature(kind, tuple(parts), props))
    return Layer(path.stem, feats, crs, True)


def write_geojson(path: Path, name: str, features: Sequence[Feature], crs: str | None) -> None:
    """``crs`` None means RFC 7946 (WGS 84 lon/lat); otherwise a legacy crs member."""

    def c(p: Floats) -> list[list[float]]:
        return [[round(float(v), 9) for v in row] for row in p]

    out = []
    for f in features:
        if f.kind == "point":
            pts = np.vstack(f.parts)
            g: dict[str, Any] = (
                {"type": "Point", "coordinates": c(pts)[0]}
                if len(pts) == 1
                else {"type": "MultiPoint", "coordinates": c(pts)}
            )
        elif f.kind == "line":
            g = (
                {"type": "LineString", "coordinates": c(f.parts[0])}
                if len(f.parts) == 1
                else {"type": "MultiLineString", "coordinates": [c(p) for p in f.parts]}
            )
        else:
            polys = [[c(np.vstack([r, r[:1]])) for r in rings] for rings in _polygons(f.parts)]
            g = (
                {"type": "Polygon", "coordinates": polys[0]}
                if len(polys) == 1
                else {"type": "MultiPolygon", "coordinates": polys}
            )
        props = {
            k: (None if isinstance(v, float) and not math.isfinite(v) else v)
            for k, v in f.attributes.items()
        }
        out.append({"type": "Feature", "properties": props, "geometry": g})
    doc: dict[str, Any] = {"type": "FeatureCollection", "name": name, "features": out}
    if crs is not None:
        doc["crs"] = {"type": "name", "properties": {"name": crs}}
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")


# -- dispatch -----------------------------------------------------------------------------


def read_layer(path: str | Path, layer: str | None = None) -> Layer:
    p = Path(path)
    if not p.exists():
        raise GisError(f"{p}: file not found")
    fmt = file_format(p)
    if fmt == "shp":
        return read_shapefile(p)
    if fmt == "gpkg":
        return read_geopackage(p, layer)
    if fmt == "kml":
        return read_kml(p)
    return read_geojson(p)
