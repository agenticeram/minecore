"""Field survey data with point codes, automatic drawing, and stake-out (OC04, OC05).

Input (OC04)
    * delimited point files (comma, semicolon, tab or spaces): name, Y, X, Z
      and an optional code, in a column order the user gives (default
      ``name,y,x,z,code``), header lines skipped;
    * Leica GSI-8 / GSI-16 (published word index format): word 11 point
      number, 71 code, 81 easting, 82 northing, 83 height; unit digits 0
      (mm), 6 (0.1 mm) and 8 (0.01 mm); feet are refused.

Codes and drawing
    A code list (``code;layer;kind;surface``) says what each field code is:
    ``kind`` point, line or closed; ``surface`` yes (spot height), breakline
    (line used as a breakline) or no. A field code is ``CODE`` or
    ``CODE.n`` (string number n, so two toe lines can be picked up together)
    followed by an optional control word: start a new string, end it, or
    close it (the words are user settings, defaults B, S, K). Several codes
    on one point are separated by ``/``. Lines become string sets (one layer
    per code-list layer); spot heights and breaklines can make a surface.
    Unknown codes are reported, never guessed.

Stake-out (OC05)
    Points along design strings at a chainage interval (and at every vertex)
    with optional parallel offsets, z from the string or from a design
    surface; and a check of staked (measured) points against the design:
    chainage, perpendicular offset and cut/fill to the surface, flagged
    against the user's tolerances.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt

from minecore._core import MineCoreError
from minecore.strings import String
from minecore.surfaces import Surface, SurfaceReport, build_surface

Floats = npt.NDArray[np.float64]


class FieldDataError(MineCoreError):
    """Invalid field survey data or code list."""


@dataclass(frozen=True)
class FieldPoint:
    name: str
    y: float
    x: float
    z: float
    code: str = ""
    line: int = 0


# -- reading -----------------------------------------------------------------------------


def _split(line: str) -> list[str]:
    for sep in (";", "\t"):
        if sep in line:
            return [c.strip() for c in line.split(sep)]
    if line.count(",") >= 3:
        return [c.strip() for c in line.split(",")]
    return line.split()


def read_points(path: str | Path, columns: str = "name,y,x,z,code") -> list[FieldPoint]:
    """Delimited point file. ``columns`` names the columns in order; use
    ``skip`` for columns to ignore. The code column takes the rest of the line
    when the file is space separated."""
    cols = [c.strip().lower() for c in columns.split(",")]
    for need in ("name", "y", "x"):
        if need not in cols:
            raise FieldDataError(f"the column list needs {need!r}")
    out: list[FieldPoint] = []
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    for i, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        cells = _split(raw)
        if "code" in cols and len(cells) > len(cols):
            k = cols.index("code")
            if k == len(cols) - 1:
                cells = [*cells[:k], " ".join(cells[k:])]
        rec = dict(zip(cols, cells, strict=False))
        try:
            y, x = float(rec["y"].replace(",", ".")), float(rec["x"].replace(",", "."))
            z = float(rec["z"].replace(",", ".")) if rec.get("z") not in (None, "") else math.nan
        except (KeyError, ValueError):
            if out:
                raise FieldDataError(f"line {i}: cannot read {raw.strip()!r}") from None
            continue  # header
        out.append(FieldPoint(rec["name"], y, x, z, rec.get("code", "").strip(), i))
    if not out:
        raise FieldDataError(f"{Path(path).name}: no points read")
    return out


_GSI_SCALE = {"0": 1e-3, "6": 1e-4, "8": 1e-5}


def read_gsi(path: str | Path) -> list[FieldPoint]:
    """Leica GSI-8 or GSI-16 point records (words 11, 71, 81, 82, 83)."""
    out: list[FieldPoint] = []
    text = Path(path).read_text(encoding="ascii", errors="replace")
    for i, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip().lstrip("*")
        if not line:
            continue
        rec: dict[str, str] = {}
        vals: dict[str, float] = {}
        for word in line.split():
            if len(word) < 8:
                continue
            wi, unit, data = word[:2], word[5], word[6:]
            if wi in ("11", "71"):
                rec[wi] = data[1:].lstrip("0").strip() or "0"
            elif wi in ("81", "82", "83"):
                if unit not in _GSI_SCALE:
                    raise FieldDataError(f"line {i}: GSI unit {unit!r} is not metric")
                try:
                    vals[wi] = int(data) * _GSI_SCALE[unit]
                except ValueError:
                    raise FieldDataError(f"line {i}: bad GSI word {word!r}") from None
        if "81" in vals and "82" in vals:
            out.append(
                FieldPoint(
                    rec.get("11", str(len(out) + 1)),
                    vals["81"],
                    vals["82"],
                    vals.get("83", math.nan),
                    rec.get("71", ""),
                    i,
                )
            )
    if not out:
        raise FieldDataError(f"{Path(path).name}: no GSI point records (words 81 and 82)")
    return out


def read_field_file(path: str | Path, columns: str = "name,y,x,z,code") -> list[FieldPoint]:
    p = Path(path)
    if p.suffix.lower() == ".gsi":
        return read_gsi(p)
    return read_points(p, columns)


# -- code list ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CodeRule:
    code: str
    layer: str
    kind: str  # point, line, closed
    surface: str  # yes, breakline, no


def read_code_list(path: str | Path) -> dict[str, CodeRule]:
    rules: dict[str, CodeRule] = {}
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    for i, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        cells = _split(raw)
        if cells[0].lower() == "code" or cells[0].lower() == "kod":
            continue
        if len(cells) < 3:
            raise FieldDataError(f"line {i}: code;layer;kind[;surface] expected")
        kind = cells[2].lower()
        kind = {"nokta": "point", "cizgi": "line", "çizgi": "line", "kapali": "closed",
                "kapalı": "closed"}.get(kind, kind)  # fmt: skip
        surf = (cells[3].lower() if len(cells) > 3 else "no") or "no"
        surf = {"evet": "yes", "hayir": "no", "hayır": "no", "kirik": "breakline",
                "kırık": "breakline"}.get(surf, surf)  # fmt: skip
        if kind not in ("point", "line", "closed") or surf not in ("yes", "breakline", "no"):
            raise FieldDataError(f"line {i}: kind must be point/line/closed and surface "
                                 "yes/breakline/no")  # fmt: skip
        rules[cells[0].upper()] = CodeRule(cells[0].upper(), cells[1] or cells[0], kind, surf)
    if not rules:
        raise FieldDataError(f"{Path(path).name}: the code list is empty")
    return rules


# -- drawing -----------------------------------------------------------------------------


@dataclass
class Drawing:
    strings: dict[str, list[String]] = field(default_factory=dict)  # layer -> strings
    spot: list[Floats] = field(default_factory=list)  # surface spot heights
    breaklines: list[Floats] = field(default_factory=list)
    points_by_layer: dict[str, list[FieldPoint]] = field(default_factory=dict)
    unknown: dict[str, int] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def draw(
    points: Sequence[FieldPoint],
    rules: dict[str, CodeRule],
    *,
    start_word: str = "B",
    end_word: str = "S",
    close_word: str = "K",
) -> Drawing:
    """Strings, spot heights and breaklines from coded points (see the module text)."""
    d = Drawing()
    open_: dict[tuple[str, str], list[FieldPoint]] = {}
    controls = {start_word.upper(): "start", end_word.upper(): "end", close_word.upper(): "close"}

    def finish(key: tuple[str, str], closed: bool) -> None:
        pts = open_.pop(key, [])
        rule = rules[key[0]]
        if len(pts) < 2:
            if pts:
                d.notes.append(f"{key[0]}.{key[1]}: a string of one point ({pts[0].name}) dropped")
            return
        arr = np.array([[p.y, p.x, p.z] for p in pts])
        if np.isnan(arr[:, 2]).any():
            d.notes.append(f"{key[0]}.{key[1]}: points without height set to z = 0")
            arr[:, 2] = np.nan_to_num(arr[:, 2])
        is_closed = closed or rule.kind == "closed"
        if is_closed and len(arr) < 3:
            is_closed = False
        d.strings.setdefault(rule.layer, []).append(String(arr, is_closed, rule.layer))
        if rule.surface == "breakline":
            d.breaklines.append(np.vstack([arr, arr[:1]]) if is_closed else arr)

    for p in points:
        if not p.code:
            d.unknown["(no code)"] = d.unknown.get("(no code)", 0) + 1
            continue
        for part in p.code.split("/"):
            tokens = part.split()
            if not tokens:
                continue
            head = tokens[0].upper()
            control = controls.get(tokens[1].upper()) if len(tokens) > 1 else None
            code, _, sid = head.partition(".")
            rule = rules.get(code)
            if rule is None:
                d.unknown[code] = d.unknown.get(code, 0) + 1
                continue
            d.counts[code] = d.counts.get(code, 0) + 1
            d.points_by_layer.setdefault(rule.layer, []).append(p)
            if rule.surface == "yes" and math.isfinite(p.z):
                d.spot.append(np.array([p.y, p.x, p.z]))
            if rule.kind == "point":
                continue
            key = (code, sid or "1")
            if control == "start" and key in open_:
                finish(key, False)
            open_.setdefault(key, []).append(p)
            if control == "end":
                finish(key, False)
            elif control == "close":
                finish(key, True)
    for key in list(open_):
        finish(key, False)
    return d


def drawing_report(points: Sequence[FieldPoint], d: Drawing) -> list[str]:
    lines = [f"points read        : {len(points)}"]
    for code, n in sorted(d.counts.items()):
        lines.append(f"  {code:<16} {n} points")
    for layer, ss in sorted(d.strings.items()):
        length = sum(
            float(np.hypot(*np.diff(np.vstack([s.points, s.points[:1]]) if s.closed
                                    else s.points, axis=0)[:, :2].T).sum())
            for s in ss
        )  # fmt: skip
        lines.append(f"layer {layer:<12} {len(ss)} strings, {length:.2f} m")
    lines.append(f"spot heights       : {len(d.spot)}; breaklines: {len(d.breaklines)}")
    for code, n in sorted(d.unknown.items()):
        lines.append(f"UNKNOWN code {code!r}: {n} points (not in the code list)")
    lines.extend(f"note: {n}" for n in d.notes)
    return lines


def write_drawing_dxf(points: Sequence[FieldPoint], d: Drawing, path: str | Path) -> None:
    from minecore.io.dxf import Polyline, Text, write_dxf  # noqa: PLC0415

    polys = [Polyline(layer, s.points, s.closed) for layer, ss in d.strings.items() for s in ss]
    texts = [
        Text("NOKTA_ADI", np.array([p.y, p.x, 0.0 if math.isnan(p.z) else p.z]), p.name, 0.3)
        for p in points
    ]
    write_dxf(Path(path), polylines=polys, texts=texts)


def drawing_surface(
    d: Drawing, *, max_edge: float | None, tolerance: float = 0.01
) -> tuple[Surface, SurfaceReport]:
    """Surface from the drawing's spot heights and breaklines (``surfaces.build_surface``)."""
    pts = np.vstack(d.spot) if d.spot else np.zeros((0, 3))
    if len(pts) + sum(len(b) for b in d.breaklines) < 3:
        raise FieldDataError("not enough surface points (spot heights and breaklines)")
    surface, report = build_surface(
        pts, d.breaklines, max_edge=max_edge, tolerance=tolerance, z_tolerance=tolerance,
        tolerate_small_angles=True,
    )  # fmt: skip
    return surface, report


# -- stake-out -----------------------------------------------------------------------------


@dataclass(frozen=True)
class StakePoint:
    name: str
    y: float
    x: float
    z: float
    chainage: float
    offset: float
    string: str


def _chainages(p: Floats) -> Floats:
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))])


def stakeout_points(  # noqa: PLR0913 - keyword-only options
    strings: Sequence[String],
    interval: float,
    *,
    offsets: Sequence[float] = (0.0,),
    surface: Surface | None = None,
    prefix: str = "A",
    set_name: str = "",
) -> list[StakePoint]:
    """Points every ``interval`` m of chainage and at every vertex of each string;
    ``offsets`` (m, + left of the direction) give parallel rows. z comes from
    ``surface`` when given (design surface), else from the string."""
    if interval <= 0:
        raise FieldDataError("the stake-out interval must be positive")
    out: list[StakePoint] = []
    k = 0
    for si, s in enumerate(strings, start=1):
        p = np.vstack([s.points, s.points[:1]]) if s.closed else s.points
        ch = _chainages(p)
        marks = np.union1d(np.arange(0.0, ch[-1], interval), ch)
        for c in marks:
            j = min(int(np.searchsorted(ch, c, side="right")) - 1, len(p) - 2)
            seg = ch[j + 1] - ch[j]
            t = 0.0 if seg == 0 else (c - ch[j]) / seg
            base = p[j] + t * (p[j + 1] - p[j])
            d = p[j + 1, :2] - p[j, :2]
            n = np.hypot(*d)
            left = np.array([-d[1], d[0]]) / n if n > 0 else np.zeros(2)
            for off in offsets:
                xy = base[:2] + off * left
                z = float(base[2])
                if surface is not None:
                    z = float(surface.elevation(np.array([xy]))[0][0])
                k += 1
                out.append(StakePoint(f"{prefix}{k}", float(xy[0]), float(xy[1]), z, float(c),
                                      float(off), f"{set_name} #{si}"))  # fmt: skip
    return out


@dataclass(frozen=True)
class StakeCheck:
    point: FieldPoint
    string: str
    chainage: float
    offset: float  # m, + left
    dz: float  # measured - design (surface or string), + = fill above design
    ok: bool


def check_stakeout(  # noqa: PLR0913
    measured: Sequence[FieldPoint],
    strings: Sequence[String],
    *,
    surface: Surface | None = None,
    plan_tolerance: float,
    z_tolerance: float,
    set_name: str = "",
) -> list[StakeCheck]:
    """Each measured point against the nearest design string (plan) and the
    design surface or string elevation."""
    segs = []
    for si, s in enumerate(strings, start=1):
        p = np.vstack([s.points, s.points[:1]]) if s.closed else s.points
        ch = _chainages(p)
        for j in range(len(p) - 1):
            segs.append((si, p[j], p[j + 1], ch[j]))
    if not segs:
        raise FieldDataError("no design strings")
    a = np.array([s[1] for s in segs])
    b = np.array([s[2] for s in segs])
    out = []
    for m in measured:
        q = np.array([m.y, m.x])
        d = b[:, :2] - a[:, :2]
        l2 = np.einsum("ij,ij->i", d, d)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.clip(np.nan_to_num(np.einsum("ij,ij->i", q - a[:, :2], d) / l2), 0, 1)
        foot = a[:, :2] + t[:, None] * d
        dist = np.hypot(*(q - foot).T)
        k = int(np.argmin(dist))
        side = float(np.sign(d[k, 0] * (q[1] - a[k, 1]) - d[k, 1] * (q[0] - a[k, 0])))
        chain = float(segs[k][3] + t[k] * math.sqrt(l2[k]))
        if surface is not None:
            zd = float(surface.elevation(np.array([q]))[0][0])
        else:
            zd = float(a[k, 2] + t[k] * (b[k, 2] - a[k, 2]))
        dz = m.z - zd if math.isfinite(m.z) else math.nan
        off = side * float(dist[k])
        ok = abs(off) <= plan_tolerance and (not math.isfinite(dz) or abs(dz) <= z_tolerance)
        out.append(StakeCheck(m, f"{set_name} #{segs[k][0]}", chain, off, dz, ok))
    return out


def write_stake_csv(points: Sequence[StakePoint], path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["name", "Y", "X", "Z", "chainage", "offset", "string"])
        for p in points:
            w.writerow([p.name, f"{p.y:.3f}", f"{p.x:.3f}", f"{p.z:.3f}", f"{p.chainage:.3f}",
                        f"{p.offset:.3f}", p.string])  # fmt: skip


def check_lines(rows: Sequence[StakeCheck]) -> list[str]:
    bad = sum(not r.ok for r in rows)
    out = [f"{len(rows)} points checked, {bad} outside tolerance"]
    out.append("name,Y,X,Z,string,chainage,offset_m,dz_m,status")
    for r in rows:
        dz = "" if math.isnan(r.dz) else f"{r.dz:.3f}"
        out.append(
            f"{r.point.name},{r.point.y:.3f},{r.point.x:.3f},{r.point.z:.3f},{r.string},"
            f"{r.chainage:.3f},{r.offset:.3f},{dz},{'OK' if r.ok else 'OUT'}"
        )
    return out
