"""Bench crest and toe lines and as-built bench geometry (OC15).

Lines
    The surface (a survey TIN, or one made from a point cloud) is sampled on
    a grid of ``cell`` m. Cells steeper than the user's face angle limit are
    bench face; face patches smaller than ``min_area`` are dropped. The face
    outline is traced (contour of the face indicator at 0.5) and every
    outline vertex is classed by the ground on its non-face side: higher
    than the face beside it -> crest, lower -> toe. Runs shorter than
    ``min_length`` are dropped. Lines carry the surface elevation.

Geometry
    Every ``spacing`` m along the crest lines a profile is cut down the
    steepest descent (aspect of the face) and sampled every ``step`` m on the
    TIN. On the profile the crest is where the slope first reaches the face
    limit, the toe where it falls below it again, and the next crest below
    ends the berm. Per profile: face height, face angle
    (atan(height / horizontal run)) and berm width. Measured values are
    checked against the user's design values and tolerances; nothing is
    built in.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from scipy import ndimage

from minecore._core import MineCoreError
from minecore.strings import String
from minecore.surfaces import Surface
from minecore.surfacetools import contours, surface_grid

Floats = npt.NDArray[np.float64]

CREST, TOE = "TEPE", "TOPUK"


class BenchError(MineCoreError):
    """Invalid bench extraction input."""


@dataclass(frozen=True)
class BenchLines:
    crests: list[String]
    toes: list[String]
    face_area: float  # m2 plan, cells classed as face
    cell: float


def extract_lines(
    surface: Surface,
    *,
    face_min_deg: float,
    cell: float,
    min_area: float = 0.0,
    min_length: float = 0.0,
) -> BenchLines:
    if not 0 < face_min_deg < 90:
        raise BenchError("the face angle limit must be between 0 and 90 degrees")
    g = surface_grid(surface, cell)
    finite = np.isfinite(g.slope)
    face = finite & (np.nan_to_num(g.slope) >= face_min_deg)
    if min_area > 0:
        lab, n = ndimage.label(face)
        if n:
            sizes = ndimage.sum(face, lab, np.arange(1, n + 1)) * cell * cell
            face &= np.isin(lab, np.flatnonzero(sizes >= min_area) + 1)
    if not face.any():
        raise BenchError("no cells reach the face angle limit")
    gx, gy = np.meshgrid(g.x, g.y)
    ind = np.column_stack([gx[finite], gy[finite], face[finite].astype(float)])
    lines = contours(Surface(ind), levels=[0.5], index_every=0)

    def cell_of(xy: Floats) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], Floats]:
        i = np.clip(np.round((xy[:, 1] - g.y[0]) / cell).astype(np.int64), 0, len(g.y) - 1)
        j = np.clip(np.round((xy[:, 0] - g.x[0]) / cell).astype(np.int64), 0, len(g.x) - 1)
        return i, j, face[i, j].astype(float)

    crests: list[String] = []
    toes: list[String] = []
    for c in lines:
        p = c.points[:, :2]
        ring = np.vstack([p[-1:], p, p[:1]]) if c.closed else np.vstack([p[:1], p, p[-1:]])
        tan = ring[2:] - ring[:-2]
        tan /= np.maximum(np.hypot(tan[:, 0], tan[:, 1]), 1e-12)[:, None]
        nrm = np.column_stack([-tan[:, 1], tan[:, 0]])
        a, b = p + cell * nrm, p - cell * nrm
        _, _, fa = cell_of(a)
        _, _, fb = cell_of(b)
        face_side = np.where(fa > fb, 1, np.where(fb > fa, -1, 0))
        fp = np.where(face_side[:, None] > 0, a, b)
        op = np.where(face_side[:, None] > 0, b, a)
        zf = surface.elevation(fp)[0]
        zo = surface.elevation(op)[0]
        cls = np.where(face_side == 0, 0, np.where(zo > zf, 1, -1))  # 1 crest, -1 toe
        z = surface.elevation(p)[0]
        start = 0
        for k in range(1, len(p) + 1):
            if k == len(p) or cls[k] != cls[start]:
                run = np.column_stack([p[start:k], z[start:k]])
                length = (
                    float(np.hypot(*np.diff(run[:, :2], axis=0).T).sum()) if k - start > 1 else 0
                )
                if cls[start] != 0 and k - start >= 2 and length >= min_length:
                    if cls[start] > 0:
                        crests.append(String(run, False, CREST))
                    else:
                        toes.append(String(run, False, TOE))
                start = k
    return BenchLines(crests, toes, float(face.sum() * cell * cell), cell)


# -- geometry ------------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchProfile:
    y: float  # seed on the crest line (east, north, z)
    x: float
    z: float
    azimuth: float  # profile direction, degrees from north, downhill
    crest_z: float
    toe_z: float
    height: float
    run: float
    angle: float
    berm: float  # m, NaN when no bench below within reach


def measure(  # noqa: PLR0913 - keyword-only options
    surface: Surface,
    crests: Sequence[String],
    *,
    face_min_deg: float,
    spacing: float,
    reach: float,
    step: float = 0.1,
    min_height: float = 1.0,
) -> list[BenchProfile]:
    if spacing <= 0 or reach <= 0 or step <= 0:
        raise BenchError("spacing, reach and step must be positive")
    seeds = []
    for s in crests:
        p = s.points
        ch = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]
        for c in np.arange(spacing / 2, ch[-1], spacing):
            seeds.append([np.interp(c, ch, p[:, k]) for k in range(2)])
    if not seeds:
        return []
    sd = np.array(seeds)
    # Downhill direction from finite differences of the TIN around each seed.
    h = 0.5
    ex, ey = np.array([h, 0.0]), np.array([0.0, h])
    zx = surface.elevation(sd + ex)[0] - surface.elevation(sd - ex)[0]
    zy = surface.elevation(sd + ey)[0] - surface.elevation(sd - ey)[0]
    d = -np.column_stack([zx, zy])
    d /= np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-12)[:, None]
    t = np.arange(-2.0, reach + step / 2, step)
    samples = sd[:, None, :] + t[None, :, None] * d[:, None, :]
    flat = samples.reshape(-1, 2)
    z = surface.elevation(flat)[0].reshape(len(sd), len(t))
    inside = surface.contains(flat).reshape(len(sd), len(t))
    limit = math.tan(math.radians(face_min_deg)) * step
    out = []
    for k in range(len(sd)):
        drop = -np.diff(z[k])
        ok = inside[k, :-1] & inside[k, 1:]
        steep = (drop >= limit) & ok
        i = int(np.argmax(steep))
        if not steep[i]:
            continue
        rest = ~steep[i:]
        if not rest.any():
            continue
        j = i + int(np.argmax(rest))
        if not ok[j - 1]:
            continue
        height = float(z[k, i] - z[k, j])
        if height < min_height:
            continue
        run = (j - i) * step
        nxt = steep[j:]
        berm = float(np.argmax(nxt) * step) if nxt.any() else math.nan
        if nxt.any() and not ok[j : j + int(np.argmax(nxt))].all():
            berm = math.nan
        az = math.degrees(math.atan2(d[k, 0], d[k, 1])) % 360
        out.append(
            BenchProfile(
                float(sd[k, 0]),
                float(sd[k, 1]),
                float(z[k, i]),
                az,
                float(z[k, i]),
                float(z[k, j]),
                height,
                run,
                math.degrees(math.atan2(height, run)),
                berm,
            )
        )
    return out


@dataclass(frozen=True)
class Design:
    face_angle: float
    angle_tolerance: float
    bench_height: float
    height_tolerance: float
    min_berm: float


@dataclass(frozen=True)
class Stat:
    name: str
    n: int
    mean: float
    p10: float
    p90: float
    passing: float  # share within design tolerance, NaN without a design


def summarise(profiles: Sequence[BenchProfile], design: Design | None = None) -> list[Stat]:
    rows = []
    for name, vals, ok in (
        ("face angle, deg", [p.angle for p in profiles],
         (lambda v: abs(v - design.face_angle) <= design.angle_tolerance) if design else None),
        ("bench height, m", [p.height for p in profiles],
         (lambda v: abs(v - design.bench_height) <= design.height_tolerance) if design else None),
        ("berm width, m", [p.berm for p in profiles if math.isfinite(p.berm)],
         (lambda v: v >= design.min_berm) if design else None),
    ):  # fmt: skip
        a = np.array(vals, np.float64)
        if not len(a):
            rows.append(Stat(name, 0, math.nan, math.nan, math.nan, math.nan))
            continue
        passing = float(np.mean([ok(v) for v in a])) if ok else math.nan
        rows.append(
            Stat(
                name,
                len(a),
                float(a.mean()),
                float(np.percentile(a, 10)),
                float(np.percentile(a, 90)),
                passing,
            )
        )
    return rows


def report_lines(
    lines: BenchLines, profiles: Sequence[BenchProfile], design: Design | None
) -> list[str]:
    length = sum(float(np.hypot(*np.diff(s.points[:, :2], axis=0).T).sum()) for s in lines.crests)
    out = [
        f"face area (plan)  : {lines.face_area:,.0f} m2 at {lines.cell} m cells",
        f"crest lines       : {len(lines.crests)} ({length:,.1f} m)",
        f"toe lines         : {len(lines.toes)}",
        f"profiles measured : {len(profiles)}",
        "quantity,n,mean,p10,p90,within_design_%",
    ]
    for s in summarise(profiles, design):
        pct = "" if math.isnan(s.passing) else f"{100 * s.passing:.0f}"
        out.append(f"{s.name},{s.n},{s.mean:.2f},{s.p10:.2f},{s.p90:.2f},{pct}")
    return out


def write_profiles_csv(profiles: Sequence[BenchProfile], path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["Y", "X", "Z", "azimuth", "crest_z", "toe_z", "height", "run", "angle",
                    "berm"])  # fmt: skip
        for p in profiles:
            w.writerow([f"{v:.3f}" for v in (p.y, p.x, p.z, p.azimuth, p.crest_z, p.toe_z,
                                               p.height, p.run, p.angle, p.berm)])  # fmt: skip
