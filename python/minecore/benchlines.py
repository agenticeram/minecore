"""Bench crest and toe lines from a surveyed or scanned pit surface, and their
check against design lines (catalogue OC15 part; discontinuity extraction is
not done, see ``docs/KNOWN_LIMITATIONS.md``).

Method (exact on the triangulated surface, nothing is resampled):

* Every triangle is a plane; its slope (degrees from horizontal) is compared
  with the user's face angle. Triangles at or above it are *face*, the rest
  *bench* (berm, floor, ramp, crest rounding below the angle). Triangles that
  are vertical in plan (zero plan area, e.g. from a wall scan) count as face.
* A crest or toe edge is a triangle edge shared by one face triangle and one
  bench triangle. If the bench triangle lies higher than the face triangle
  (mean corner elevation), the edge is a crest; otherwise a toe. Edges on the
  outer boundary of the surface are never crest or toe.
* Edges are directed with the bench triangle on the left (the face on the
  right) and chained into polylines through shared vertices. A polyline that
  returns to its start is closed: around a pit, the crest and toe of one
  bench are closed loops.
* Lines shorter (plan length) than the user's minimum are dropped as noise;
  the rest are optionally thinned by Douglas-Peucker with the user's
  tolerance (3-D distance).

The design check samples each extracted line every ``spacing`` metres and
measures the plan distance of every sample to the nearest design line of the
same kind; the share of samples within the tolerance is reported. Distances
are unsigned (no "behind / in front of design" sign).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from minecore import stringops
from minecore._core import MineCoreError
from minecore.strings import String
from minecore.surfaces import Surface
from minecore.surfacetools import _chain, _plane_gradient

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

CREST, TOE = "crest", "toe"
LAYERS = {CREST: "BASAMAK_UST_KENAR", TOE: "BASAMAK_ALT_KENAR"}


class BenchLineError(MineCoreError):
    """Invalid crest/toe extraction input."""


@dataclass(frozen=True)
class BenchLine:
    kind: str  # "crest" or "toe"
    points: Floats  # n x 3, surface vertices along the line
    closed: bool

    @property
    def length(self) -> float:
        """Plan length, m."""
        p = self.points[:, :2]
        if self.closed:
            p = np.vstack([p, p[:1]])
        return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())

    @property
    def mean_z(self) -> float:
        return float(self.points[:, 2].mean())

    def as_string(self) -> String:
        return String(self.points, self.closed, LAYERS[self.kind])


@dataclass(frozen=True)
class Extraction:
    lines: list[BenchLine]
    face_triangles: int
    bench_triangles: int
    face_plan_area: float  # m2
    dropped_short: int  # lines shorter than the minimum length

    def of(self, kind: str) -> list[BenchLine]:
        return [line for line in self.lines if line.kind == kind]


def _triangle_slopes(surface: Surface) -> tuple[Ints, Floats, Floats]:
    """Triangles in counter-clockwise plan order, their slope (deg) and plan area."""
    tri = surface.triangles().copy()
    xy = surface.points[tri][:, :, :2] - surface.points[:, :2].min(axis=0)
    u, v = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
    cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    cw = cross < 0
    tri[cw] = tri[cw][:, [0, 2, 1]]
    xy = surface.points[tri][:, :, :2] - surface.points[:, :2].min(axis=0)
    plan = 0.5 * np.abs(cross)
    flat_in_plan = plan <= 1e-12
    g = _plane_gradient(xy, surface.points[tri][:, :, 2])
    slope = np.degrees(np.arctan(np.hypot(g[:, 0], g[:, 1])))
    slope = np.where(flat_in_plan | ~np.isfinite(slope), 90.0, slope)
    return tri, slope, plan


def extract(
    surface: Surface,
    face_angle: float,
    min_length: float,
    simplify: float = 0.0,
) -> Extraction:
    """Crest and toe lines of ``surface``.

    ``face_angle``: triangles at least this steep (degrees) are bench faces.
    ``min_length``: shorter lines (plan, m) are dropped. ``simplify``:
    Douglas-Peucker tolerance in m (0 keeps every surface vertex).
    """
    if not (math.isfinite(face_angle) and 0.0 < face_angle < 90.0):
        raise BenchLineError("the face angle must be between 0 and 90 degrees")
    if not (math.isfinite(min_length) and min_length >= 0.0):
        raise BenchLineError("the minimum line length must be >= 0 m")
    if not (math.isfinite(simplify) and simplify >= 0.0):
        raise BenchLineError("the simplification tolerance must be >= 0 m")
    tri, slope, plan = _triangle_slopes(surface)
    face = slope >= face_angle
    zmean = surface.points[tri][:, :, 2].mean(axis=1)

    # Directed edges a -> b with their triangle on the left (CCW order).
    a = tri.reshape(-1)
    b = np.roll(tri, -1, axis=1).reshape(-1)
    owner = np.repeat(np.arange(len(tri), dtype=np.int64), 3)
    key = np.minimum(a, b) * (len(surface.points) + 1) + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    pair = np.flatnonzero(ks[1:] == ks[:-1])  # interior edges: both directions
    e1, e2 = order[pair], order[pair + 1]
    t1, t2 = owner[e1], owner[e2]
    mixed = face[t1] != face[t2]
    e1, e2, t1, t2 = e1[mixed], e2[mixed], t1[mixed], t2[mixed]
    # Keep the half-edge owned by the bench triangle: bench on the left.
    bench_first = ~face[t1]
    edge = np.where(bench_first, e1, e2)
    bench_t = np.where(bench_first, t1, t2)
    face_t = np.where(bench_first, t2, t1)
    is_crest = zmean[bench_t] > zmean[face_t]

    lines: list[BenchLine] = []
    dropped = 0
    for kind, sel in ((CREST, is_crest), (TOE, ~is_crest)):
        for nodes, closed in _chain(a[edge[sel]], b[edge[sel]]):
            if len(nodes) < 2:
                continue
            line = BenchLine(kind, surface.points[nodes].copy(), closed and len(nodes) >= 3)
            if line.length < min_length:
                dropped += 1
                continue
            if simplify > 0 and len(nodes) > 2:
                s = stringops.simplify(line.as_string(), simplify)
                line = BenchLine(kind, s.points, s.closed)
            lines.append(line)
    lines.sort(key=lambda ln: (ln.kind, -ln.mean_z, -ln.length))
    return Extraction(
        lines,
        int(face.sum()),
        int((~face).sum()),
        float(plan[face].sum()),
        dropped,
    )


@dataclass(frozen=True)
class DesignCheck:
    kind: str
    index: int  # position of the line in the extraction's list of this kind
    length: float  # plan, m
    samples: int
    mean: float  # m, plan distance to the nearest design line of this kind
    max: float
    within: float  # share of samples within the tolerance, 0..1


def check_against_design(
    extraction: Extraction,
    design: Sequence[String],
    kind_of: dict[str, str],
    tolerance: float,
    spacing: float,
) -> list[DesignCheck]:
    """Plan distance of each extracted line to the design lines of its kind.

    ``kind_of`` maps a design string layer to ``"crest"`` or ``"toe"``; design
    strings on other layers are ignored. A kind with no design line is not
    checked.
    """
    if not (math.isfinite(tolerance) and tolerance >= 0.0):
        raise BenchLineError("the tolerance must be >= 0 m")
    if not (math.isfinite(spacing) and spacing > 0.0):
        raise BenchLineError("the sample spacing must be > 0 m")
    bad = sorted({k for k in kind_of.values() if k not in (CREST, TOE)})
    if bad:
        raise BenchLineError(f"unknown line kind(s): {', '.join(bad)} (crest or toe)")
    rows: list[DesignCheck] = []
    for kind in (CREST, TOE):
        targets = [s for s in design if kind_of.get(s.layer) == kind and len(s.points) >= 2]
        if not targets:
            continue
        for i, line in enumerate(extraction.of(kind)):
            q = stringops.resample(String(line.points, line.closed, ""), spacing).points
            d = np.min(
                [stringops._point_to_polyline(q, t.points, t.closed) for t in targets], axis=0
            )
            rows.append(
                DesignCheck(
                    kind,
                    i,
                    line.length,
                    len(q),
                    float(d.mean()),
                    float(d.max()),
                    float((d <= tolerance).mean()),
                )
            )
    return rows


def report_lines(ex: Extraction) -> list[str]:
    out = [
        f"{ex.face_triangles} face triangles ({ex.face_plan_area:,.1f} m2 in plan), "
        f"{ex.bench_triangles} bench triangles; {len(ex.of(CREST))} crest and "
        f"{len(ex.of(TOE))} toe lines, {ex.dropped_short} short lines dropped",
        "kind   no  closed  vertices  length_m  mean_z  min_z  max_z",
    ]
    for kind in (CREST, TOE):
        for i, ln in enumerate(ex.of(kind)):
            z = ln.points[:, 2]
            out.append(
                f"{kind:<5} {i:>3}  {'yes' if ln.closed else 'no':<6} {len(ln.points):>8} "
                f"{ln.length:>9.2f} {ln.mean_z:>7.2f} {z.min():>6.2f} {z.max():>6.2f}"
            )
    return out


def check_report(rows: Sequence[DesignCheck], tolerance: float) -> list[str]:
    out = [f"kind   no  length_m  samples  mean_m  max_m  within_{tolerance:g}m"]
    for r in rows:
        out.append(
            f"{r.kind:<5} {r.index:>3} {r.length:>9.2f} {r.samples:>8} {r.mean:>7.3f} "
            f"{r.max:>6.3f} {100 * r.within:>9.1f}%"
        )
    return out
