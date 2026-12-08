"""Bench, berm and overall slope angle design (catalogue JT23).

Section through a wall of ``n`` identical benches (height h, face angle a,
berm w) with optional ramps that replace a berm by a wider step:

    inter-ramp angle  IRA = atan(h / (h cot a + w))
    overall angle     OSA = atan(H / (n h cot a + (n - 1) w + sum(ramp - w)))

measured toe of the lowest bench to crest of the top bench. The inverse
problems (berm width for a target inter-ramp angle; face angle for a target
inter-ramp angle) are closed form. The modified Ritchie catch-berm width
(Call 1992, w = 0.2 h + 4.5 m) is reported for reference only; the minimum
berm the site accepts is a user input.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


class SlopeGeometryError(ValueError):
    pass


def _cot(deg: float) -> float:
    return 0.0 if deg >= 90 else 1.0 / math.tan(math.radians(deg))


@dataclass(frozen=True)
class WallDesign:
    bench_height: float
    face_angle: float
    berm: float
    benches: int
    ramps: tuple[float, ...]  # ramp widths, each replaces one berm
    inter_ramp: float
    overall: float
    height: float
    horizontal: float
    ritchie_berm: float

    def profile(self) -> list[tuple[float, float]]:
        """(horizontal distance from the toe, elevation above the toe) of every
        toe and crest, lowest bench first; ramps are placed on the lowest berms."""
        pts = [(0.0, 0.0)]
        x = 0.0
        run = self.bench_height * _cot(self.face_angle)
        for i in range(self.benches):
            x += run
            z = (i + 1) * self.bench_height
            pts.append((x, z))
            if i < self.benches - 1:
                x += self.ramps[i] if i < len(self.ramps) else self.berm
                pts.append((x, z))
        return pts


def design(  # noqa: PLR0913 - the wall design inputs
    *,
    bench_height: float,
    face_angle: float,
    berm: float,
    benches: int,
    ramps: Sequence[float] = (),
    min_berm: float | None = None,
) -> WallDesign:
    if bench_height <= 0 or benches < 1:
        raise SlopeGeometryError("bench height and bench count must be positive")
    if not 0 < face_angle <= 90:
        raise SlopeGeometryError("face angle must be in (0, 90] degrees")
    if berm < 0:
        raise SlopeGeometryError("berm width cannot be negative")
    if len(ramps) > benches - 1:
        raise SlopeGeometryError(f"at most {benches - 1} ramps fit between {benches} benches")
    if any(r < berm for r in ramps):
        raise SlopeGeometryError("a ramp must be at least as wide as the berm it replaces")
    if min_berm is not None and berm < min_berm:
        raise SlopeGeometryError(f"berm {berm:g} m is below the minimum {min_berm:g} m")
    run = bench_height * _cot(face_angle)
    ira = math.degrees(math.atan2(bench_height, run + berm))
    height = benches * bench_height
    horizontal = benches * run + (benches - 1) * berm + sum(r - berm for r in ramps)
    osa = math.degrees(math.atan2(height, horizontal))
    return WallDesign(bench_height, face_angle, berm, benches, tuple(ramps), ira, osa, height,
                      horizontal, 0.2 * bench_height + 4.5)  # fmt: skip


def berm_for(inter_ramp: float, bench_height: float, face_angle: float) -> float:
    if not 0 < inter_ramp <= face_angle:
        raise SlopeGeometryError("inter-ramp angle must be in (0, face angle]")
    return bench_height * (_cot(inter_ramp) - _cot(face_angle))


def face_for(inter_ramp: float, bench_height: float, berm: float) -> float:
    run = bench_height * _cot(inter_ramp) - berm
    if run < 0:
        raise SlopeGeometryError("berm alone is wider than the inter-ramp run")
    return math.degrees(math.atan2(bench_height, run))


def report_lines(d: WallDesign) -> list[str]:
    lines = [
        f"{d.benches} benches x {d.bench_height:g} m, face {d.face_angle:g} deg, berm "
        f"{d.berm:g} m" + (f", ramps {', '.join(f'{r:g}' for r in d.ramps)} m" if d.ramps else ""),
        f"inter-ramp angle {d.inter_ramp:.2f} deg",
        f"overall angle {d.overall:.2f} deg (height {d.height:g} m, horizontal "
        f"{d.horizontal:.2f} m, toe to crest)",
        f"modified Ritchie catch berm for {d.bench_height:g} m benches: {d.ritchie_berm:.1f} m "
        "(reference only)",
    ]
    return lines
