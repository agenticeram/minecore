"""Pillar design for room-and-pillar and rib pillars (catalogue JT37).

Load (tributary area): sigma_p = sigma_v (w + wo)(l + lo) / (w l), with
sigma_v = unit weight x depth; rib pillars use (w + wo) / w. Rectangular
pillars use the effective width 4 A / C (Wagner 1974) for strength.

Strength formulas (all coefficients are user inputs):

* ``power``: sigma_s = K w^a / h^b (Hedley-Grant: a 0.5, b 0.75; Salamon-Munro
  style coal formulas use their own K, a, b);
* ``linear``: sigma_s = sigma_1 (A + B w / h) (Obert-Duvall A 0.778 B 0.222;
  Bieniawski A 0.64 B 0.36);
* ``lunder-pakalnis``: sigma_s = k UCS (C1 + C2 kappa), kappa = tan(acos(
  (1 - Cpav) / (1 + Cpav))), Cpav = 0.46 [log10(w/h + 0.75)]^(1.4 h / w)
  (Lunder and Pakalnis 1997: k 0.44, C1 0.68, C2 0.52).

FS = sigma_s / sigma_p. The acceptable FS is the engineer's choice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


class PillarError(ValueError):
    pass


@dataclass(frozen=True)
class Strength:
    method: str
    k: float  # K, sigma_1 or UCS (MPa)
    a: float = 0.0  # width exponent / A / C1
    b: float = 0.0  # height exponent / B / C2
    size: float = 1.0  # Lunder-Pakalnis size factor k

    def value(self, width: float, height: float) -> float:
        if width <= 0 or height <= 0:
            raise PillarError("pillar width and height must be positive")
        r = width / height
        if self.method == "power":
            return float(self.k * width**self.a / height**self.b)
        if self.method == "linear":
            return self.k * (self.a + self.b * r)
        if self.method == "lunder-pakalnis":
            cpav = 0.46 * math.log10(r + 0.75) ** (1.4 / r)
            kappa = math.tan(math.acos((1 - cpav) / (1 + cpav)))
            return self.size * self.k * (self.a + self.b * kappa)
        raise PillarError(f"unknown strength method {self.method}")


@dataclass(frozen=True)
class Layout:
    width: float  # pillar width w, m
    length: float | None  # pillar length l, m (None: rib pillar)
    room: float  # room / opening width wo, m
    crosscut: float  # crosscut width lo, m (square/rect pillars)
    height: float  # pillar height, m

    def area_ratio(self) -> float:
        """(tributary area) / (pillar area)."""
        if self.length is None:
            return (self.width + self.room) / self.width
        return (self.width + self.room) * (self.length + self.crosscut) / (self.width * self.length)

    def extraction(self) -> float:
        return 1.0 - 1.0 / self.area_ratio()

    def effective_width(self) -> float:
        if self.length is None:
            return self.width
        return 4 * self.width * self.length / (2 * (self.width + self.length))


@dataclass(frozen=True)
class Result:
    layout: Layout
    vertical: float  # MPa
    load: float  # MPa
    strength: float  # MPa
    fs: float
    extraction: float
    width_to_height: float


def analyse(layout: Layout, strength: Strength, *, unit_weight: float, depth: float) -> Result:
    """``unit_weight`` in MN/m3 (e.g. 0.027), ``depth`` in m."""
    if unit_weight <= 0 or depth <= 0:
        raise PillarError("unit weight and depth must be positive")
    sv = unit_weight * depth
    load = sv * layout.area_ratio()
    we = layout.effective_width()
    s = strength.value(we, layout.height)
    return Result(layout, sv, load, s, s / load, layout.extraction(), we / layout.height)


def width_for(target_fs: float, layout: Layout, strength: Strength, **kw: float) -> float:
    """Smallest pillar width (square if the layout is square) reaching ``target_fs``."""
    square = layout.length is not None and layout.length == layout.width

    def fs(w: float) -> float:
        lay = Layout(w, w if square else layout.length, layout.room, layout.crosscut,
                     layout.height)  # fmt: skip
        return analyse(lay, strength, **kw).fs

    lo, hi = 1e-3, 1.0
    while fs(hi) < target_fs:
        hi *= 2
        if hi > 1e5:
            raise PillarError("target FS not reachable with these inputs")
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if fs(mid) < target_fs else (lo, mid)
    return hi


def report_lines(r: Result) -> list[str]:
    lay = r.layout
    shape = "rib" if lay.length is None else f"{lay.width:g} x {lay.length:g} m"
    return [
        f"pillar {shape}, height {lay.height:g} m, rooms {lay.room:g} m"
        + ("" if lay.length is None else f", crosscuts {lay.crosscut:g} m"),
        f"extraction ratio {r.extraction:.1%}, effective w/h {r.width_to_height:.2f}",
        f"vertical stress {r.vertical:.2f} MPa, pillar load {r.load:.2f} MPa",
        f"pillar strength {r.strength:.2f} MPa, factor of safety {r.fs:.2f}",
    ]
