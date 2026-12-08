"""Plane failure of a rock slope by limit equilibrium (catalogue JT19).

Two-dimensional block on one plane daylighting in the face, with a vertical
tension crack in the horizontal upper surface (Hoek and Bray 1981; Wyllie and
Mah 2004, chapter 6). Forces per metre of slope run:

* weight W of the block (area x unit weight),
* uplift U on the sliding plane, triangular from the crack water depth zw to
  zero at the toe, and the horizontal water force V in the crack,
* horizontal seismic force alpha W acting out of the slope,
* a bolt or anchor force T, plunging theta below horizontal into the slope.

FS = resisting / driving along the plane with Mohr-Coulomb c, phi. Every
value (strengths, water, seismic coefficient, target FS) is a user input.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


class PlanarError(ValueError):
    pass


@dataclass(frozen=True)
class Geometry:
    height: float  # slope height H, m
    face: float  # face angle psi_f, degrees
    plane: float  # sliding plane dip psi_p, degrees
    crack_depth: float  # tension crack depth z, m (0: plane daylights in top)
    crack_distance: float  # crack behind the crest b, m
    area: float  # block area per metre, m2
    base_length: float  # sliding plane length A, m


@dataclass(frozen=True)
class Result:
    geometry: Geometry
    weight: float  # kN/m
    uplift: float  # U, kN/m
    crack_water: float  # V, kN/m
    resisting: float
    driving: float
    fs: float


def critical_crack(height: float, face: float, plane: float) -> float:
    """Dry critical tension crack depth (Hoek and Bray):
    z/H = 1 - sqrt(cot psi_f tan psi_p)."""
    f, p = math.radians(face), math.radians(plane)
    return height * (1.0 - math.sqrt(math.tan(p) / math.tan(f)))


def geometry(height: float, face: float, plane: float, crack_depth: float) -> Geometry:
    if height <= 0:
        raise PlanarError("slope height must be positive")
    if not 0 < plane < face <= 90:
        raise PlanarError("need 0 < plane dip < face angle <= 90 degrees")
    f, p = math.radians(face), math.radians(plane)
    cot_f = 0.0 if face == 90 else 1.0 / math.tan(f)
    z_max = height * (1.0 - cot_f * math.tan(p))
    if not 0 <= crack_depth <= z_max + 1e-9:
        raise PlanarError(
            f"crack depth must be 0..{z_max:.3f} m (crack in the upper surface, behind the crest)"
        )
    x_crack = (height - crack_depth) / math.tan(p)  # from the toe
    b = x_crack - height * cot_f
    # block polygon: toe, crest, crack top, crack bottom
    area = 0.5 * height**2 * ((1 - (crack_depth / height) ** 2) / math.tan(p) - cot_f)
    return Geometry(height, face, plane, crack_depth, b, area, (height - crack_depth) / math.sin(p))


def analyse(  # noqa: PLR0913 - the limit-equilibrium inputs of Hoek and Bray
    g: Geometry,
    *,
    unit_weight: float,
    cohesion: float,
    friction: float,
    water_depth: float = 0.0,
    water_unit_weight: float = 9.81,
    seismic: float = 0.0,
    bolt: float = 0.0,
    bolt_plunge: float = 0.0,
) -> Result:
    """Factor of safety. Units: kN, m, kPa (unit weights in kN/m3)."""
    if not 0 <= water_depth <= g.crack_depth + 1e-9:
        raise PlanarError("water depth in the crack must be 0..crack depth")
    if unit_weight <= 0:
        raise PlanarError("unit weight must be positive")
    p = math.radians(g.plane)
    w = g.area * unit_weight
    u = 0.5 * water_unit_weight * water_depth * g.base_length
    v = 0.5 * water_unit_weight * water_depth**2
    t = math.radians(bolt_plunge) + p
    normal = w * (math.cos(p) - seismic * math.sin(p)) - u - v * math.sin(p) + bolt * math.sin(t)
    resisting = cohesion * g.base_length + max(normal, 0.0) * math.tan(math.radians(friction))
    driving = w * (math.sin(p) + seismic * math.cos(p)) + v * math.cos(p) - bolt * math.cos(t)
    fs = math.inf if driving <= 0 else resisting / driving
    return Result(g, w, u, v, resisting, driving, fs)


def bolt_for(target_fs: float, g: Geometry, bolt_plunge: float, **kw: float) -> float:
    """Bolt force per metre (kN/m) that gives ``target_fs``; 0 if already met."""
    if target_fs <= 0:
        raise PlanarError("target FS must be positive")
    base = analyse(g, bolt_plunge=bolt_plunge, **kw)
    if base.fs >= target_fs:
        return 0.0
    t = math.radians(bolt_plunge + g.plane)
    gain = math.sin(t) * math.tan(math.radians(kw["friction"])) + target_fs * math.cos(t)
    if gain <= 0:
        raise PlanarError("a bolt at this plunge cannot raise the factor of safety")
    return (target_fs * base.driving - base.resisting) / gain


def report_lines(r: Result) -> list[str]:
    g = r.geometry
    return [
        f"slope H {g.height:g} m, face {g.face:g} deg, plane {g.plane:g} deg",
        f"tension crack depth {g.crack_depth:.2f} m, {g.crack_distance:.2f} m behind the crest",
        f"block area {g.area:.2f} m2/m, sliding plane length {g.base_length:.2f} m",
        f"weight {r.weight:,.1f} kN/m, uplift U {r.uplift:,.1f} kN/m, crack water V "
        f"{r.crack_water:,.1f} kN/m",
        f"resisting {r.resisting:,.1f} kN/m, driving {r.driving:,.1f} kN/m",
        f"factor of safety FS = {r.fs:.3f}",
    ]
