"""Block toppling by the Goodman-Bray limit-equilibrium method (catalogue JT21).

Rectangular blocks of width dx rest on a planar base dipping ``base`` degrees
out of the slope; block sides are perpendicular to the base. Blocks are
numbered from the toe (1) up. In the base frame (u along the base into the
slope, v normal to it) the slope surface height above the base is, along the
face, ``u tan(face - base)`` and, behind the crest, the upper slope line; a
block's height is the surface height at its centreline, and the contact on a
side reaches the top of the lower of the two neighbouring blocks.

Working from the top block down with P_N = 0, for each block (weight W,
height y, contact heights M upslope and L downslope, side friction phi_d,
base friction phi_b):

    toppling  P(n-1),t = [P_n (M - dx tan phi_d) + W/2 (y sin psi - dx cos psi)] / L
    sliding   P(n-1),s = P_n - W (cos psi tan phi_b - sin psi) / (1 - tan phi_b tan phi_d)

P(n-1) is the larger (or 0 if both are negative: the block stands alone). The
force left at the toe, P0 > 0, is the restraint the toe needs (kN/m); P0 <= 0
means the slope is stable. The factor of safety is the factor F on tan phi
(both contacts) that brings P0 to zero. A simplified Goodman-Bray geometry
(planar common base, rectangular blocks): see docs/KNOWN_LIMITATIONS.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


class TopplingError(ValueError):
    pass


@dataclass(frozen=True)
class Block:
    n: int
    height: float
    weight: float
    m: float  # upslope contact height
    l: float  # noqa: E741 - Goodman-Bray symbol: downslope contact height
    p_up: float  # P_n from the block above
    p_down: float  # P_(n-1) on the block below
    mode: str  # "stable", "topple", "slide"
    normal: float  # base normal force R
    shear: float  # base shear force S


@dataclass(frozen=True)
class Result:
    blocks: list[Block]
    toe_force: float  # P0, kN/m
    fs: float | None


def heights(  # noqa: PLR0913 - slope geometry
    *, height: float, face: float, upper: float, base: float, dx: float, count: int | None
) -> list[float]:
    if height <= 0 or dx <= 0:
        raise TopplingError("slope height and block width must be positive")
    if not 0 <= base < face <= 90 or not 0 <= upper < face:
        raise TopplingError("need 0 <= base dip < face angle, upper slope < face angle")
    if count is None and upper >= base:
        raise TopplingError("the base does not reach the upper slope: give the block count")
    p, f, s = (math.radians(a) for a in (base, face, upper))
    xc = height / math.tan(f)
    out = []
    n = 0
    while True:
        n += 1
        u = (n - 0.5) * dx
        t = u * math.tan(f - p)
        if u * math.cos(p) - t * math.sin(p) > xc:  # behind the crest
            t = (height - xc * math.tan(s) + u * (math.cos(p) * math.tan(s) - math.sin(p))) / (
                math.cos(p) + math.sin(p) * math.tan(s)
            )
        if (count is None and t <= 0) or (count is not None and n > count):
            break
        if t <= 0:
            raise TopplingError(f"block {n} has no height: fewer blocks or a steeper upper slope")
        out.append(t)
        if n > 10000:
            raise TopplingError("too many blocks")
    return out


def _solve(  # noqa: PLR0913, PLR0917 - one recursion over the block inputs
    ys: list[float], dx: float, gamma: float, base: float, tan_d: float, tan_b: float
) -> tuple[list[Block], float]:
    psi = math.radians(base)
    blocks: list[Block] = []
    p_up = 0.0
    nb = len(ys)
    for i in range(nb - 1, -1, -1):
        y = ys[i]
        w = gamma * dx * y
        m = min(y, ys[i + 1]) if i + 1 < nb else y
        l_ = min(y, ys[i - 1]) if i > 0 else y
        pt = (p_up * (m - dx * tan_d) + 0.5 * w * (y * math.sin(psi) - dx * math.cos(psi))) / l_
        ps = p_up - w * (math.cos(psi) * tan_b - math.sin(psi)) / (1 - tan_b * tan_d)
        if pt <= 0 and ps <= 0:
            p_down, mode = 0.0, "stable"
        elif pt >= ps:
            p_down, mode = pt, "topple"
        else:
            p_down, mode = ps, "slide"
        normal = w * math.cos(psi) + (p_up - p_down) * tan_d
        shear = w * math.sin(psi) + p_up - p_down
        blocks.append(Block(i + 1, y, w, m, l_, p_up, p_down, mode, normal, shear))
        p_up = p_down
    blocks.reverse()
    return blocks, p_up


def analyse(  # noqa: PLR0913 - Goodman-Bray inputs
    *,
    height: float,
    face: float,
    upper: float,
    base: float,
    dx: float,
    unit_weight: float,
    side_friction: float,
    base_friction: float,
    count: int | None = None,
) -> Result:
    ys = heights(height=height, face=face, upper=upper, base=base, dx=dx, count=count)
    td, tb = (math.tan(math.radians(a)) for a in (side_friction, base_friction))
    if tb * td >= 1:
        raise TopplingError("friction angles too high (tan phi_b tan phi_d >= 1)")
    blocks, p0 = _solve(ys, dx, unit_weight, base, td, tb)

    def toe(f: float) -> float:
        return _solve(ys, dx, unit_weight, base, td / f, tb / f)[1]

    fs: float | None = None
    lo, hi = max(0.05, 1.001 * math.sqrt(tb * td)), 20.0
    if toe(lo) <= 0 < toe(hi):
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if toe(mid) <= 0 else (lo, mid)
        fs = 0.5 * (lo + hi)
    return Result(blocks, p0, fs)


def report_lines(r: Result) -> list[str]:
    lines = [f"{'block':>5}{'height':>9}{'weight':>10}{'P_n':>10}{'P_n-1':>10}{'R':>10}{'S':>10}"
             "  mode"]  # fmt: skip
    for b in reversed(r.blocks):
        lines.append(f"{b.n:5d}{b.height:9.2f}{b.weight:10.1f}{b.p_up:10.1f}{b.p_down:10.1f}"
                     f"{b.normal:10.1f}{b.shear:10.1f}  {b.mode}")  # fmt: skip
    counts = {m: sum(b.mode == m for b in r.blocks) for m in ("stable", "topple", "slide")}
    lines.append(f"{len(r.blocks)} blocks: {counts['stable']} stable, {counts['topple']} toppling, "
                 f"{counts['slide']} sliding")  # fmt: skip
    if r.toe_force > 0:
        lines.append(f"toe force P0 {r.toe_force:,.1f} kN/m: UNSTABLE without toe restraint")
    else:
        lines.append("toe force P0 <= 0: stable")
    if r.fs is not None:
        lines.append(f"factor of safety on tan(phi) (P0 = 0): {r.fs:.3f}")
    return lines
