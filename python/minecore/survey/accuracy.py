"""Positional accuracy of a survey product (drone photogrammetry, lidar, DSM)
at ground control / check points (catalogue OC12).

The reference file holds the surveyed coordinates of the check points (GNSS
or total station). They are compared with either

* the same points measured on the product (orthophoto / point cloud picks),
  matched by name: errors in Y (east), X (north) and Z; or
* a surface (DSM / DTM): the surface elevation at the point's Y, X minus its
  surveyed Z (vertical only). Points outside the surface are listed and left
  out.

Errors are product minus reference. Statistics follow the usual reporting
(FGDC NSSDA 1998, ASPRS positional accuracy standards):

* mean (systematic error / bias), standard deviation (n-1) and RMSE per axis;
* RMSE_r = sqrt(RMSE_x^2 + RMSE_y^2), RMSE_3D;
* NSSDA 95 % horizontal accuracy 1.7308 RMSE_r when RMSE_x = RMSE_y; when
  they differ and min/max >= 0.6, 2.4477 * (RMSE_x + RMSE_y) / 2 (NSSDA
  Appendix 3-A). Below 0.6 that approximation is not valid and none is given;
* NSSDA 95 % vertical accuracy 1.96 RMSE_z (normal errors, non-vegetated);
* blunder check: points whose error exceeds 3 x RMSE of that component.

The limits a product must meet (RMSE_r, RMSE_z) are the user's; none is built in.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from minecore._core import MineCoreError
from minecore.surfaces import Surface
from minecore.survey.fieldcodes import FieldPoint

Floats = npt.NDArray[np.float64]

NSSDA_H_EQUAL = 1.7308
NSSDA_H_UNEQUAL = 2.4477
NSSDA_V = 1.96
BLUNDER_FACTOR = 3.0


class AccuracyError(MineCoreError):
    """Invalid accuracy check input."""


@dataclass(frozen=True)
class PointError:
    name: str
    y: float
    x: float
    z: float  # reference coordinates
    dy: float  # NaN in surface mode
    dx: float
    dz: float
    blunder: bool = False

    @property
    def dh(self) -> float:
        return math.hypot(self.dy, self.dx)


@dataclass(frozen=True)
class AxisStats:
    mean: float
    std: float
    rmse: float
    max_abs: float


@dataclass(frozen=True)
class AccuracyReport:
    mode: str  # "points" or "surface"
    rows: list[PointError]
    missing: list[str]  # reference names with no measured point / off the surface
    extra: list[str]  # measured names not in the reference
    y: AxisStats | None
    x: AxisStats | None
    z: AxisStats
    rmse_r: float  # NaN in surface mode
    rmse_3d: float
    nssda_h: float  # NaN when not valid
    nssda_h_note: str
    nssda_v: float

    @property
    def n(self) -> int:
        return len(self.rows)


def _stats(e: Floats) -> AxisStats:
    return AxisStats(
        float(e.mean()),
        float(e.std(ddof=1)) if len(e) > 1 else math.nan,
        float(np.sqrt((e * e).mean())),
        float(np.abs(e).max()),
    )


def _nssda_h(rx: float, ry: float) -> tuple[float, str]:
    lo, hi = min(rx, ry), max(rx, ry)
    if hi == 0.0 or math.isclose(lo, hi, rel_tol=1e-6):
        return NSSDA_H_EQUAL * math.hypot(rx, ry), "1.7308 RMSE_r (RMSE_x = RMSE_y)"
    if lo / hi >= 0.6:
        return (
            NSSDA_H_UNEQUAL * 0.5 * (rx + ry),
            f"2.4477 (RMSE_x + RMSE_y)/2 (min/max = {lo / hi:.2f})",
        )
    return math.nan, f"not given: RMSE min/max = {lo / hi:.2f} < 0.6 (NSSDA approximation invalid)"


def _unique(points: Sequence[FieldPoint], what: str) -> dict[str, FieldPoint]:
    out: dict[str, FieldPoint] = {}
    for p in points:
        if not p.name:
            raise AccuracyError(f"{what}: every point needs a name (line {p.line})")
        if p.name in out:
            raise AccuracyError(f"{what}: point name {p.name!r} appears twice")
        out[p.name] = p
    return out


def check(
    reference: Sequence[FieldPoint],
    measured: Sequence[FieldPoint] | None = None,
    surface: Surface | None = None,
) -> AccuracyReport:
    """Errors of ``measured`` points (by name) or of ``surface`` at ``reference``."""
    if (measured is None) == (surface is None):
        raise AccuracyError("give either measured points or a surface")
    ref = _unique(reference, "reference")
    if not ref:
        raise AccuracyError("the reference file has no points")
    rows: list[PointError] = []
    missing: list[str] = []
    extra: list[str] = []
    if measured is not None:
        mea = _unique(measured, "measured")
        extra = sorted(set(mea) - set(ref))
        for name, r in ref.items():
            m = mea.get(name)
            if m is None:
                missing.append(name)
                continue
            rows.append(PointError(name, r.y, r.x, r.z, m.y - r.y, m.x - r.x, m.z - r.z))
    else:
        assert surface is not None
        names = list(ref)
        xy = np.array([[ref[n].y, ref[n].x] for n in names], np.float64)
        inside = surface.contains(xy)
        z, _ = surface.elevation(xy)
        for k, name in enumerate(names):
            r = ref[name]
            if not inside[k]:
                missing.append(name)
                continue
            rows.append(PointError(name, r.y, r.x, r.z, math.nan, math.nan, float(z[k]) - r.z))
    if len(rows) < 2:
        raise AccuracyError(f"{len(rows)} matched point(s): at least two are needed")

    dz = np.array([r.dz for r in rows])
    zs = _stats(dz)
    if measured is not None:
        dy = np.array([r.dy for r in rows])
        dx = np.array([r.dx for r in rows])
        ys, xs = _stats(dy), _stats(dx)
        rmse_r = math.hypot(xs.rmse, ys.rmse)
        rmse_3d = math.sqrt(rmse_r**2 + zs.rmse**2)
        nssda_h, note = _nssda_h(xs.rmse, ys.rmse)
        rows = [
            PointError(
                r.name,
                r.y,
                r.x,
                r.z,
                r.dy,
                r.dx,
                r.dz,
                abs(r.dy) > BLUNDER_FACTOR * ys.rmse
                or abs(r.dx) > BLUNDER_FACTOR * xs.rmse
                or abs(r.dz) > BLUNDER_FACTOR * zs.rmse,
            )
            for r in rows
        ]
        return AccuracyReport(
            "points",
            rows,
            missing,
            extra,
            ys,
            xs,
            zs,
            rmse_r,
            rmse_3d,
            nssda_h,
            note,
            NSSDA_V * zs.rmse,
        )
    rows = [
        PointError(r.name, r.y, r.x, r.z, r.dy, r.dx, r.dz, abs(r.dz) > BLUNDER_FACTOR * zs.rmse)
        for r in rows
    ]
    return AccuracyReport(
        "surface",
        rows,
        missing,
        extra,
        None,
        None,
        zs,
        math.nan,
        zs.rmse,
        math.nan,
        "vertical only (surface)",
        NSSDA_V * zs.rmse,
    )


def report_lines(
    rep: AccuracyReport, h_limit: float | None = None, v_limit: float | None = None
) -> list[str]:
    """Text report; ``h_limit`` / ``v_limit`` are the user's RMSE_r / RMSE_z limits (m)."""
    out = [f"{rep.n} check points ({rep.mode})"]
    if rep.missing:
        why = "no measured point" if rep.mode == "points" else "off the surface"
        out.append(f"left out ({why}): {', '.join(rep.missing)}")
    if rep.extra:
        out.append(f"measured but not in the reference: {', '.join(rep.extra)}")
    out.append("axis   mean_m    std_m   rmse_m   max_abs_m")
    for label, s in (("Y", rep.y), ("X", rep.x), ("Z", rep.z)):
        if s is not None:
            out.append(f"{label:<4} {s.mean:>8.4f} {s.std:>8.4f} {s.rmse:>8.4f} {s.max_abs:>10.4f}")
    if rep.mode == "points":
        out.append(f"RMSE_r {rep.rmse_r:.4f} m, RMSE_3D {rep.rmse_3d:.4f} m")
        if math.isnan(rep.nssda_h):
            out.append(f"NSSDA horizontal 95%: {rep.nssda_h_note}")
        else:
            out.append(f"NSSDA horizontal 95%: {rep.nssda_h:.4f} m [{rep.nssda_h_note}]")
    out.append(f"NSSDA vertical 95%: {rep.nssda_v:.4f} m (1.96 RMSE_z)")
    if h_limit is not None and rep.mode == "points":
        ok = rep.rmse_r <= h_limit
        out.append(f"RMSE_r {rep.rmse_r:.4f} <= {h_limit:g} m: {'PASS' if ok else 'FAIL'}")
    if v_limit is not None:
        ok = rep.z.rmse <= v_limit
        out.append(f"RMSE_z {rep.z.rmse:.4f} <= {v_limit:g} m: {'PASS' if ok else 'FAIL'}")
    blunders = [r.name for r in rep.rows if r.blunder]
    out.append(
        f"blunders (> 3 RMSE): {', '.join(blunders)}" if blunders else "no blunder (> 3 RMSE)"
    )
    return out


def table_rows(rep: AccuracyReport) -> list[list[str]]:
    rows = [["name", "Y", "X", "Z", "dY", "dX", "dZ", "dH", "blunder"]]
    for r in rep.rows:
        h = "" if math.isnan(r.dy) else f"{r.dh:.4f}"
        dy = "" if math.isnan(r.dy) else f"{r.dy:.4f}"
        dx = "" if math.isnan(r.dx) else f"{r.dx:.4f}"
        rows.append(
            [
                r.name,
                f"{r.y:.3f}",
                f"{r.x:.3f}",
                f"{r.z:.3f}",
                dy,
                dx,
                f"{r.dz:.4f}",
                h,
                "yes" if r.blunder else "",
            ]
        )
    return rows
