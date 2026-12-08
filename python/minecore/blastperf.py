"""Blast performance prediction: fragmentation, vibration, airblast, flyrock
(DP06-DP09). Every site constant, limit and safety factor is a user input.

Fragmentation (Kuz-Ram, Cunningham 1983, 1987, 2005)
    X50 (cm) = A * K^-0.8 * Q^(1/6) * (115 / RWS)^(19/20)
    with A the rock factor (given, or 0.06 (RMD + JF + RDI + HF)), K the
    powder factor (kg/m3), Q the charge per hole (kg) and RWS the explosive
    weight strength relative to ANFO (ANFO = 100). Uniformity
    n = (2.2 - 14 B/d) * sqrt((1 + S/B)/2) * (1 - W/B)
        * (|BCL - CCL| / L + 0.1)^0.1 * L/H
    (B burden, S spacing m, d hole diameter mm, W drilling deviation m,
    BCL/CCL bottom/column charge length, L total charge length, H bench
    height). Passing: Rosin-Rammler P(x) = 1 - exp(-ln2 (x/X50)^n), or
    Swebrec (Ouchterlony 2005) P(x) = 1 / (1 + (ln(xmax/x) / ln(xmax/X50))^b)
    with b = 2 ln2 ln(xmax/X50) n, which gives the Rosin-Rammler slope at X50.

Ground vibration
    Scaled distance SD = R / W^beta (beta 1/2 square-root, 1/3 cube-root),
    PPV = K SD^-alpha (mm/s). K and alpha from the user or fitted to
    monitoring records (log-log least squares; the upper prediction line at
    the user's confidence uses the residual standard deviation and Student
    t). Maximum charge per delay for a PPV limit at distance R:
    W = (R / (K / PPV)^(1/alpha))^(1/beta).

Airblast
    P (Pa) = K (R / W^(1/3))^-alpha, level dB(L) = 20 log10(P / 20 uPa).

Flyrock (Richards and Moore 2004)
    face burst  L = k^2/g (sqrt(m) / B)^2.6
    cratering   L = k^2/g (sqrt(m) / SH)^2.6
    rifling     L = k^2/g (sqrt(m) / SH)^2.6 sin(2 theta)
    m charge mass per metre (kg/m), B burden, SH stemming height (m), theta
    hole angle from horizontal, k the site constant. The clearance distance
    is the largest L times the user's safety factor.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import stats

from minecore._core import MineCoreError

Floats = npt.NDArray[np.float64]
LN2 = math.log(2.0)
G = 9.81
P_REF = 20e-6  # Pa


class BlastPerfError(MineCoreError):
    """Invalid blast prediction input."""


def _pos(**kw: float) -> None:
    for k, v in kw.items():
        if not (math.isfinite(v) and v > 0):
            raise BlastPerfError(f"{k} must be > 0")


# -- fragmentation ---------------------------------------------------------------------------


def rock_factor(rmd: float, jf: float, rdi: float, hf: float) -> float:
    """Cunningham (1987) rock factor A = 0.06 (RMD + JF + RDI + HF)."""
    return 0.06 * (rmd + jf + rdi + hf)


def x50_kuzram(a: float, powder_factor: float, charge_per_hole: float, rws: float = 100.0) -> float:
    """Mean fragment size X50 in cm."""
    _pos(a=a, powder_factor=powder_factor, charge_per_hole=charge_per_hole, rws=rws)
    return float(a * powder_factor**-0.8 * charge_per_hole ** (1 / 6) * (115.0 / rws) ** (19 / 20))


def uniformity(  # noqa: PLR0913, PLR0917 - the published terms
    burden: float,
    spacing: float,
    diameter_mm: float,
    deviation: float,
    bottom_charge: float,
    column_charge: float,
    bench_height: float,
) -> float:
    """Cunningham (1987) uniformity index n (charge lengths in m)."""
    _pos(burden=burden, spacing=spacing, diameter_mm=diameter_mm, bench_height=bench_height)
    length = bottom_charge + column_charge
    if length <= 0 or deviation < 0:
        raise BlastPerfError("charge length must be > 0 and deviation >= 0")
    n = (
        (2.2 - 14 * burden / diameter_mm)
        * math.sqrt((1 + spacing / burden) / 2)
        * (1 - deviation / burden)
        * (abs(bottom_charge - column_charge) / length + 0.1) ** 0.1
        * length
        / bench_height
    )
    if n <= 0:
        raise BlastPerfError(f"uniformity index {n:.2f} <= 0: burden too large for the diameter")
    return float(n)


def rosin_rammler(x: Floats, x50: float, n: float) -> Floats:
    return 1 - np.exp(-LN2 * (np.asarray(x, np.float64) / x50) ** n)


def swebrec_b(x50: float, xmax: float, n: float) -> float:
    if xmax <= x50:
        raise BlastPerfError("the largest block must exceed X50")
    return 2 * LN2 * math.log(xmax / x50) * n


def swebrec(x: Floats, x50: float, xmax: float, b: float) -> Floats:
    x = np.asarray(x, np.float64)
    out = np.ones_like(x)
    inside = x < xmax
    f = (np.log(xmax / x[inside]) / math.log(xmax / x50)) ** b
    out[inside] = 1 / (1 + f)
    return out


def size_at(p: float, x50: float, n: float) -> float:
    """Rosin-Rammler size passing fraction ``p`` (e.g. 0.8 -> X80)."""
    if not 0 < p < 1:
        raise BlastPerfError("the passing fraction must be between 0 and 1")
    return float(x50 * (math.log(1 / (1 - p)) / LN2) ** (1 / n))


# -- vibration and airblast ----------------------------------------------------------------


def scaled_distance(distance: Floats, charge: Floats, beta: float) -> Floats:
    return np.asarray(distance, np.float64) / np.asarray(charge, np.float64) ** beta


def ppv(distance: Floats, charge: Floats, k: float, alpha: float, beta: float) -> Floats:
    return k * scaled_distance(distance, charge, beta) ** -alpha


def max_charge(distance: float, ppv_limit: float, k: float, alpha: float, beta: float) -> float:
    _pos(distance=distance, ppv_limit=ppv_limit, k=k, alpha=alpha, beta=beta)
    sd = (k / ppv_limit) ** (1 / alpha)
    return float((distance / sd) ** (1 / beta))


@dataclass(frozen=True)
class SiteLaw:
    k: float
    alpha: float
    beta: float
    r2: float
    sigma: float  # residual standard deviation of log10(PPV)
    n: int
    confidence: float
    t: float  # Student t for the one-sided upper line

    @property
    def k_upper(self) -> float:
        """K of the upper line (same slope) at the fit confidence."""
        return self.k * 10 ** (self.t * self.sigma)


def fit_site_law(
    distance: Sequence[float] | Floats,
    charge: Sequence[float] | Floats,
    measured: Sequence[float] | Floats,
    *,
    beta: float,
    confidence: float,
) -> SiteLaw:
    """log10 PPV = log10 K - alpha log10 SD by least squares."""
    d, w, v = (np.asarray(a, np.float64) for a in (distance, charge, measured))
    if len(d) != len(w) or len(d) != len(v) or len(d) < 3:
        raise BlastPerfError("need at least three records with distance, charge and PPV")
    if (d <= 0).any() or (w <= 0).any() or (v <= 0).any():
        raise BlastPerfError("distances, charges and PPV must be > 0")
    if not 0.5 <= confidence < 1:
        raise BlastPerfError("confidence must be in [0.5, 1)")
    x = np.log10(scaled_distance(d, w, beta))
    y = np.log10(v)
    slope, intercept = np.polyfit(x, y, 1)
    res = y - (intercept + slope * x)
    dof = len(x) - 2
    sigma = float(math.sqrt((res**2).sum() / dof)) if dof > 0 else 0.0
    ss = ((y - y.mean()) ** 2).sum()
    r2 = float(1 - (res**2).sum() / ss) if ss > 0 else 1.0
    t = float(stats.t.ppf(confidence, dof)) if dof > 0 else math.inf
    return SiteLaw(float(10**intercept), float(-slope), beta, r2, sigma, len(x), confidence, t)


def airblast_pa(distance: Floats, charge: Floats, k: float, alpha: float) -> Floats:
    return k * scaled_distance(distance, charge, 1 / 3) ** -alpha


def to_db(pa: Floats) -> Floats:
    return 20 * np.log10(np.asarray(pa, np.float64) / P_REF)


# -- flyrock -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Flyrock:
    face_burst: float
    cratering: float
    rifling: float
    clearance: float  # max x safety factor


def flyrock(  # noqa: PLR0913 - the published terms
    *,
    k: float,
    charge_per_m: float,
    burden: float,
    stemming: float,
    hole_angle_deg: float,
    safety_factor: float,
) -> Flyrock:
    _pos(k=k, charge_per_m=charge_per_m, burden=burden, stemming=stemming,
         safety_factor=safety_factor)  # fmt: skip
    c = k * k / G
    face = c * (math.sqrt(charge_per_m) / burden) ** 2.6
    crater = c * (math.sqrt(charge_per_m) / stemming) ** 2.6
    rifle = crater * math.sin(math.radians(2 * hole_angle_deg))
    return Flyrock(face, crater, rifle, max(face, crater, rifle) * safety_factor)


def charge_per_metre(diameter_mm: float, density: float) -> float:
    """kg/m of a fully coupled column (density g/cm3)."""
    _pos(diameter_mm=diameter_mm, density=density)
    return math.pi / 4 * (diameter_mm / 1000) ** 2 * density * 1000
