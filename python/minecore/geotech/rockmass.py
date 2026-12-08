"""Rock mass classification and strength (JT07, JT08, JT10).

RMR89 (Bieniawski 1989)
    Sum of the tabulated ratings for intact strength (UCS, MPa), RQD,
    discontinuity spacing, discontinuity condition (a 0-30 rating, or the
    five tabulated parameters) and groundwater, plus the user's orientation
    adjustment. Classes I (81-100) to V (< 21).

Q (Barton et al. 1974)
    Q = (RQD / Jn) (Jr / Ja) (Jw / SRF), RQD not below 10. Nine classes from
    exceptionally poor (< 0.01) to exceptionally good (> 400).

GSI
    from RMR89' (dry, no orientation adjustment): GSI = RMR89' - 5 (Hoek et
    al. 1995, valid for RMR89' > 23); from Q' = (RQD/Jn)(Jr/Ja):
    GSI = 9 ln Q' + 44; from the chart quantification of Hoek et al. (2013):
    GSI = 1.5 JCond89 + RQD / 2.

SMR (Romana 1985)
    SMR = RMRbasic + F1 F2 F3 + F4 with F1 = (1 - sin A)^2 (0.15 to 1), A the
    angle between joint and slope dip directions (toppling: joint + 180),
    F2 = tan^2(joint dip) (0.15 to 1; 1 for toppling), F3 from Romana's
    table, F4 by excavation method.

Hoek-Brown (2002 edition) and equivalent Mohr-Coulomb
    mb = mi exp((GSI - 100)/(28 - 14 D)), s = exp((GSI - 100)/(9 - 3 D)),
    a = 1/2 + (exp(-GSI/15) - exp(-20/3))/6; uniaxial strength
    sigma_c = sigma_ci s^a, tensile sigma_t = -s sigma_ci / mb, global
    strength sigma_cm and the fitted c', phi' over sigma_t < sigma_3 <
    sigma_3max, with sigma_3max from the slope or tunnel relations of Hoek
    et al. (2002) or given. Rock mass modulus (Hoek and Diederichs 2006):
    Erm = Ei (0.02 + (1 - D/2) / (1 + exp((60 + 15 D - GSI)/11))).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from minecore._core import MineCoreError


class RockMassError(MineCoreError):
    """Invalid classification or strength input."""


def _band(value: float, bands: list[tuple[float, float]], low: float) -> float:
    """Rating of the first band whose lower bound value reaches."""
    for lower, rating in bands:
        if value >= lower:
            return rating
    return low


def rating_ucs(ucs_mpa: float) -> float:
    return _band(ucs_mpa, [(250, 15), (100, 12), (50, 7), (25, 4), (5, 2), (1, 1)], 0)


def rating_rqd(rqd: float) -> float:
    if not 0 <= rqd <= 100:
        raise RockMassError("RQD must be 0-100 %")
    return _band(rqd, [(90, 20), (75, 17), (50, 13), (25, 8)], 3)


def rating_spacing(spacing_m: float) -> float:
    return _band(spacing_m, [(2.0, 20), (0.6, 15), (0.2, 10), (0.06, 8)], 5)


PERSISTENCE = [(20, 0), (10, 1), (3, 2), (1, 4)]  # m -> rating; < 1 m: 6
APERTURE = [(5, 0), (1, 1), (0.1, 4), (1e-9, 5)]  # mm; none: 6
ROUGHNESS = {"very-rough": 6, "rough": 5, "slightly-rough": 3, "smooth": 1, "slickensided": 0}
INFILLING = {"none": 6, "hard-lt5": 4, "hard-gt5": 2, "soft-lt5": 2, "soft-gt5": 0}
WEATHERING = {"unweathered": 6, "slightly": 5, "moderately": 3, "highly": 1, "decomposed": 0}
GROUNDWATER = {"dry": 15, "damp": 10, "wet": 7, "dripping": 4, "flowing": 0}


def rating_condition(
    persistence_m: float, aperture_mm: float, roughness: str, infilling: str, weathering: str
) -> float:
    try:
        return (
            next((r for lim, r in PERSISTENCE if persistence_m > lim), 6)
            + next((r for lim, r in APERTURE if aperture_mm > lim), 6)
            + ROUGHNESS[roughness]
            + INFILLING[infilling]
            + WEATHERING[weathering]
        )
    except KeyError as exc:
        raise RockMassError(f"unknown condition term {exc}") from None


@dataclass(frozen=True)
class RMR:
    ucs: float
    rqd: float
    spacing: float
    condition: float
    groundwater: float
    adjustment: float

    @property
    def basic(self) -> float:
        return self.ucs + self.rqd + self.spacing + self.condition + self.groundwater

    @property
    def total(self) -> float:
        return self.basic + self.adjustment

    @property
    def rock_class(self) -> str:
        return rmr_class(self.total)


def rmr_class(v: float) -> str:
    return _band_text(v, [(81, "I very good"), (61, "II good"), (41, "III fair"), (21, "IV poor")],
                      "V very poor")  # fmt: skip


def _band_text(v: float, bands: list[tuple[float, str]], low: str) -> str:
    for lower, text in bands:
        if v >= lower:
            return text
    return low


def rmr89(  # noqa: PLR0913 - one rating per parameter
    *,
    ucs_mpa: float,
    rqd: float,
    spacing_m: float,
    condition: float,
    groundwater: str,
    adjustment: float = 0.0,
) -> RMR:
    if not 0 <= condition <= 30:
        raise RockMassError("the condition rating must be 0-30")
    if groundwater not in GROUNDWATER:
        raise RockMassError(f"groundwater must be one of {', '.join(GROUNDWATER)}")
    if adjustment > 0:
        raise RockMassError("the orientation adjustment is 0 or negative")
    return RMR(rating_ucs(ucs_mpa), rating_rqd(rqd), rating_spacing(spacing_m), condition,
               GROUNDWATER[groundwater], adjustment)  # fmt: skip


Q_CLASSES = [
    (400, "exceptionally good"), (100, "extremely good"), (40, "very good"), (10, "good"),
    (4, "fair"), (1, "poor"), (0.1, "very poor"), (0.01, "extremely poor"),
]  # fmt: skip


def q_value(  # noqa: PLR0913, PLR0917 - the six Q parameters
    rqd: float, jn: float, jr: float, ja: float, jw: float, srf: float
) -> float:
    if min(jn, jr, ja, jw, srf) <= 0:
        raise RockMassError("Jn, Jr, Ja, Jw and SRF must be > 0")
    return max(rqd, 10.0) / jn * jr / ja * jw / srf


def q_class(q: float) -> str:
    return _band_text(q, Q_CLASSES, "exceptionally poor")


def gsi_from_rmr(rmr89_dry: float) -> float:
    if rmr89_dry <= 23:
        raise RockMassError("GSI = RMR89' - 5 is valid for RMR89' > 23 only")
    return rmr89_dry - 5


def gsi_from_q(rqd: float, jn: float, jr: float, ja: float) -> float:
    return 9 * math.log(max(rqd, 10.0) / jn * jr / ja) + 44


def gsi_from_jcond(jcond89: float, rqd: float) -> float:
    return 1.5 * jcond89 + rqd / 2


# -- SMR -----------------------------------------------------------------------------------

F4 = {"natural": 15, "presplit": 10, "smooth": 8, "normal": 0, "deficient": -8, "mechanical": 0}


@dataclass(frozen=True)
class SMR:
    rmr_basic: float
    f1: float
    f2: float
    f3: float
    f4: float

    @property
    def value(self) -> float:
        return self.rmr_basic + self.f1 * self.f2 * self.f3 + self.f4

    @property
    def rock_class(self) -> str:
        return rmr_class(self.value)


def smr(  # noqa: PLR0913 - Romana's inputs
    *,
    rmr_basic: float,
    joint_dip: float,
    joint_dipdir: float,
    slope_dip: float,
    slope_dipdir: float,
    mode: str,
    method: str,
) -> SMR:
    if mode not in ("planar", "toppling"):
        raise RockMassError("mode must be planar or toppling")
    if method not in F4:
        raise RockMassError(f"method must be one of {', '.join(F4)}")
    ref = joint_dipdir if mode == "planar" else joint_dipdir - 180
    a = abs((ref - slope_dipdir + 180) % 360 - 180)
    f1 = min(1.0, max(0.15, (1 - math.sin(math.radians(a))) ** 2))
    if mode == "planar":
        f2 = min(1.0, max(0.15, math.tan(math.radians(joint_dip)) ** 2))
        c = joint_dip - slope_dip
        f3 = 0.0 if c > 10 else -6.0 if c > 0 else -25.0 if c == 0 else -50.0 if c >= -10 else -60.0
    else:
        f2 = 1.0
        c = joint_dip + slope_dip
        f3 = 0.0 if c < 110 else -6.0 if c <= 120 else -25.0
    return SMR(rmr_basic, f1, f2, f3, float(F4[method]))


# -- Hoek-Brown --------------------------------------------------------------------------------


@dataclass(frozen=True)
class HoekBrown:
    sigma_ci: float  # MPa
    gsi: float
    mi: float
    d: float
    mb: float
    s: float
    a: float
    sigma_c: float  # rock mass uniaxial, MPa
    sigma_t: float  # tensile, MPa (negative)
    sigma_cm: float  # global rock mass strength, MPa
    sigma3_max: float
    cohesion: float  # MPa
    friction: float  # degrees
    modulus: float | None  # MPa

    def sigma1(self, sigma3: float) -> float:
        return float(sigma3 + self.sigma_ci * (self.mb * sigma3 / self.sigma_ci + self.s) ** self.a)


def hoek_brown(  # noqa: PLR0913 - the published inputs
    *,
    sigma_ci: float,
    gsi: float,
    mi: float,
    d: float,
    sigma3_max: float | None = None,
    application: str | None = None,
    unit_weight: float | None = None,
    depth: float | None = None,
    ei: float | None = None,
) -> HoekBrown:
    """``sigma3_max`` in MPa, or ``application`` slope/tunnel with unit weight
    (MN/m3) and slope height or tunnel depth (m)."""
    if sigma_ci <= 0 or mi <= 0 or not 0 <= gsi <= 100 or not 0 <= d <= 1:
        raise RockMassError("sigma_ci > 0, mi > 0, GSI 0-100 and D 0-1")
    mb = mi * math.exp((gsi - 100) / (28 - 14 * d))
    s = math.exp((gsi - 100) / (9 - 3 * d))
    a = 0.5 + (math.exp(-gsi / 15) - math.exp(-20 / 3)) / 6
    sigma_c = sigma_ci * s**a
    sigma_t = -s * sigma_ci / mb
    sigma_cm = sigma_ci * (
        (mb + 4 * s - a * (mb - 8 * s)) * (mb / 4 + s) ** (a - 1) / (2 * (1 + a) * (2 + a))
    )
    if sigma3_max is None:
        if application not in ("slope", "tunnel") or not unit_weight or not depth:
            raise RockMassError("give sigma3_max, or application slope/tunnel with unit weight "
                                "and height/depth")  # fmt: skip
        ratio = sigma_cm / (unit_weight * depth)
        k, e = (0.72, -0.91) if application == "slope" else (0.47, -0.94)
        sigma3_max = k * ratio**e * sigma_cm
    if sigma3_max <= 0:
        raise RockMassError("sigma3_max must be > 0")
    s3n = sigma3_max / sigma_ci
    base = (s + mb * s3n) ** (a - 1)
    num = 6 * a * mb * base
    den = 2 * (1 + a) * (2 + a)
    phi = math.degrees(math.asin(num / (den + num)))
    coh = (
        sigma_ci * ((1 + 2 * a) * s + (1 - a) * mb * s3n) * base
        / ((1 + a) * (2 + a) * math.sqrt(1 + num / ((1 + a) * (2 + a))))
    )  # fmt: skip
    modulus = None
    if ei is not None:
        modulus = ei * (0.02 + (1 - d / 2) / (1 + math.exp((60 + 15 * d - gsi) / 11)))
    return HoekBrown(sigma_ci, gsi, mi, d, mb, s, a, sigma_c, sigma_t, sigma_cm, sigma3_max, coh,
                     phi, modulus)  # fmt: skip
