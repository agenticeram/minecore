"""Empirical Q-system design quantities (catalogue JT39, Barton et al. 1974;
Grimstad and Barton 1993). The excavation support ratio ESR is a user input.

* equivalent dimension  De = span / ESR
* maximum unsupported span  = 2 ESR Q^0.4
* rock bolt length  L = 2 + 0.15 B / ESR  (B: span for roof, height for walls)
* permanent roof support pressure  P = (2 / Jr) Q^(-1/3)  [kgf/cm2 ~ 0.098 MPa]
  (and P = 2 sqrt(Jn) Q^(-1/3) / (3 Jr) when fewer than three joint sets)
* wall Q: 5 Q for Q > 10, 2.5 Q for 0.1 < Q < 10, Q for Q < 0.1

The support category of the Grimstad-Barton chart (bolt spacing, shotcrete
thickness) is read from the chart by the engineer; it is not digitised here.
"""

from __future__ import annotations

from dataclasses import dataclass

KGF_CM2_MPA = 0.0980665


class QSupportError(ValueError):
    pass


@dataclass(frozen=True)
class QSupport:
    q: float
    esr: float
    span: float
    wall_height: float | None
    de: float
    max_unsupported: float
    roof_bolt: float
    wall_bolt: float | None
    wall_q: float
    roof_pressure_mpa: float
    wall_pressure_mpa: float


def wall_q(q: float) -> float:
    if q > 10:
        return 5 * q
    if q > 0.1:
        return 2.5 * q
    return q


def pressure(q: float, jr: float, jn: float | None = None) -> float:
    """Support pressure in MPa."""
    if q <= 0 or jr <= 0:
        raise QSupportError("Q and Jr must be positive")
    p = (2.0 / jr) * q ** (-1 / 3)
    if jn is not None and jn < 9:  # fewer than three joint sets
        p = 2.0 * jn**0.5 * q ** (-1 / 3) / (3.0 * jr)
    return float(p * KGF_CM2_MPA)


def design(  # noqa: PLR0913 - the Q-system inputs
    *, q: float, esr: float, span: float, jr: float, jn: float | None = None,
    wall_height: float | None = None,
) -> QSupport:  # fmt: skip
    if q <= 0 or esr <= 0 or span <= 0:
        raise QSupportError("Q, ESR and span must be positive")
    qw = wall_q(q)
    return QSupport(
        q=q, esr=esr, span=span, wall_height=wall_height, de=span / esr,
        max_unsupported=2 * esr * q**0.4, roof_bolt=2 + 0.15 * span / esr,
        wall_bolt=None if wall_height is None else 2 + 0.15 * wall_height / esr,
        wall_q=qw, roof_pressure_mpa=pressure(q, jr, jn), wall_pressure_mpa=pressure(qw, jr, jn),
    )  # fmt: skip


def report_lines(s: QSupport) -> list[str]:
    lines = [
        f"Q {s.q:g}, ESR {s.esr:g}, span {s.span:g} m: equivalent dimension De {s.de:.2f}",
        f"maximum unsupported span {s.max_unsupported:.2f} m"
        + (" (span exceeds it: support needed)" if s.span > s.max_unsupported else ""),
        f"roof bolt length {s.roof_bolt:.2f} m",
    ]
    if s.wall_bolt is not None:
        lines.append(f"wall bolt length {s.wall_bolt:.2f} m (wall Q {s.wall_q:g})")
    lines.append(f"roof support pressure {s.roof_pressure_mpa:.3f} MPa, wall "
                 f"{s.wall_pressure_mpa:.3f} MPa")  # fmt: skip
    lines.append("bolt spacing and shotcrete: read the Grimstad-Barton chart at De and Q")
    return lines
