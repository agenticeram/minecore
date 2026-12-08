"""Slope deformation monitoring (catalogue JT42-JT44).

* JT42 prism / GNSS displacements: each reading of a point is compared with its
  first (or a chosen baseline) reading; east, north and vertical change,
  horizontal and 3-D total, direction (azimuth, plunge) and velocity over a
  user window (vector change across the window / window length).
* JT43 inverse velocity (Fukuzono 1985): 1/v is fitted by least squares
  against time from a user onset; where 1/v falls, the zero crossing is the
  predicted failure time. Reported with the fit R2 and point count; it is a
  trend extrapolation, not a guarantee.
* JT44 trigger action response plan levels: velocity thresholds and their
  names are typed by the user; each point gets the highest level reached.

Input CSV columns: point, time (ISO 8601), east, north, elevation (metres).
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

DAY = 86400.0


class MonitoringError(ValueError):
    pass


@dataclass
class Series:
    point: str
    times: np.ndarray  # days since 1970-01-01 UTC
    xyz: np.ndarray  # (n, 3) east, north, elevation in metres


@dataclass(frozen=True)
class Movement:
    point: str
    times: np.ndarray
    d: np.ndarray  # (n, 3) change since baseline, mm
    horizontal: np.ndarray  # mm
    total: np.ndarray  # mm
    velocity: np.ndarray  # mm/day over the window, nan before one window has passed
    azimuth: float  # of the latest total vector, degrees from north
    plunge: float  # degrees, positive down


@dataclass(frozen=True)
class InverseVelocity:
    point: str
    slope: float  # (day/mm) per day
    intercept: float
    r2: float
    n: int
    failure: float | None  # days since epoch, None if 1/v is not falling


def _days(text: str) -> float:
    t = datetime.fromisoformat(text.strip())
    if t.tzinfo is None:
        t = t.replace(tzinfo=UTC)
    return t.timestamp() / DAY


def to_datetime(days: float) -> datetime:
    return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(days=days)


def read_csv(path: str | Path) -> dict[str, Series]:
    rows: dict[str, list[tuple[float, float, float, float]]] = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        sample = f.read(4096)
        f.seek(0)
        delim = ";" if sample.count(";") > sample.count(",") else ","
        reader = csv.DictReader(f, delimiter=delim)
        if reader.fieldnames is None:
            raise MonitoringError("empty file")
        names = {n.strip().lower(): n for n in reader.fieldnames}
        need = ("point", "time", "east", "north", "elevation")
        missing = [n for n in need if n not in names]
        if missing:
            raise MonitoringError(f"missing columns: {', '.join(missing)}")
        for r in reader:
            pid = r[names["point"]].strip()
            if not pid:
                continue
            rows.setdefault(pid, []).append(
                (
                    _days(r[names["time"]]),
                    float(r[names["east"]]),
                    float(r[names["north"]]),
                    float(r[names["elevation"]]),
                )
            )
    out = {}
    for pid, vals in rows.items():
        a = np.array(sorted(vals))
        out[pid] = Series(pid, a[:, 0], a[:, 1:])
    if not out:
        raise MonitoringError("no readings")
    return out


def movement(s: Series, window_days: float, baseline: float | None = None) -> Movement:
    if window_days <= 0:
        raise MonitoringError("velocity window must be positive")
    t = s.times
    if baseline is None:
        ref = s.xyz[0]
    else:
        ref = np.array([np.interp(baseline, t, s.xyz[:, k]) for k in range(3)])
    d = (s.xyz - ref) * 1000.0
    horiz = np.hypot(d[:, 0], d[:, 1])
    total = np.linalg.norm(d, axis=1)
    vel = np.full(len(t), np.nan)
    for i, ti in enumerate(t):
        t0 = ti - window_days
        if t0 < t[0] - 1e-9:
            continue
        back = np.array([np.interp(t0, t, d[:, k]) for k in range(3)])
        vel[i] = float(np.linalg.norm(d[i] - back)) / window_days
    last = d[-1]
    az = math.degrees(math.atan2(last[0], last[1])) % 360.0
    pl = math.degrees(math.atan2(-last[2], math.hypot(last[0], last[1]))) if total[-1] else 0.0
    return Movement(s.point, t, d, horiz, total, vel, az, pl)


def inverse_velocity(m: Movement, onset: float | None = None) -> InverseVelocity:
    ok = np.isfinite(m.velocity) & (m.velocity > 0)
    if onset is not None:
        ok &= m.times >= onset
    t, iv = m.times[ok], 1.0 / m.velocity[ok]
    if len(t) < 3:
        raise MonitoringError(f"{m.point}: need at least 3 velocities after the onset")
    a, b = np.polyfit(t, iv, 1)
    pred = a * t + b
    ss = float(np.sum((iv - iv.mean()) ** 2))
    r2 = 1.0 - float(np.sum((iv - pred) ** 2)) / ss if ss > 0 else 1.0
    # 1/v must fall by a visible amount over the fit, not by round-off
    falling = a < 0 and -a * float(t[-1] - t[0]) > 1e-6 * float(np.mean(iv))
    failure = float(-b / a) if falling else None
    return InverseVelocity(m.point, float(a), float(b), r2, len(t), failure)


def parse_levels(text: str) -> list[tuple[str, float]]:
    """``"Green:0,Yellow:5,Orange:10,Red:20"`` -> ascending (name, mm/day)."""
    levels = []
    for part in text.split(","):
        if not part.strip():
            continue
        name, _, value = part.rpartition(":")
        if not name.strip():
            raise MonitoringError(f"level '{part}' must be NAME:VELOCITY")
        levels.append((name.strip(), float(value)))
    if not levels:
        raise MonitoringError("no levels given")
    return sorted(levels, key=lambda lv: lv[1])


def level(velocity: float, levels: Sequence[tuple[str, float]]) -> str:
    name = "below all levels"
    for n, v in levels:
        if math.isfinite(velocity) and velocity >= v:
            name = n
    return name


def report_lines(
    moves: Sequence[Movement],
    levels: Sequence[tuple[str, float]] = (),
    fits: dict[str, InverseVelocity] | None = None,
) -> list[str]:
    lines = [
        f"{'point':<10}{'last reading':>18}{'dE':>9}{'dN':>9}{'dZ':>9}{'3D':>9}{'az':>6}"
        f"{'v mm/d':>9}  level"
    ]
    for m in moves:
        v = m.velocity[-1]
        when = to_datetime(float(m.times[-1])).strftime("%Y-%m-%d %H:%M")
        de, dn, dz = m.d[-1]
        lines.append(
            f"{m.point:<10}{when:>18}{de:9.1f}{dn:9.1f}{dz:9.1f}{m.total[-1]:9.1f}"
            f"{m.azimuth:6.0f}{v:9.2f}  {level(v, levels) if levels else '-'}"
        )
    for pid, f in (fits or {}).items():
        if f.failure is None:
            lines.append(f"{pid}: inverse velocity is not falling (slope {f.slope:.3g}), "
                         f"no failure time; R2 {f.r2:.2f}, {f.n} points")  # fmt: skip
        else:
            when = to_datetime(f.failure).strftime("%Y-%m-%d %H:%M UTC")
            lines.append(
                f"{pid}: inverse velocity reaches zero at {when} (R2 {f.r2:.2f}, {f.n} points)"
                " - trend extrapolation, confirm with other data"
            )
    return lines


def write_csv(moves: Sequence[Movement], path: str | Path,
              levels: Sequence[tuple[str, float]] = ()) -> None:  # fmt: skip
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["point", "time", "dE_mm", "dN_mm", "dZ_mm", "horizontal_mm", "total_mm",
                    "velocity_mm_day", "level"])  # fmt: skip
        for m in moves:
            for i, t in enumerate(m.times):
                v = m.velocity[i]
                w.writerow([m.point, to_datetime(float(t)).isoformat(),
                            *(f"{x:.2f}" for x in m.d[i]), f"{m.horizontal[i]:.2f}",
                            f"{m.total[i]:.2f}", "" if math.isnan(v) else f"{v:.3f}",
                            level(v, levels) if levels else ""])  # fmt: skip


def plot(moves: Sequence[Movement], path: str | Path,
         fits: dict[str, InverseVelocity] | None = None) -> None:  # fmt: skip
    import matplotlib  # noqa: PLC0415 - heavy import

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure  # noqa: PLC0415

    fig = Figure(figsize=(9, 10))
    ax1, ax2, ax3 = (fig.add_subplot(3, 1, k) for k in (1, 2, 3))
    for m in moves:
        days = m.times - m.times[0]
        ax1.plot(days, m.total, label=m.point)
        ax2.plot(days, m.velocity, label=m.point)
        ok = np.isfinite(m.velocity) & (m.velocity > 0)
        ax3.plot(days[ok], 1.0 / m.velocity[ok], "o", ms=3, label=m.point)
        f = (fits or {}).get(m.point)
        if f is not None:
            tt = np.array([m.times[ok][0], f.failure if f.failure else m.times[-1]])
            ax3.plot(tt - m.times[0], f.slope * tt + f.intercept, "--")
    ax1.set_ylabel("total displacement, mm")
    ax2.set_ylabel("velocity, mm/day")
    ax3.set_ylabel("1 / velocity, day/mm")
    ax3.set_xlabel("days since first reading")
    for ax in (ax1, ax2, ax3):
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(str(path), dpi=110)
