"""Traversing probe inclinometer reduction (catalogue JT46).

Readings are taken every ``interval`` metres in two passes (probe wheels in
the A0 and A180 grooves, then B0 and B180). With instrument constant K
(reading units per sin(tilt), from the probe certificate) the deviation of
one interval is

    dev = interval * (R0 - R180) / (2 K)          [m]

and the checksum R0 + R180 should stay near the probe bias; a large spread
flags a bad reading. Displacement of a survey is its deviation minus the
baseline deviation, summed from the bottom of the casing (assumed fixed)
upward; the A and B components are combined into a resultant with its
azimuth from the user's A0 groove azimuth.

CSV columns: date, depth, a0, a180, b0, b180 (depth to the probe, m).
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class InclinometerError(ValueError):
    pass


@dataclass(frozen=True)
class Survey:
    date: str
    depth: np.ndarray
    a0: np.ndarray
    a180: np.ndarray
    b0: np.ndarray
    b180: np.ndarray


@dataclass(frozen=True)
class Profile:
    date: str
    depth: np.ndarray  # top to bottom
    a: np.ndarray  # cumulative displacement, mm (positive toward A0)
    b: np.ndarray
    resultant: np.ndarray
    azimuth: np.ndarray  # degrees from north
    checksum_a: float  # standard deviation of A0 + A180
    checksum_b: float


def read_csv(path: str | Path) -> list[Survey]:
    rows: dict[str, list[tuple[float, ...]]] = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        sample = f.read(4096)
        f.seek(0)
        delim = ";" if sample.count(";") > sample.count(",") else ","
        reader = csv.DictReader(f, delimiter=delim)
        names = {n.strip().lower(): n for n in reader.fieldnames or []}
        need = ("date", "depth", "a0", "a180", "b0", "b180")
        missing = [n for n in need if n not in names]
        if missing:
            raise InclinometerError(f"missing columns: {', '.join(missing)}")
        for r in reader:
            d = r[names["date"]].strip()
            if d:
                rows.setdefault(d, []).append(tuple(float(r[names[k]]) for k in need[1:]))
    if not rows:
        raise InclinometerError("no readings")
    out = []
    for d in sorted(rows):
        a = np.array(sorted(rows[d]))
        out.append(Survey(d, a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4]))
    return out


def reduce(
    survey: Survey, baseline: Survey, *, interval: float, constant: float, a0_azimuth: float
) -> Profile:
    if interval <= 0 or constant <= 0:
        raise InclinometerError("interval and instrument constant must be positive")
    if len(survey.depth) != len(baseline.depth) or not np.allclose(survey.depth, baseline.depth):
        raise InclinometerError(f"{survey.date}: depths differ from the baseline survey")
    order = np.argsort(survey.depth)

    def dev(s: Survey, r0: np.ndarray, r180: np.ndarray) -> np.ndarray:
        return np.asarray(interval * (r0 - r180)[order] / (2.0 * constant) * 1000.0)

    da = dev(survey, survey.a0, survey.a180) - dev(baseline, baseline.a0, baseline.a180)
    db = dev(survey, survey.b0, survey.b180) - dev(baseline, baseline.b0, baseline.b180)
    # cumulative from the bottom (deepest reading fixed) upward
    a = np.cumsum(da[::-1])[::-1]
    b = np.cumsum(db[::-1])[::-1]
    res = np.hypot(a, b)
    az = (a0_azimuth + np.degrees(np.arctan2(b, a))) % 360.0
    return Profile(
        survey.date, survey.depth[order], a, b, res, az,
        float(np.std(survey.a0 + survey.a180)), float(np.std(survey.b0 + survey.b180)),
    )  # fmt: skip


def shear_zones(p: Profile, min_increment: float) -> list[tuple[float, float]]:
    """Reading depths whose interval moved by at least ``min_increment`` mm
    (user threshold): (reading depth, increment)."""
    inc = np.abs(np.diff(np.append(p.resultant, 0.0)))
    return [(float(p.depth[i]), float(inc[i])) for i in np.nonzero(inc >= min_increment)[0]]


def report_lines(profiles: Sequence[Profile], min_increment: float | None = None) -> list[str]:
    lines = []
    for p in profiles:
        lines.append(
            f"{p.date}: top displacement A {p.a[0]:.2f} mm, B {p.b[0]:.2f} mm, resultant "
            f"{p.resultant[0]:.2f} mm toward {p.azimuth[0]:.0f} deg; checksum sd A "
            f"{p.checksum_a:.1f}, B {p.checksum_b:.1f}"
        )
        if min_increment is not None:
            for depth, inc in shear_zones(p, min_increment):
                lines.append(f"    movement {inc:.2f} mm in the interval read at {depth:g} m")
    return lines


def write_csv(profiles: Sequence[Profile], path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "depth", "a_mm", "b_mm", "resultant_mm", "azimuth"])
        for p in profiles:
            for i, d in enumerate(p.depth):
                w.writerow([p.date, f"{d:g}", f"{p.a[i]:.3f}", f"{p.b[i]:.3f}",
                            f"{p.resultant[i]:.3f}", f"{p.azimuth[i]:.1f}"])  # fmt: skip


def plot(profiles: Sequence[Profile], path: str | Path) -> None:
    import matplotlib  # noqa: PLC0415 - heavy import

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure  # noqa: PLC0415

    fig = Figure(figsize=(10, 8))
    axes = [fig.add_subplot(1, 3, k) for k in (1, 2, 3)]
    for p in profiles:
        for ax, v in zip(axes, (p.a, p.b, p.resultant), strict=True):
            ax.plot(v, p.depth, label=p.date)
    for ax, t in zip(axes, ("A, mm", "B, mm", "resultant, mm"), strict=True):
        ax.set_xlabel(t)
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("depth, m")
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(str(path), dpi=110)
