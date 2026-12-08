"""COGO, traverse and least-squares network adjustment: known answers (OC02, OC03)."""

from __future__ import annotations

import io
import math
import random
from pathlib import Path

import numpy as np
import pytest

from minecore.cli import main
from minecore.survey import network as nw

A, B, C = (1000.0, 1000.0), (1800.0, 1100.0), (1400.0, 1700.0)


def test_bearing_polar_intersection() -> None:
    t, d = nw.bearing_distance((0.0, 0.0), (100.0, 100.0))
    assert nw.from_rad(t, "gon") == pytest.approx(50.0)
    assert d == pytest.approx(100 * math.sqrt(2))
    p = nw.polar(A, nw.to_rad(150.0, "gon"), 200.0)  # SE
    assert p == pytest.approx((A[0] + 200 * math.sin(0.75 * math.pi), A[1] - 200 * math.sqrt(0.5)))
    q = (1350.0, 1420.0)
    ta, tb = nw.bearing_distance(A, q)[0], nw.bearing_distance(B, q)[0]
    assert nw.forward_intersection(A, ta, B, tb) == pytest.approx(q)


def test_resection_random() -> None:
    rng = random.Random(4)
    for _ in range(300):
        p = (rng.uniform(800, 2000), rng.uniform(800, 2000))
        zero = rng.uniform(0, 2 * math.pi)
        dirs = [(nw.bearing_distance(p, k)[0] - zero) % nw.TWO_PI for k in (A, B, C)]
        try:
            r = nw.resection([A, B, C], dirs)
        except nw.SurveyError:
            continue  # danger circle
        assert r == pytest.approx(p, abs=1e-5)


def _exact_traverse() -> tuple[list[nw.Point], list[float], list[float]]:
    pts = [A, (1200.0, 1150.0), (1450.0, 1120.0), (1650.0, 1300.0), B]
    back, fore = (900.0, 800.0), (2000.0, 1000.0)
    seq = [back, *pts, fore]
    angles = []
    for i in range(1, len(seq) - 1):
        t_back = nw.bearing_distance(seq[i], seq[i - 1])[0]
        t_fwd = nw.bearing_distance(seq[i], seq[i + 1])[0]
        angles.append((t_fwd - t_back) % nw.TWO_PI)
    dists = [nw.bearing_distance(pts[i], pts[i + 1])[1] for i in range(len(pts) - 1)]
    return seq, angles, dists


def test_traverse_misclosure_and_compass_rule() -> None:
    seq, angles, dists = _exact_traverse()
    names = ["A", "P1", "P2", "P3", "B"]
    r = nw.traverse(seq[0], seq[1], names, angles, dists, seq[-2], seq[-1])
    assert r.angular_misclosure == pytest.approx(0.0, abs=1e-12)
    assert r.linear_misclosure == pytest.approx(0.0, abs=1e-9)
    assert r.coords["P2"] == pytest.approx(seq[3])
    # 40 cc on one angle -> angular misclosure +40 cc
    bad = list(angles)
    bad[2] += nw.sigma_to_rad(40.0, "gon")
    r = nw.traverse(seq[0], seq[1], names, bad, dists, seq[-2], seq[-1])
    assert nw.sigma_from_rad(r.angular_misclosure, "gon") == pytest.approx(40.0)
    # +5 cm on every leg: misclosure = 5 cm x sum of the leg unit vectors; the
    # compass rule moves P1 back by the misclosure x (first leg / total length)
    longer = [d + 0.05 for d in dists]
    r = nw.traverse(seq[0], seq[1], names, angles, longer, seq[-2], seq[-1])
    units = [np.subtract(seq[i + 2], seq[i + 1]) / dists[i] for i in range(len(dists))]
    f = 0.05 * np.sum(units, axis=0)
    assert (r.dy, r.dx) == pytest.approx(tuple(f), abs=1e-9)
    p1 = np.add(seq[2], 0.05 * units[0]) - f * longer[0] / sum(longer)
    np.testing.assert_allclose(r.coords["P1"], p1, atol=1e-9)
    assert r.length == pytest.approx(sum(dists) + 0.2)


def _write(tmp: Path, text: str) -> Path:
    f = tmp / "ag.txt"
    f.write_text(text)
    return f


def test_perpendicular_distances_give_circular_ellipse(tmp_path: Path) -> None:
    # P fixed by two distances at right angles, sigma 1 cm each, no redundancy:
    # Qxx = sigma^2 I, so the standard ellipse is a circle of radius 1 cm.
    p = (1000.0, 1100.0)
    f = _write(
        tmp_path,
        "KNOWN K1 1000 1000\nKNOWN K2 1100 1100\nDIST K1 P 100 10\nDIST K2 P 100 10\n"
        "APPROX P 1000.3 1099.8\n",
    )
    r = nw.adjust(nw.read_network(f))
    assert r.coords["P"] == pytest.approx(p, abs=1e-6)
    assert r.redundancy == 0
    e = r.ellipses["P"]
    assert (e.a, e.b) == pytest.approx((0.01, 0.01), rel=1e-6)
    assert e.a95 == pytest.approx(0.01 * math.sqrt(-2 * math.log(0.05)), rel=1e-9)


def test_network_recovers_truth_and_finds_blunder(tmp_path: Path) -> None:
    truth = {"P1": (1300.0, 1250.0), "P2": (1550.0, 1400.0)}
    known = {"A": A, "B": B, "C": C}
    allp = {**known, **truth}
    lines = [f"KNOWN {k} {y} {x}" for k, (y, x) in known.items()]
    rng = random.Random(7)
    for s in ("A", "B", "C", "P1", "P2"):
        zero = rng.uniform(0, 2 * math.pi)
        for t in allp:
            if t == s:
                continue
            rd = (nw.bearing_distance(allp[s], allp[t])[0] - zero) % nw.TWO_PI
            lines.append(f"DIR {s} {t} {nw.from_rad(rd, 'gon'):.9f}")
            if s < t:
                lines.append(f"DIST {s} {t} {nw.bearing_distance(allp[s], allp[t])[1]:.6f}")
    f = _write(tmp_path, "\n".join(lines) + "\n")
    r = nw.adjust(nw.read_network(f))
    for p, xy in truth.items():
        assert r.coords[p] == pytest.approx(xy, abs=1e-5)
    assert r.sigma0 < 0.01  # exact data
    # 8 cm blunder in one distance: largest |w| is on it and it is flagged
    blunder = next(ln for ln in lines if ln.startswith("DIST P1 P2"))
    parts = blunder.split()
    parts[3] = f"{float(parts[3]) + 0.08:.6f}"
    f = _write(tmp_path, "\n".join(ln if ln != blunder else " ".join(parts) for ln in lines))
    r = nw.adjust(nw.read_network(f))
    worst = max(r.residuals, key=lambda x: abs(x.w))
    assert (worst.obs.station, worst.obs.target, worst.obs.kind) == ("P1", "P2", "dist")
    assert worst.flagged
    assert not r.global_ok
    out = io.StringIO()
    assert main(["survey", "adjust", str(f), "--csv", str(tmp_path / "o.csv")], out=out) == 0
    assert "suspect" in out.getvalue()
    assert (tmp_path / "o.csv").read_text().count("\n") == 6


def test_datum_defect_is_reported(tmp_path: Path) -> None:
    f = _write(
        tmp_path,
        "KNOWN A 0 0\nDIST A P 100\nDIST A Q 100\nDIST P Q 50\nDIST Q P 50\n"
        "APPROX P 0 100\nAPPROX Q 30 90\n",
    )
    with pytest.raises(nw.SurveyError, match="singular"):
        nw.adjust(nw.read_network(f))
