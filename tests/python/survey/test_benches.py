"""Bench crest/toe lines and as-built geometry: known answers (OC15)."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pytest

from minecore import strings, surfaces
from minecore.cli import main
from minecore.project import Project
from minecore.surfaces import Surface
from minecore.survey import benches as bn

H, ANGLE, BERM = 10.0, 70.0, 8.0
RUN = H / math.tan(math.radians(ANGLE))


def _staircase(n: int = 3) -> Surface:
    """Benches stepping down toward +x (east), 60 m along strike (north)."""
    xs, zs = [-20.0, 0.0], [100.0, 100.0]
    x, z = 0.0, 100.0
    for _ in range(n):
        x += RUN
        z -= H
        xs.append(x)
        zs.append(z)
        x += BERM
        xs.append(x)
        zs.append(z)
    xs[-1] += 12
    ys = np.arange(0.0, 60.01, 2.0)
    pts = [[xi, yi, zi] for xi, zi in zip(xs, zs, strict=True) for yi in ys]
    return Surface(np.array(pts))


def test_lines_and_geometry() -> None:
    s = _staircase()
    lines = bn.extract_lines(s, face_min_deg=45, cell=0.5, min_area=20, min_length=10)
    assert len(lines.crests) == 3
    assert len(lines.toes) == 3
    crest_x = sorted(float(np.median(c.points[:, 0])) for c in lines.crests)
    expected = [k * (RUN + BERM) for k in range(3)]
    np.testing.assert_allclose(crest_x, expected, atol=0.5)
    toe_z = sorted(float(np.median(t.points[:, 2])) for t in lines.toes)
    np.testing.assert_allclose(toe_z, [70, 80, 90], atol=0.6)
    prof = bn.measure(s, lines.crests, face_min_deg=45, spacing=5, reach=40)
    assert len(prof) >= 3 * 9
    ang = np.array([p.angle for p in prof])
    hgt = np.array([p.height for p in prof])
    np.testing.assert_allclose(np.median(ang), ANGLE, atol=1.0)
    np.testing.assert_allclose(np.median(hgt), H, atol=0.2)
    berms = np.array([p.berm for p in prof if math.isfinite(p.berm)])
    np.testing.assert_allclose(np.median(berms), BERM, atol=0.2)
    assert all(abs(p.azimuth - 90) < 2 for p in prof)
    d = bn.Design(70, 2, 10, 0.5, 7.5)
    stats = bn.summarise(prof, d)
    assert stats[0].passing == pytest.approx(1.0)
    assert stats[2].passing == pytest.approx(1.0)
    strict = bn.summarise(prof, bn.Design(75, 2, 10, 0.5, 9))
    assert strict[0].passing == 0.0
    assert strict[2].passing == 0.0
    assert "crest lines" in bn.report_lines(lines, prof, d)[1]


def test_flat_surface_refused() -> None:
    pts = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [10, 10, 0.1]], float)
    with pytest.raises(bn.BenchError, match="face angle"):
        bn.extract_lines(Surface(pts), face_min_deg=45, cell=1)


def test_cli_benches(tmp_path: Path) -> None:
    proj = tmp_path / "b.mcproj"
    with Project.create(proj, "b") as project:
        surfaces.save_surface(project, "asbuilt", _staircase())
    out = io.StringIO()
    rc = main(
        ["survey", "benches", str(proj), "asbuilt", "--face-min", "45", "--cell", "0.5",
         "--min-area", "20", "--min-length", "10", "--spacing", "10", "--reach", "40",
         "--design-angle", "70", "--angle-tol", "2", "--design-height", "10",
         "--height-tol", "0.5", "--min-berm", "7.5", "--save", "tepe_topuk",
         "--csv", str(tmp_path / "p.csv")],
        out=out,
    )  # fmt: skip
    text = out.getvalue()
    assert rc == 0, text
    assert "face angle, deg" in text
    assert ",100" in text.splitlines()[5]
    with Project.open(proj) as project:
        assert len(strings.load_strings(project, "tepe_topuk")) == 6
    assert (tmp_path / "p.csv").read_text().startswith("Y,X,Z")
