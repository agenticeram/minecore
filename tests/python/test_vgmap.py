"""Variogram map and direction search (JK28)."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pytest

from minecore import cli
from minecore.estimation import vgmap


def _field() -> tuple[np.ndarray, np.ndarray]:
    # grid 30 x 30 at 1 m; values change along north only: continuous east-west
    gx, gy = np.meshgrid(np.arange(30.0), np.arange(30.0))
    xyz = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    return xyz, np.sin(2 * math.pi * xyz[:, 1] / 12.0)


def test_map_values_by_hand() -> None:
    xyz, v = _field()
    m = vgmap.vgmap(xyz, v, 1.0, 3)
    n = m.ncells
    # along east (row = 0 offset): no change
    assert m.gamma[n, n + 2] == pytest.approx(0.0, abs=1e-12)
    # 1 m north: every column contributes the same 29 row-to-row differences
    col = np.sin(2 * math.pi * np.arange(30.0) / 12.0)
    expected = float(np.mean(0.5 * np.diff(col) ** 2))
    assert m.gamma[n + 1, n] == pytest.approx(expected, rel=1e-12)
    # close to the full-period value 0.5 (1 - cos d)
    assert expected == pytest.approx(0.5 * (1 - math.cos(2 * math.pi / 12)), rel=0.05)
    assert m.gamma == pytest.approx(m.gamma[::-1, ::-1], nan_ok=True)  # symmetric
    assert m.pairs[n, n] == 0


def test_direction_search_finds_east_west() -> None:
    xyz, v = _field()
    s = vgmap.direction_scan(xyz, v, 1.0, 3, step=15, tolerance_deg=10)
    assert s.best == pytest.approx(90.0)
    # least continuous: within one step of north (0 and 15 are both near-north)
    assert min(s.worst % 180, 180 - s.worst % 180) <= 15
    assert s.ratio > 10


def test_vertical_plane_and_thickness() -> None:
    pts = np.array([[0, 0, 0], [0, 5, 0], [0, 0, -5], [7, 0, 0.0]])
    v = np.array([0.0, 2.0, 4.0, 6.0])
    m = vgmap.vgmap(pts, v, 5.0, 1, vertical_azimuth=0.0, thickness=1.0)
    n = m.ncells
    # plane along north and up: pairs off by 7 m east are out
    assert m.gamma[n, n + 1] == pytest.approx(2.0)  # (0,0,0)-(0,5,0)
    assert m.gamma[n - 1, n] == pytest.approx(8.0)  # (0,0,0)-(0,0,-5), down = -1 row
    assert int(m.pairs.sum()) == 2 * 3  # three pairs inside the slab, each at +-h


def test_cli_variogram_map(tmp_path: Path) -> None:
    xyz, v = _field()
    lines = ["x,y,z,g"] + [
        f"{a:g},{b:g},{c:g},{d:.6f}" for (a, b, c), d in zip(xyz, v, strict=True)
    ]
    f = tmp_path / "s.csv"
    f.write_text("\n".join(lines), encoding="utf-8")
    out = io.StringIO()
    code = cli.main(["variogram-map", str(f), "--grade", "g", "--cell", "1", "--ncells", "5",
                     "--search-lag", "1", "--search-nlags", "3", "--tolerance", "10",
                     "--table", str(tmp_path / "m.csv"), "--png", str(tmp_path / "m.png")],
                    out=out)  # fmt: skip
    assert code == 0
    assert "greatest continuity: azimuth 90" in out.getvalue()
    assert (tmp_path / "m.png").stat().st_size > 1000
