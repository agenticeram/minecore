"""Coded field data, automatic drawing and stake-out: known answers (OC04, OC05)."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pytest

from minecore import strings, surfaces
from minecore.cli import main
from minecore.project import Project
from minecore.strings import String
from minecore.survey import fieldcodes as fc

CODES = """code;layer;kind;surface
SEV;SEV;line;breakline
BINA;BINA;closed;no
KOT;ZEMIN;point;yes
"""

POINTS = """name;Y;X;Z;code
1;0;0;100;SEV.1 B
2;0;10;105;SEV.2 B
3;10;0;101;SEV.1
4;10;10;106;SEV.2
5;20;0;102;SEV.1 S
6;20;10;107;SEV.2
7;50;50;90;BINA B
8;60;50;90;BINA
9;60;60;90;BINA K
10;5;5;103;KOT
11;15;5;104;KOT/XYZ
"""


def _files(tmp_path: Path) -> tuple[Path, Path]:
    c, p = tmp_path / "codes.csv", tmp_path / "pts.csv"
    c.write_text(CODES, encoding="utf-8")
    p.write_text(POINTS, encoding="utf-8")
    return c, p


def test_draw_interleaved_lines_closed_and_unknown(tmp_path: Path) -> None:
    c, p = _files(tmp_path)
    pts = fc.read_points(p)
    assert len(pts) == 11
    assert pts[0].code == "SEV.1 B"
    d = fc.draw(pts, fc.read_code_list(c))
    sev = d.strings["SEV"]
    assert len(sev) == 2
    lens = sorted(len(s.points) for s in sev)
    assert lens == [3, 3]
    first = next(s for s in sev if s.points[0, 2] == 100)
    np.testing.assert_allclose(first.points[:, 0], [0, 10, 20])  # Y east -> x
    (bina,) = d.strings["BINA"]
    assert bina.closed
    assert len(bina.points) == 3
    assert len(d.spot) == 2
    assert len(d.breaklines) == 2
    assert d.unknown == {"XYZ": 1}
    report = "\n".join(fc.drawing_report(pts, d))
    assert "UNKNOWN code 'XYZ'" in report
    assert "2 strings, 40.00 m" in report


def test_space_separated_and_gsi(tmp_path: Path) -> None:
    f = tmp_path / "p.txt"
    f.write_text("P1 100.5 200.25 10 SEV.3 B\nP2 101.5 201.25 11 SEV.3\n", encoding="utf-8")
    pts = fc.read_points(f)
    assert pts[1].code == "SEV.3"
    assert pts[0].y == 100.5
    assert pts[0].x == 200.25
    g = tmp_path / "p.gsi"
    g.write_text(
        "110001+0000P101 81..00+00012345 82..00+00067890 83..00+00001000 71....+0000KOT1\n"
        "*110002+000000000000P102 81..06+0000000000123456 82..06+0000000000654321 "
        "83..08+0000000000100000\n",
        encoding="ascii",
    )
    gp = fc.read_gsi(g)
    assert gp[0].name == "P101"
    assert gp[0].code == "KOT1"
    assert (gp[0].y, gp[0].x, gp[0].z) == pytest.approx((12.345, 67.890, 1.0))
    assert (gp[1].y, gp[1].x, gp[1].z) == pytest.approx((12.3456, 65.4321, 1.0))
    bad = tmp_path / "f.gsi"
    bad.write_text("110001+00000001 81..01+00012345 82..01+00067890\n", encoding="ascii")
    with pytest.raises(fc.FieldDataError, match="not metric"):
        fc.read_gsi(bad)


def test_stakeout_chainage_offsets_and_check() -> None:
    line = String(np.array([[0.0, 0.0, 100.0], [25.0, 0.0, 105.0]]), False, "TASARIM")
    pts = fc.stakeout_points([line], 10.0, offsets=(0.0, 2.0))
    assert [p.chainage for p in pts[::2]] == [0, 10, 20, 25]
    left = pts[3]  # chainage 10, offset +2: left of an eastward line is north
    assert (left.y, left.x, left.z) == pytest.approx((10.0, 2.0, 102.0))
    m = [
        fc.FieldPoint("a", 5.0, 1.5, 101.2, ""),
        fc.FieldPoint("b", 12.0, -0.02, 102.38, ""),
    ]
    rows = fc.check_stakeout([*m], [line], plan_tolerance=0.05, z_tolerance=0.05)
    assert rows[0].chainage == pytest.approx(5.0)
    assert rows[0].offset == pytest.approx(1.5)
    assert rows[0].dz == pytest.approx(0.2)
    assert not rows[0].ok
    assert rows[1].offset == pytest.approx(-0.02)
    assert rows[1].dz == pytest.approx(-0.02)
    assert rows[1].ok


def test_cli_field_surface_stakeout(tmp_path: Path) -> None:
    c, p = _files(tmp_path)
    proj = tmp_path / "f.mcproj"
    Project.create(proj, "f").close()
    out = io.StringIO()
    rc = main(
        ["survey", "field", str(proj), str(p), "--codes", str(c), "--set", "olcum",
         "--surface", "zemin", "--dxf", str(tmp_path / "o.dxf")],
        out=out,
    )  # fmt: skip
    assert rc == 0, out.getvalue()
    with Project.open(proj) as project:
        assert len(strings.load_strings(project, "olcum")) == 3
        s = surfaces.load_surface(project, "zemin")
        # Points 2-4-6 lie on breakline SEV.2 (z = 105..107 along Y); spot 10 inside.
        z, _ = s.elevation(np.array([[10.0, 10.0]]))
        assert z[0] == pytest.approx(106.0)
    out = io.StringIO()
    rc = main(
        ["survey", "stakeout", str(proj), "olcum", "--interval", "5",
         "--csv", str(tmp_path / "a.csv")],
        out=out,
    )  # fmt: skip
    assert rc == 0
    assert (tmp_path / "a.csv").read_text().startswith("name,Y,X,Z")
    m = tmp_path / "m.csv"
    m.write_text("o1,5,0.01,100.5\no2,5,0.3,100.5\n", encoding="utf-8")
    out = io.StringIO()
    rc = main(
        ["survey", "stake-check", str(proj), str(m), "olcum", "--plan-tol", "0.05",
         "--z-tol", "0.05"],
        out=out,
    )  # fmt: skip
    text = out.getvalue()
    assert rc == 0, text
    assert "2 points checked, 1 outside tolerance" in text, text
    assert math.isfinite(float(text.splitlines()[2].split(",")[7]))
