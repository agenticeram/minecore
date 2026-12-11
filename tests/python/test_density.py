"""Bulk density reduction, regression and block assignment (JK14)."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pytest

from minecore import cli
from minecore import density as dn
from minecore.blockmodel import BlockModel, Grid
from minecore.project import Project


def test_methods_match_hand_values(tmp_path: Path) -> None:
    f = tmp_path / "m.csv"
    f.write_text(
        "sample,method,mass_air,mass_water,mass_coated,mass_coated_water,mass_dry,length,diameter,lito\n"
        "A1,archimedes,265,165,,,260,,,OX\n"
        "W1,wax,200,,210,120,,,,OX\n"
        "C1,caliper,480,,,,,10,4.76,SUL\n"
        "B1,archimedes,100,99,,,,,,SUL\n",
        encoding="utf-8",
    )
    opt = dn.Options(water_density=1.0, wax_density=0.9, max_density=5.0, domain="lito")
    rows = {r.sample: r for r in dn.read_measurements(f, opt)}
    a = rows["A1"]
    assert a.wet == pytest.approx(2.65)
    assert a.dry == pytest.approx(2.60)
    assert a.moisture == pytest.approx(100 * 5 / 260)
    assert rows["W1"].value == pytest.approx(200 / (90 - 10 / 0.9))
    assert rows["C1"].value == pytest.approx(480 / (math.pi * 4.76**2 / 4 * 10))
    assert rows["B1"].status == "above range"  # 100 g/cm3 rejected by the user limit


def test_regression_recovers_coefficients() -> None:
    rng = np.random.default_rng(4)
    g = rng.uniform(0, 40, (30, 2))
    v = 2.5 + 0.03 * g[:, 0] - 0.01 * g[:, 1]
    reg = dn.regression(v, g, ["fe", "s"])
    assert reg is not None
    assert reg.coef == pytest.approx([2.5, 0.03, -0.01])
    assert reg.r2 == pytest.approx(1.0)


def test_assign_order_and_cli(tmp_path: Path) -> None:
    project = Project.create(tmp_path / "p.mcproj", "p")
    grid = Grid((0.0, 0.0, 0.0), (10.0, 10.0, 10.0), (4, 1, 1))
    model = BlockModel.create(project, "M", grid)
    cen = grid.centroids()
    model.set_attributes({"LITO": np.array([1.0, 1.0, 2.0, 9.0])}, {}, "lito")
    project.close()
    f = tmp_path / "d.csv"
    lines = ["sample,lito,x,y,z,density"]
    # Three OX samples at block 0's centroid: block 0 estimated, block 1 out of range -> mean.
    for i, d in enumerate((2.4, 2.4, 2.4)):
        lines.append(f"O{i},OX,{cen[0][0]},{cen[0][1]},{cen[0][2]},{d}")
    lines.append(f"O9,OX,{cen[0][0] + 1},{cen[0][1]},{cen[0][2]},3.0")
    lines.append("S1,SUL,,,,3.1")
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = io.StringIO()
    code = cli.main(["density-assign", str(tmp_path / "p.mcproj"), "M", str(f), "--method",
                     "direct", "--domain", "lito", "--block-domain", "LITO", "--domain-map",
                     "OX=1,SUL=2", "--default", "2.7", "--idw-radius", "8", "--name", "RHO"],
                    out)  # fmt: skip
    assert code == 0, out.getvalue()
    with Project.open(tmp_path / "p.mcproj") as p:
        m = BlockModel.open(p, "M")
        rho, src = m.values("RHO"), m.values("RHO_src")
    assert rho[0] == pytest.approx(2.4)  # exact hit on a sample
    assert rho[1] == pytest.approx(np.mean([2.4, 2.4, 2.4, 3.0]))  # OX mean
    assert rho[2] == pytest.approx(3.1)  # SUL mean (no coordinates)
    assert rho[3] == pytest.approx(2.7)  # unknown domain -> default
    assert list(src) == [1, 3, 3, 4]
