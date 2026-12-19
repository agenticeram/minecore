"""Search passes with their own ellipsoid and orientation (catalogue JK29)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

from minecore.cli import main
from minecore.cli_modelling import _search_pass
from minecore.estimation.kriging import Method, Search, estimate
from minecore.estimation.variogram import Ellipsoid
from minecore.gui.app import SAMPLE_DIR


def test_second_pass_with_its_own_orientation() -> None:
    rng = np.random.default_rng(12)
    samples = rng.uniform(0, 300, (120, 3)) * np.array([1, 1, 0.1])
    values = rng.lognormal(0, 0.7, 120)
    targets = rng.uniform(0, 300, (200, 3)) * np.array([1, 1, 0.1])
    first = Search(Ellipsoid(40.0, 20.0, 10.0, 0.0, 0.0, 0.0), 3, 8)
    second = Search(Ellipsoid(150.0, 60.0, 30.0, 90.0, 0.0, 0.0), 2, 12, sectors=4,
                    max_per_sector=3)  # fmt: skip
    both = estimate(samples, values, targets, [first, second], Method.INVERSE_DISTANCE)
    a = estimate(samples, values, targets, first, Method.INVERSE_DISTANCE)
    b = estimate(samples, values, targets, second, Method.INVERSE_DISTANCE)
    want = np.where(np.isfinite(a.value), a.value, b.value)
    assert both.value == pytest.approx(want, nan_ok=True)
    assert both.pass_number is not None
    assert set(both.pass_number[np.isfinite(a.value)]) == {1}
    took_second = ~np.isfinite(a.value) & np.isfinite(b.value)
    assert took_second.any()
    assert set(both.pass_number[took_second]) == {2}
    assert both.unestimated == int((~np.isfinite(want)).sum())


def test_pass_specification() -> None:
    base = Search(Ellipsoid(50.0, 40.0, 10.0), 4, 16, 3, sectors=8, max_per_sector=2)
    s = _search_pass(base, ("ellipsoid", "80 120 20 45 10 5 2 10"))
    e = s.ellipsoid
    assert (e.major, e.semi, e.minor, e.azimuth, e.dip, e.rake) == (120, 80, 20, 45, 10, 5)
    assert (s.min_samples, s.max_samples) == (2, 10)
    assert (s.max_per_hole, s.sectors, s.max_per_sector) == (3, 8, 2)  # limits kept
    f = _search_pass(base, ("factor", "2:3"))
    assert (f.ellipsoid.major, f.min_samples) == (100.0, 3)
    with pytest.raises(Exception, match="MAJOR SEMI MINOR"):
        _search_pass(base, ("ellipsoid", "80 120 20"))


def test_cli_passes_keep_their_order(tmp_path: Path) -> None:
    from minecore.blockmodel import BlockModel  # noqa: PLC0415
    from minecore.project import Project  # noqa: PLC0415

    p = str(tmp_path / "p.mcproj")
    src = "assay_komp_2m/AU_PPM"
    for argv in (["project", "create", p, "--name", "p"],
                 ["drillholes", "import", p, str(SAMPLE_DIR)],
                 ["drillholes", "validate", p],
                 ["drillholes", "composite", p, "assay", "AU_PPM", "--length", "2"],
                 ["bm", "create", p, "BM", "--source", src, "--size", "20", "20",
                  "10"]):  # fmt: skip
        assert main(argv, io.StringIO()) == 0
    out = io.StringIO()
    code = main(["bm", "estimate", p, "BM", src, "au", "--method", "idw", "--radius", "40",
                 "--pass-ellipsoid", "150 100 30 60 0 0 2 12", "--pass", "3:1"], out)  # fmt: skip
    assert code == 0, out.getvalue()
    with Project.open(p) as project:
        info = BlockModel.open(project, "BM").attributes["au"]
    ranges = [q["ranges"] for q in info["passes"]]
    assert ranges == [[40.0, 40.0, 40.0], [150.0, 100.0, 30.0], [120.0, 120.0, 120.0]]
    assert info["passes"][1]["angles"] == [60.0, 0.0, 0.0]
