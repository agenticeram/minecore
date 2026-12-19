"""Quadrant / octant search (catalogue JK29)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

from minecore.cli import main
from minecore.estimation.kriging import Method, Search, estimate
from minecore.estimation.variogram import Ellipsoid
from minecore.gui.app import SAMPLE_DIR


def _reference_idw(  # noqa: PLR0917
    samples: np.ndarray,
    values: np.ndarray,
    target: np.ndarray,
    ell: Ellipsoid,
    max_samples: int,
    per_sector: int,
    sectors: int,
    power: float = 1.0,
) -> tuple[float, int]:
    """Independent selection: reduced distance, nearest first, per-sector cap."""
    axes = ell.axes()
    off = samples - target
    local = off @ axes.T
    r = np.sqrt((local[:, 0] / ell.major) ** 2 + (local[:, 1] / ell.semi) ** 2
                + (local[:, 2] / ell.minor) ** 2)  # fmt: skip
    code = (local[:, 0] >= 0).astype(int) + 2 * (local[:, 1] >= 0)
    if sectors == 8:
        code = code + 4 * (local[:, 2] >= 0)
    chosen: list[int] = []
    count = np.zeros(8, int)
    for i in np.argsort(r, kind="stable"):
        if r[i] > 1.0:
            break
        if per_sector and count[code[i]] >= per_sector:
            continue
        count[code[i]] += 1
        chosen.append(int(i))
        if len(chosen) == max_samples:
            break
    w = 1.0 / r[chosen] ** power  # IDW on the anisotropic (reduced) distance
    return float((w * values[chosen]).sum() / w.sum()), len(chosen)


@pytest.mark.parametrize("sectors", [4, 8])
def test_matches_an_independent_selection(sectors: int) -> None:
    rng = np.random.default_rng(4)
    # drilling clustered to the east of most targets
    samples = np.column_stack([rng.gamma(2.0, 15.0, 400) - 10, rng.uniform(-60, 60, 400),
                               rng.uniform(-20, 20, 400)])  # fmt: skip
    values = rng.lognormal(0, 1, 400)
    targets = rng.uniform(-30, 30, (25, 3))
    ell = Ellipsoid(80.0, 60.0, 30.0, 30.0, 10.0, 0.0)
    search = Search(ell, 1, 12, sectors=sectors, max_per_sector=2)
    res = estimate(samples, values, targets, search, Method.INVERSE_DISTANCE, power=1.0)
    for t in range(len(targets)):
        want, n = _reference_idw(samples, values, targets[t], ell, 12, 2, sectors)
        assert res.samples_used[t] == n
        assert res.value[t] == pytest.approx(want, rel=1e-10)


def test_min_sectors_leaves_one_sided_targets_unestimated() -> None:
    samples = np.array([[x, 1.0, 0.0] for x in range(1, 9)], dtype=float)
    values = np.arange(1.0, 9.0)
    targets = np.array([[0.0, 0.0, 0.0], [4.5, 0.0, 0.0]])
    ell = Ellipsoid.isotropic(20.0)
    plain = estimate(samples, values, targets, Search(ell, 1, 8), Method.NEAREST)
    assert np.isfinite(plain.value).all()
    quads = Search(ell, 1, 8, sectors=4, min_sectors=2)
    res = estimate(samples, values, targets, quads, Method.NEAREST)
    assert np.isnan(res.value[0])  # every sample east-north of the first target
    assert np.isfinite(res.value[1])  # samples on both sides of the second
    with pytest.raises(Exception, match="sectors"):
        Search(ell, 1, 8, sectors=6)
    # passes keep the sector rules
    assert quads.expanded(2.0).min_sectors == 2


def test_cli_estimate_with_octants(tmp_path: Path) -> None:
    p = str(tmp_path / "s.mcproj")
    for argv in (["project", "create", p, "--name", "s"],
                 ["drillholes", "import", p, str(SAMPLE_DIR)],
                 ["drillholes", "validate", p],
                 ["drillholes", "composite", p, "assay", "AU_PPM", "--length", "2"],
                 ["bm", "create", p, "BM", "--source", "assay_komp_2m/AU_PPM", "--size", "20",
                  "20", "10"]):  # fmt: skip
        assert main(argv, io.StringIO()) == 0
    out = io.StringIO()
    code = main(["bm", "estimate", p, "BM", "assay_komp_2m/AU_PPM", "au", "--method", "idw",
                 "--radius", "120", "--sectors", "8", "--per-sector", "2", "--min-sectors", "3"],
                out)  # fmt: skip
    assert code == 0, out.getvalue()
    assert "estimated" in out.getvalue()
