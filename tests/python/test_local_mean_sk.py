"""Simple kriging with a locally varying mean (catalogue JK29)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

from minecore.cli import main
from minecore.estimation.kriging import Method, Search, estimate
from minecore.estimation.variogram import (
    Ellipsoid,
    ModelType,
    Structure,
    VariogramModel,
)
from minecore.gui.app import SAMPLE_DIR

VG = VariogramModel(0.1, (Structure(ModelType.SPHERICAL, 0.9, Ellipsoid.isotropic(50.0)),))


def _data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(9)
    samples = rng.uniform(0, 200, (150, 3)) * np.array([1, 1, 0.2])
    values = rng.lognormal(0, 0.5, 150)
    targets = rng.uniform(0, 200, (40, 3)) * np.array([1, 1, 0.2])
    return samples, values, targets


def test_constant_local_mean_equals_simple_kriging() -> None:
    samples, values, targets = _data()
    search = Search(Ellipsoid.isotropic(80.0), 2, 16)
    sk = estimate(samples, values, targets, search, Method.SIMPLE_KRIGING, variogram=VG,
                  mean=1.3)  # fmt: skip
    lm = estimate(samples, values, targets, search, Method.SIMPLE_KRIGING, variogram=VG,
                  local_mean=(np.full(150, 1.3), np.full(40, 1.3)))  # fmt: skip
    assert lm.value == pytest.approx(sk.value, nan_ok=True)
    assert lm.variance == pytest.approx(sk.variance, nan_ok=True)


def test_trend_is_reproduced_and_residuals_are_kriged() -> None:
    samples, _, targets = _data()

    def trend(p: np.ndarray) -> np.ndarray:
        return np.asarray(2.0 + 0.01 * p[:, 0] - 0.005 * p[:, 1], dtype=float)

    resid = np.sin(samples[:, 0] / 30.0)
    values = trend(samples) + resid
    search = Search(Ellipsoid.isotropic(80.0), 2, 16)
    lm = estimate(samples, values, targets, search, Method.SIMPLE_KRIGING, variogram=VG,
                  local_mean=(trend(samples), trend(targets)))  # fmt: skip
    res_only = estimate(samples, resid, targets, search, Method.SIMPLE_KRIGING, variogram=VG,
                        mean=0.0)  # fmt: skip
    # estimate = local mean at the target + SK (mean 0) of the residuals
    assert lm.value == pytest.approx(trend(targets) + res_only.value, nan_ok=True)
    # zero residuals: the trend itself is returned
    flat = estimate(samples, trend(samples), targets, search, Method.SIMPLE_KRIGING,
                    variogram=VG, local_mean=(trend(samples), trend(targets)))  # fmt: skip
    ok = np.isfinite(flat.value)
    assert flat.value[ok] == pytest.approx(trend(targets)[ok])


def test_missing_local_means_and_wrong_method() -> None:
    samples, values, targets = _data()
    search = Search(Ellipsoid.isotropic(80.0), 1, 16)
    tm = np.full(40, 1.0)
    tm[:5] = np.nan
    res = estimate(samples, values, targets, search, Method.SIMPLE_KRIGING, variogram=VG,
                   local_mean=(np.full(150, 1.0), tm))  # fmt: skip
    assert np.isnan(res.value[:5]).all()
    assert res.unestimated >= 5
    with pytest.raises(Exception, match="only used by simple kriging"):
        estimate(samples, values, targets, search, Method.ORDINARY_KRIGING, variogram=VG,
                 local_mean=(np.full(150, 1.0), tm))  # fmt: skip


def _run(*argv: str) -> str:
    out = io.StringIO()
    assert main(list(argv), out) == 0, out.getvalue()
    return out.getvalue()


def test_cli_local_mean_matches_constant_mean(tmp_path: Path) -> None:
    from minecore.blockmodel import BlockModel  # noqa: PLC0415
    from minecore.project import Project  # noqa: PLC0415

    p = str(tmp_path / "m.mcproj")
    src = "assay_komp_2m/AU_PPM"
    _run("project", "create", p, "--name", "m")
    _run("drillholes", "import", p, str(SAMPLE_DIR))
    _run("drillholes", "validate", p)
    _run("drillholes", "composite", p, "assay", "AU_PPM", "--length", "2")
    _run("bm", "create", p, "BM", "--source", src, "--size", "20", "20", "10", "--padding", "40")
    _run("bm", "variogram", p, src, "--lag", "20", "--save", "vg")
    _run("bm", "calc", p, "BM", "m0", "0.5 + 0 * x", "--unit", "g/t")
    common = ["--method", "sk", "--variogram", "vg", "--radius", "120"]
    _run("bm", "estimate", p, "BM", src, "a_const", *common, "--mean", "0.5")
    _run("bm", "estimate", p, "BM", src, "a_local", *common, "--local-mean", "m0")
    with Project.open(p) as project:
        bm = BlockModel.open(project, "BM")
        a, b = bm.values("a_const"), bm.values("a_local")
        info = bm.attributes["a_local"]
    # samples inside the padded model all get the mean 0.5, so both runs agree
    assert np.isfinite(a).sum() > 0
    assert b == pytest.approx(a, nan_ok=True)
    assert info["local_mean"] == "m0"
