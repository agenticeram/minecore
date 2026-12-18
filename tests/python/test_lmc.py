"""Linear model of coregionalisation (JK28)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

from minecore import cli
from minecore.estimation import crossvg, lmc
from minecore.estimation.variogram import VariogramModel


def _cv_from_model(model: lmc.LMC, h: np.ndarray, pairs: np.ndarray) -> crossvg.CrossVariograms:
    lags = h[:, None] * np.array([0.0, 1.0, 0.0])[None, :]
    g = model.gamma(lags)
    sill = model.matrices.sum(axis=0)
    return crossvg.CrossVariograms(model.names, h, pairs, h, g, sill, 1000, 0)


def _true_model() -> lmc.LMC:
    s = (lmc.parse_structure("nugget"), lmc.parse_structure("spherical:50"),
         lmc.parse_structure("exponential:200"))  # fmt: skip
    b0 = np.array([[0.2, 0.05], [0.05, 0.1]])
    b1 = np.array([[1.0, 0.6], [0.6, 0.5]])
    b2 = np.array([[0.4, -0.1], [-0.1, 0.3]])
    return lmc.LMC(("au", "cu"), s, np.stack([b0, b1, b2]), 0.0, 0)


def test_recovers_a_known_model() -> None:
    true = _true_model()
    h = np.arange(10.0, 310.0, 15.0)
    cv = _cv_from_model(true, h, np.full(h.size, 100))
    fit = lmc.fit_lmc(cv, true.structures)
    assert fit.matrices == pytest.approx(true.matrices, abs=1e-6)
    assert fit.wsse < 1e-9
    # the direct model of each variable is the diagonal of the B_k
    m = fit.direct_model(0)
    assert m.nugget == pytest.approx(0.2, abs=1e-6)
    assert [s.sill for s in m.structures] == pytest.approx([1.0, 0.4], abs=1e-6)
    lags = h[:, None] * np.array([0.0, 1.0, 0.0])
    assert m.gamma(lags) == pytest.approx(cv.gamma[0, 0], abs=1e-6)


def test_matrices_stay_positive_semidefinite() -> None:
    # cross variogram larger than the direct ones allow: unconstrained LS is not PSD
    h = np.arange(1.0, 11.0)
    g = 1.0 - np.exp(-3 * h / 5.0)
    gamma = np.empty((2, 2, h.size))
    gamma[0, 0], gamma[1, 1], gamma[0, 1] = g, g, 1.5 * g
    gamma[1, 0] = gamma[0, 1]
    cv = crossvg.CrossVariograms(("a", "b"), h, np.full(h.size, 50), h, gamma,
                                 np.array([[1.0, 0.9], [0.9, 1.0]]), 100, 0)  # fmt: skip
    fit = lmc.fit_lmc(cv, [lmc.parse_structure("exponential:5")])
    b = fit.matrices[0]
    assert np.linalg.eigvalsh(b).min() >= -1e-12
    assert abs(b[0, 1]) <= np.sqrt(b[0, 0] * b[1, 1]) + 1e-12
    # the PSD projection of [[1, 1.5], [1.5, 1]] is the rank-one [[1.25, 1.25], [1.25, 1.25]]
    assert b == pytest.approx(np.full((2, 2), 1.25), abs=1e-6)


def test_parse_structure_and_anisotropy() -> None:
    s = lmc.parse_structure("Spherical:120/80/20", (45.0, 10.0, 0.0))
    assert s.ranges is not None
    assert (s.ranges.major, s.ranges.semi, s.ranges.minor, s.ranges.azimuth) == (
        120, 80, 20, 45)  # fmt: skip
    with pytest.raises(Exception, match="type:range"):
        lmc.parse_structure("spherical")
    with pytest.raises(Exception, match="structure type"):
        lmc.parse_structure("cubic:10")
    true = _true_model()
    cv = _cv_from_model(true, np.arange(10.0, 100.0, 10.0), np.full(9, 10))
    with pytest.raises(Exception, match="anisotropic"):
        lmc.fit_lmc(cv, [s])


def test_cli_variogram_lmc(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    n = 400
    y1 = np.convolve(rng.standard_normal(n + 9), np.ones(10) / np.sqrt(10), mode="valid")
    y2 = rng.standard_normal(n)
    au, cu = 2 + y1, 1 + 0.5 * y1 + 0.3 * y2
    rows = [f"{i};0;0;{a:.6f};{c:.6f}" for i, (a, c) in enumerate(zip(au, cu, strict=True))]
    f = tmp_path / "s.csv"
    f.write_text("\n".join(["x;y;z;au;cu", *rows]), encoding="utf-8")
    out = io.StringIO()
    code = cli.main(["variogram-lmc", str(f), "--grades", "au,cu", "--lag", "1", "--nlags", "15",
                     "--structure", "nugget", "--structure", "spherical:10",
                     "--json", str(tmp_path / "lmc.json"), "--png", str(tmp_path / "lmc.png")],
                    out=out)  # fmt: skip
    assert code == 0
    data = json.loads((tmp_path / "lmc.json").read_text(encoding="utf-8"))
    b1 = np.array(data["structures"][1]["matrix"])
    b0 = np.array(data["structures"][0]["matrix"])
    # y1 is a moving average of width 10 (triangular covariance = spherical-like, range 10)
    assert b1[0, 1] / np.sqrt(b1[0, 0] * b1[1, 1]) > 0.9
    assert b0[1, 1] == pytest.approx(0.09, rel=0.4)  # white-noise part of cu
    m = VariogramModel.from_json(
        json.loads((tmp_path / "lmc_cu.json").read_text(encoding="utf-8")))  # fmt: skip
    assert m.total_sill == pytest.approx(b0[1, 1] + b1[1, 1])
    assert (tmp_path / "lmc.png").stat().st_size > 1000
    assert "Goulard-Voltz" in out.getvalue()
