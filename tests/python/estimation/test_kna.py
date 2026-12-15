"""Kriging neighbourhood analysis (JK30): analytic cases and agreement with the engine."""

from __future__ import annotations

import io
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from minecore import cli
from minecore.estimation import kna
from minecore.estimation.kriging import Method, Search, _discretise, estimate
from minecore.estimation.variogram import Ellipsoid, ModelType, Structure, VariogramModel

POINT = np.zeros((1, 3))


def _vg(kind: ModelType, sill: float, rng: float, nugget: float = 0.0) -> VariogramModel:
    return VariogramModel(nugget, (Structure(kind, sill, Ellipsoid.isotropic(rng)),))


def test_symmetric_pair_gets_equal_weights() -> None:
    s = np.array([[-10.0, 0, 0], [10.0, 0, 0]])
    n = kna.krige(s, np.array([1.0, 3.0]), np.array([0, 1]), np.zeros(3),
                  _vg(ModelType.SPHERICAL, 1.0, 50.0), method=Method.ORDINARY_KRIGING,
                  offsets=POINT)  # fmt: skip
    assert n.weights == pytest.approx([0.5, 0.5])
    assert n.estimate == pytest.approx(2.0)


def test_pure_nugget_ordinary_kriging_analytic() -> None:
    # c = 0, C = s I: w = 1/n, mu = -s/n, KV = s + s/n, SoR = 0/(s/n) = 0
    sill, n = 2.0, 4
    s = np.array([[float(i * 10 + 5), 0, 0] for i in range(n)])
    vg = VariogramModel(sill, ())
    r = kna.krige(s, np.arange(n, dtype=float), np.arange(n), np.zeros(3), vg,
                  method=Method.ORDINARY_KRIGING, offsets=POINT)  # fmt: skip
    assert r.weights == pytest.approx(np.full(n, 1 / n))
    assert r.mu == pytest.approx(-sill / n)
    assert r.variance == pytest.approx(sill + sill / n)
    assert r.slope == pytest.approx(0.0)
    assert r.efficiency == pytest.approx(-1 / n)


def test_simple_kriging_beyond_range_gives_the_mean_all_weight() -> None:
    s = np.array([[50.0, 0, 0]])
    r = kna.krige(s, np.array([9.0]), np.array([0]), np.zeros(3),
                  _vg(ModelType.SPHERICAL, 1.0, 10.0), method=Method.SIMPLE_KRIGING,
                  offsets=POINT, mean=3.0)  # fmt: skip
    assert r.weights == pytest.approx([0.0])
    assert r.mean_weight == pytest.approx(1.0)
    assert r.estimate == pytest.approx(3.0)
    assert r.efficiency == pytest.approx(0.0)


def test_screened_sample_gets_a_negative_weight() -> None:
    # Gaussian model, collinear samples: the far one is screened by the near one.
    s = np.array([[2.0, 0, 0], [4.0, 0, 0], [-6.0, 0, 0]])
    r = kna.krige(s, np.ones(3), np.arange(3), np.zeros(3),
                  _vg(ModelType.GAUSSIAN, 1.0, 20.0), method=Method.ORDINARY_KRIGING,
                  offsets=POINT)  # fmt: skip
    assert r.weights[1] < 0
    assert r.negative_count >= 1
    assert r.negative_sum < 0 < r.negative_share
    assert r.weights.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("method", [Method.ORDINARY_KRIGING, Method.SIMPLE_KRIGING])
def test_matches_the_engine_block_kriging(method: Method) -> None:
    rng = np.random.default_rng(7)
    samples = rng.uniform(0, 200, (300, 3))
    values = rng.lognormal(0, 1, 300)
    vg = VariogramModel(
        0.2, (Structure(ModelType.SPHERICAL, 0.8, Ellipsoid(90, 60, 30, 40, 10, 0)),)
    )
    search = Search(Ellipsoid(80, 60, 40, 40, 10, 0), 4, 16)
    blocks = rng.uniform(50, 150, (12, 3))
    size, disc = (10.0, 10.0, 5.0), (3, 3, 2)
    mean = float(values.mean())
    eng = estimate(samples, values, blocks, search, method, variogram=vg,
                   block_size=size, discretisation=disc, mean=mean)  # fmt: skip
    res = kna.analyse(samples, values, blocks, vg, search.ellipsoid, max_samples=[16],
                      factors=[1.0], block_sizes=[size], min_samples=4,
                      discretisation=disc, method=method, mean=mean)  # fmt: skip
    assert eng.slope is not None
    assert eng.efficiency is not None
    for b, row in enumerate(res.rows):
        assert row.result is not None
        assert row.result.n == eng.samples_used[b]
        assert row.result.estimate == pytest.approx(eng.value[b], rel=1e-9)
        assert row.result.variance == pytest.approx(eng.variance[b], rel=1e-9)
        assert row.result.efficiency == pytest.approx(eng.efficiency[b], rel=1e-9)
        assert row.result.slope == pytest.approx(eng.slope[b], rel=1e-9)
    assert res.rows[0].result is not None
    cvv = kna.block_variance(vg, _discretise(size, disc))
    assert res.rows[0].result.block_variance == pytest.approx(cvv)


def test_more_samples_never_lower_ok_efficiency_and_targets() -> None:
    rng = np.random.default_rng(3)
    samples = rng.uniform(0, 100, (200, 3))
    values = rng.normal(5, 1, 200)
    vg = _vg(ModelType.SPHERICAL, 1.0, 60.0, nugget=0.1)
    res = kna.analyse(samples, values, np.array([[50.0, 50, 50], [40.0, 60, 45]]), vg,
                      Ellipsoid.isotropic(60.0), max_samples=[4, 8, 16, 32], factors=[1.0],
                      block_sizes=[(10.0, 10.0, 10.0)], min_samples=4,
                      target_ke=0.0, target_sor=0.0)  # fmt: skip
    ke = [s.ke_mean for s in res.summaries]
    # nested neighbourhoods: KV cannot increase when samples are added
    assert all(b >= a - 1e-12 for a, b in itertools.pairwise(ke))
    assert all(s.meets_targets for s in res.summaries)
    off = kna.analyse(samples, values, np.array([[50.0, 50, 50]]), vg, Ellipsoid.isotropic(60.0),
                      max_samples=[4], factors=[1.0], block_sizes=[(10.0, 10.0, 10.0)],
                      min_samples=4, target_ke=1.0)  # fmt: skip
    assert off.summaries[0].meets_targets is False


def test_max_per_hole_and_min_samples() -> None:
    s = np.array([[float(i), 0, 0] for i in range(6)])
    holes = np.array([0, 0, 0, 1, 1, 1])
    idx, _ = kna.select(s, np.zeros(3), Search(Ellipsoid.isotropic(100.0), 1, 4, 2), holes)
    assert idx.tolist() == [0, 1, 3, 4]
    res = kna.analyse(s, np.ones(6), np.array([[0.0, 0, 0]]), _vg(ModelType.SPHERICAL, 1, 50),
                      Ellipsoid.isotropic(2.5), max_samples=[6], factors=[1.0],
                      block_sizes=[(1.0, 1.0, 1.0)], min_samples=4)  # fmt: skip
    assert res.rows[0].result is None  # only 3 samples within 2.5 m
    assert res.summaries[0].estimated == 0


def test_cli_csv_end_to_end(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    pts = rng.uniform(0, 100, (150, 3))
    lines = ["BHID,X,Y,Z,AU"] + [
        f"H{i // 10},{p[0]:.3f},{p[1]:.3f},{p[2]:.3f},{v:.4f}"
        for i, (p, v) in enumerate(zip(pts, rng.lognormal(0, 0.5, 150), strict=True))
    ]
    f = tmp_path / "c.csv"
    f.write_text("\n".join(lines), encoding="utf-8")
    vg = tmp_path / "vg.json"
    vg.write_text(json.dumps(_vg(ModelType.SPHERICAL, 0.9, 70.0, 0.1).to_json()))
    blocks = tmp_path / "b.csv"
    blocks.write_text("x,y,z\n50,50,50\n30,70,40\n", encoding="utf-8")
    out = io.StringIO()
    code = cli.main([
        "kna", str(f), "--grade", "AU", "--hole", "BHID", "--variogram", str(vg),
        "--blocks", str(blocks), "--block", "60", "40", "55", "--max", "8", "16", "24",
        "--factor", "1", "1.5", "--size", "10", "10", "5", "--min", "4", "--per-hole", "3",
        "--target-sor", "0.8", "--table", str(tmp_path / "t.csv"),
        "--summary", str(tmp_path / "s.csv"), "--png", str(tmp_path / "k.png"),
        "--weights", str(tmp_path / "w.csv"), "--weights-for", "1", "16", "1",
    ], out=out)  # fmt: skip
    assert code == 0, out.getvalue()
    text = out.getvalue()
    assert "3 test blocks, 6 scenarios" in text
    assert (tmp_path / "t.csv").read_text().count("\n") == 1 + 3 * 6
    assert (tmp_path / "s.csv").read_text().count("\n") == 1 + 6
    assert (tmp_path / "k.png").stat().st_size > 1000
    w = (tmp_path / "w.csv").read_text().splitlines()
    assert len(w) == 1 + 16
    assert sum(float(r.split(",")[-1]) for r in w[1:]) == pytest.approx(1.0)
