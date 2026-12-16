"""Domain modelling by clustering (JK26)."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.cluster.vq import kmeans2
from scipy.stats import chi2_contingency, multivariate_normal

from minecore import cli
from minecore import cluster as cl
from minecore import geochem as gc


def _blobs(seed: int = 0, n: int = 60) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centres = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    truth = np.repeat([0, 1, 2], n)
    return centres[truth] + rng.normal(0, 0.5, (3 * n, 2)), truth


def _same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    pairs = {(int(x), int(y)) for x, y in zip(a, b, strict=True)}
    return len(pairs) == len(set(a.tolist())) == len(set(b.tolist()))


def test_kmeans_recovers_separated_groups() -> None:
    x, truth = _blobs()
    res = cl.kmeans(x, 3, restarts=5, seed=1)
    assert _same_partition(res.labels, truth)
    # centres are the group means; inertia is the within-group sum of squares
    for j in range(3):
        assert res.centres[j] == pytest.approx(x[res.labels == j].mean(axis=0))
    want = sum(((x[truth == g] - x[truth == g].mean(axis=0)) ** 2).sum() for g in range(3))
    assert res.inertia == pytest.approx(want)


def test_kmeans_agrees_with_scipy() -> None:
    x, _ = _blobs(3)
    ours = cl.kmeans(x, 3, restarts=5, seed=2)
    _, theirs = kmeans2(x, 3, seed=5, minit="++")
    assert _same_partition(ours.labels, theirs)


def test_repeatable_with_seed_and_sorted_by_size() -> None:
    x, _ = _blobs(4)
    x = np.vstack([x, x[:30] + 0.01])  # group 0 is now the largest
    a = cl.kmeans(x, 3, seed=7)
    b = cl.kmeans(x, 3, seed=7)
    assert np.array_equal(a.labels, b.labels)
    sizes = np.bincount(a.labels)
    assert list(sizes) == sorted(sizes, reverse=True)


def test_silhouette_hand_example() -> None:
    # 1-D points 0, 1 (cluster 0) and 10, 11 (cluster 1)
    x = np.array([[0.0], [1.0], [10.0], [11.0]])
    lab = np.array([0, 0, 1, 1])
    # point 0: a = 1, b = 10.5 -> 1 - 1/10.5; point 1: a = 1, b = 9.5
    want = ((1 - 1 / 10.5) + (1 - 1 / 9.5)) / 2
    assert cl.silhouette(x, lab) == pytest.approx(want)
    assert cl.silhouette(x, lab, chunk=1) == pytest.approx(want)


def test_scan_peaks_at_true_k() -> None:
    x, _ = _blobs(5)
    rows = cl.scan(x, range(2, 6), restarts=3, seed=0)
    best = max(rows, key=lambda r: r.silhouette)
    assert best.k == 3
    inertias = [r.inertia for r in rows]
    assert inertias == sorted(inertias, reverse=True)


def test_cli_cluster(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    rows = []
    for g, (cu, zn) in enumerate([(100.0, 10.0), (10.0, 100.0)]):
        for i in range(20):
            a = cu * math.exp(rng.normal(0, 0.1))
            b = zn * math.exp(rng.normal(0, 0.1))
            rows.append(f"S{g}{i};{a:.3f};{b:.3f};50")
    rows.append("X;;5;50")
    f = tmp_path / "s.csv"
    f.write_text("\n".join(["id;cu;zn;pb", *rows]), encoding="utf-8")
    out = io.StringIO()
    code = cli.main(["geochem-cluster", str(f), "--elements", "cu zn pb", "--k", "2",
                     "--k-range", "2 4", "--seed", "3", "--out", str(tmp_path / "c.csv"),
                     "--png", str(tmp_path / "k.png")], out=out)  # fmt: skip
    assert code == 0
    assert "clustered (every element > 0): 40" in out.getvalue()
    lines = (tmp_path / "c.csv").read_text().splitlines()
    first = {ln.split(",")[-1] for ln in lines[1:21]}
    second = {ln.split(",")[-1] for ln in lines[21:41]}
    assert len(first) == 1
    assert len(second) == 1
    assert first != second
    assert lines[-1].endswith(",")  # incomplete row: no cluster
    assert (tmp_path / "k.png").stat().st_size > 1000


def test_prepare_bases() -> None:
    x = np.exp(np.random.default_rng(1).normal(size=(10, 3)))
    t = gc.GeoTable(["a", "b", "c"], x, np.zeros(x.shape, bool), ["a", "b", "c"], [[]] * 10)
    p = cl.prepare(t, 0.5, "logstd")
    assert p.data.std(axis=0, ddof=1) == pytest.approx([1, 1, 1])
    assert cl.prepare(t, 0.5, "clr").data.sum(axis=1) == pytest.approx(np.zeros(10), abs=1e-12)


def test_ilr_basis_is_orthonormal_and_orthogonal_to_ones() -> None:
    v = cl.ilr_basis(5)
    assert v.T @ v == pytest.approx(np.eye(4))
    assert np.ones(5) @ v == pytest.approx(np.zeros(4), abs=1e-12)


def test_single_component_is_the_mle() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 3)) @ np.array([[1.0, 0.3, 0], [0, 2.0, 0.5], [0, 0, 0.7]])
    g = cl.gmm(x, 1, reg=0.0)
    assert g.means[0] == pytest.approx(x.mean(axis=0))
    assert g.covariances[0] == pytest.approx(np.cov(x.T, ddof=0))
    want = multivariate_normal(x.mean(axis=0), np.cov(x.T, ddof=0)).logpdf(x).sum()
    assert g.loglik == pytest.approx(want)
    assert g.bic == pytest.approx(-2 * want + 9 * math.log(200))  # 3 means + 6 covariances


def test_two_components_recovered_with_loglik_check() -> None:
    rng = np.random.default_rng(2)
    a = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], 300)
    b = rng.multivariate_normal([6, 1], [[0.5, 0.0], [0.0, 2.0]], 100)
    x = np.vstack([a, b])
    g = cl.gmm(x, 2, seed=0)
    assert g.converged
    assert g.weights == pytest.approx([0.75, 0.25], abs=0.02)
    assert g.means[0] == pytest.approx([0, 0], abs=0.2)
    assert g.means[1] == pytest.approx([6, 1], abs=0.3)
    # log-likelihood of the fitted parameters, computed independently
    dens = sum(g.weights[j] * multivariate_normal(g.means[j], g.covariances[j]).pdf(x)
               for j in range(2))  # fmt: skip
    assert g.loglik == pytest.approx(float(np.log(dens).sum()), rel=1e-6)
    assert g.resp.sum(axis=1) == pytest.approx(np.ones(400))
    rows = cl.bic_scan(x, range(1, 5), seed=0, restarts=3)
    assert min(rows, key=lambda r: r.bic).k == 2


def test_cli_gmm(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    rows = []
    for g, cu in enumerate([200.0, 5.0]):
        for i in range(25):
            rows.append(f"S{g}{i};{cu * math.exp(rng.normal(0, 0.15)):.3f};"
                        f"{50 * math.exp(rng.normal(0, 0.15)):.3f};{30 * math.exp(rng.normal(0, 0.15)):.3f}")  # fmt: skip  # noqa: E501
    f = tmp_path / "s.csv"
    f.write_text("\n".join(["id;cu;zn;pb", *rows]), encoding="utf-8")
    out = io.StringIO()
    code = cli.main(["geochem-cluster", str(f), "--elements", "cu zn pb", "--method", "gmm",
                     "--k", "2", "--k-range", "1 3", "--out", str(tmp_path / "g.csv"),
                     "--png", str(tmp_path / "g.png")], out=out)  # fmt: skip
    assert code == 0
    assert "<- lowest BIC" in out.getvalue()
    lines = (tmp_path / "g.csv").read_text().splitlines()
    assert lines[0] == "id,cu,zn,pb,cluster,probability,p1,p2"
    assert len({ln.split(",")[4] for ln in lines[1:26]}) == 1
    assert float(lines[1].split(",")[5]) > 0.99


def test_adjusted_rand_known_values() -> None:
    # identical partitions (labels renamed) -> 1
    assert cl.adjusted_rand(np.array([[5, 0], [0, 7]])) == pytest.approx(1.0)
    # hand example: Hubert-Arabie on the table [[2,1],[0,3]]
    # sum C(nij,2)=1+0+0+3=4, rows C(3,2)+C(3,2)=6, cols C(2,2)+C(4,2)=7, C(6,2)=15
    exp = 6 * 7 / 15
    assert cl.adjusted_rand(np.array([[2, 1], [0, 3]])) == pytest.approx((4 - exp) / (6.5 - exp))


def test_compare_mapping_cramers_v_and_chi2() -> None:
    clusters = ["1"] * 8 + ["2"] * 6 + ["3"] * 4
    liths = ["AND"] * 7 + ["DAC"] + ["DAC"] * 5 + ["AND"] + ["TUF"] * 4
    res = cl.compare([*clusters, "", "2"], [*liths, "AND", ""])
    assert res.skipped == 2
    assert res.clusters == ["1", "2", "3"]
    assert res.liths == ["AND", "DAC", "TUF"]
    assert res.mapping == {"1": "AND", "2": "DAC", "3": "TUF"}
    assert res.agreement == pytest.approx(16 / 18)
    t = np.array([[7, 1, 0], [1, 5, 0], [0, 0, 4]])
    chi2 = chi2_contingency(t, correction=False).statistic
    assert res.chi2 == pytest.approx(chi2)
    assert res.cramers_v == pytest.approx(math.sqrt(chi2 / (18 * 2)))


def test_cli_compare_with_lithology_file(tmp_path: Path) -> None:
    (tmp_path / "c.csv").write_text(
        "id,cu,cluster\n" + "\n".join(f"S{i},1,{1 + (i >= 5)}" for i in range(10)), encoding="utf-8"
    )
    (tmp_path / "l.csv").write_text(
        "ID;LITO\n" + "\n".join(f"S{9 - i};{'B' if i < 5 else 'A'}" for i in range(10)),
        encoding="utf-8",
    )
    out = io.StringIO()
    code = cli.main(["cluster-compare", str(tmp_path / "c.csv"), "--lith", "lito",
                     "--lith-file", str(tmp_path / "l.csv"), "--key", "id",
                     "--png", str(tmp_path / "x.png")], out=out)  # fmt: skip
    assert code == 0
    assert "adjusted Rand index: 1" in out.getvalue()
    assert "agreement with the majority lithology of each cluster: 100.0 %" in out.getvalue()


def test_compare_with_lithology_log_by_mid_depth(tmp_path: Path) -> None:
    (tmp_path / "c.csv").write_text(
        "KUYU_NO;BAŞLANGIÇ;BİTİŞ;cluster\nH1;0;2;1\nH1;2;4;1\nH1;4;6;2\nH2;0;2;2\nH3;0;1;1",
        encoding="utf-8",
    )
    (tmp_path / "l.csv").write_text(
        "KUYU_NO;BAŞLANGIÇ;BİTİŞ;LİTOLOJİ\nH1;0;3,5;AND\nH1;3,5;10;DAC\nH2;0;5;DAC",
        encoding="utf-8",
    )
    clusters, liths = cl.read_compare(tmp_path / "c.csv", "cluster", "LİTOLOJİ",
                                      tmp_path / "l.csv")  # fmt: skip
    # mid-depths 1, 3 -> AND; 5 -> DAC; H2 1 -> DAC; H3 not logged
    assert liths == ["AND", "AND", "DAC", "DAC", ""]
    res = cl.compare(clusters, liths)
    assert res.ari == pytest.approx(1.0)
    assert res.skipped == 1
