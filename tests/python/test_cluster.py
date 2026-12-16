"""Domain modelling by clustering (JK26)."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.cluster.vq import kmeans2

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
