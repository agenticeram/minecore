"""Point clouds (OC11, OC14): LAS/LAZ round trip, chunked thinning, SMRF ground
filter on synthetic terrain with vehicles and trees, deviation and volumes."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

from minecore import pointcloud as pc
from minecore.cli import main
from minecore.project import Project
from minecore.strings import String, save_strings
from minecore.surfaces import Surface, save_surface

E0, N0 = 451_000.0, 4_420_000.0


def _terrain(n: int = 80_000, seed: int = 1) -> tuple[pc.PointCloud, np.ndarray]:
    """Tilted plane (slopes 0.05, 0.1) with eight 8 x 5 m vehicles and 20 trees."""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, 200, n), rng.uniform(0, 200, n)
    z = 800 + 0.05 * x + 0.1 * y + rng.normal(0, 0.02, n)
    ground = np.ones(n, bool)
    for cx, cy in rng.uniform(20, 180, (8, 2)):
        m = (np.abs(x - cx) < 4) & (np.abs(y - cy) < 2.5)
        z[m] += rng.uniform(1.0, 4.5, m.sum())
        ground[m] = False
    for cx, cy in rng.uniform(10, 190, (20, 2)):
        m = (np.hypot(x - cx, y - cy) < 2.5) & (rng.random(n) < 0.7)
        z[m] += rng.uniform(2.0, 10.0, m.sum())
        ground[m] = False
    xyz = np.column_stack([x + E0, y + N0, z])
    return pc.PointCloud(xyz, {"intensity": rng.integers(0, 900, n).astype(np.uint16)}), ground


def _plane(dz: float = 0.0) -> Surface:
    xx, yy = np.meshgrid([0.0, 200.0], [0.0, 200.0])
    z = 800 + 0.05 * xx + 0.1 * yy + dz
    return Surface(np.column_stack([xx.ravel() + E0, yy.ravel() + N0, z.ravel()]))


def test_smrf_separates_vehicles_and_trees() -> None:
    cloud, truth = _terrain()
    g = pc.classify_ground(cloud).ground
    assert (g & truth).sum() / truth.sum() > 0.99
    assert (~g & ~truth).sum() / (~truth).sum() > 0.97


def test_smrf_keeps_pit_benches_with_pit_slope() -> None:
    rng = np.random.default_rng(2)
    x, y = rng.uniform(0, 200, 60_000), rng.uniform(0, 100, 60_000)
    k = np.floor(x / 11.64)  # 10 m benches, 70 deg faces, 8 m berms
    z = -10 * k - np.clip((x - k * 11.64 - 8) / 3.64, 0, 1) * 10
    g = pc.classify_ground(
        pc.PointCloud(np.column_stack([x, y, z])), pc.GroundParameters(slope=0.6)
    ).ground
    assert g.mean() > 0.999


def test_las_laz_round_trip_and_chunked_thinning(tmp_path: Path) -> None:
    cloud, truth = _terrain(30_000)
    cloud = pc.set_ground(cloud, truth).with_attribute("dz", np.linspace(-1, 1, len(cloud)))
    for suffix in (".las", ".laz"):
        path = tmp_path / f"c{suffix}"
        pc.write_las(path, cloud, scale=0.001)
        back, info = pc.read_las(path)
        assert info.points_in_file == len(cloud)
        assert info.version == "1.2"
        assert np.abs(back.xyz - cloud.xyz).max() <= 0.0005 + 1e-9
        assert np.array_equal(back.attributes["classification"] == pc.GROUND, truth)
        assert np.allclose(back.attributes["dz"], cloud.attributes["dz"])
        # thinning while reading in chunks == thinning the whole file
        lo = back.xyz.min(axis=0)
        for mode in ("lowest", "highest", "centre"):
            chunked, _ = pc.read_las(path, thin_cell=2.0, thin_mode=mode, chunk=7_000)
            whole = pc.thin(back, 2.0, mode, origin=lo)
            assert len(chunked) == len(whole)
            assert np.allclose(np.sort(chunked.xyz[:, 2]), np.sort(whole.xyz[:, 2]))


def test_thin_crop_outliers() -> None:
    xx, yy = np.meshgrid(np.arange(10) + 0.25, np.arange(10) + 0.25)
    base = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(100)])
    cloud = pc.PointCloud(np.vstack([base, base + np.array([0.35, 0.35, 1.0])]))
    low = pc.thin(cloud, 1.0, "lowest", origin=np.zeros(3))
    assert len(low) == 100
    assert np.all(low.xyz[:, 2] == 0)
    assert np.all(pc.thin(cloud, 1.0, "highest", origin=np.zeros(3)).xyz[:, 2] == 1)
    centre = pc.thin(cloud, 1.0, "centre", origin=np.zeros(3))
    assert np.allclose(centre.xyz[:, :2] % 1, 0.6)  # (0.6, 0.6) is nearer (0.5, 0.5)
    ring = np.array([[0, 0], [5, 0], [5, 5], [0, 5]], float)
    hole = np.array([[1, 1], [2, 1], [2, 2], [1, 2]], float)
    assert len(pc.crop(cloud, [ring, hole])) == 2 * (25 - 1)
    assert len(pc.crop(cloud, zmax=0.5)) == 100
    noisy = pc.PointCloud(np.vstack([base, [[5.0, 5.0, 60.0]]]))
    bad = pc.outliers(noisy, 4, 3.0)
    assert bad[-1]
    assert bad.sum() == 1


def test_deviation_statistics_and_volumes() -> None:
    rng = np.random.default_rng(3)
    xy = rng.uniform(0, 200, (40_000, 2))
    z = 800 + 0.05 * xy[:, 0] + 0.1 * xy[:, 1]
    up = xy[:, 0] < 100  # west half 0.5 m above the design, east half 0.25 m below
    z = z + np.where(up, 0.5, -0.25)
    cloud = pc.PointCloud(np.column_stack([xy[:, 0] + E0, xy[:, 1] + N0, z]))
    d = pc.deviation(cloud, _plane(), tolerance=0.3, limits=[-0.3, 0.0, 0.3], cell=5.0)
    assert d.inside == len(cloud)
    assert d.outside == 0
    assert d.above_volume == pytest.approx(0.5 * 100 * 200, rel=1e-9)
    assert d.below_volume == pytest.approx(0.25 * 100 * 200, rel=1e-9)
    assert d.within == pytest.approx((~up).mean())
    assert [r.count for r in d.classes] == [0, int((~up).sum()), 0, int(up.sum())]
    assert d.grid is not None
    assert d.grid.values.shape == (40, 40)


def test_cloud_cli_workflow(tmp_path: Path) -> None:
    cloud, _ = _terrain(40_000)
    las = tmp_path / "drone.laz"
    pc.write_las(las, cloud)
    proj = tmp_path / "p.mcproj"
    with Project.create(proj, "p") as project:
        save_surface(project, "TASARIM", _plane(-0.5))
        ring = np.array([[E0 + 10, N0 + 10, 0], [E0 + 190, N0 + 10, 0], [E0 + 190, N0 + 190, 0],
                         [E0 + 10, N0 + 190, 0]])  # fmt: skip
        save_strings(project, "SINIR", [String(ring, True)])

    def run(*argv: str) -> str:
        out = io.StringIO()
        assert main(list(argv), out) == 0, out.getvalue()
        return out.getvalue()

    p = str(proj)
    assert "40,000 points" in run("cloud", "import", p, str(las), "--name", "D")
    run("cloud", "crop", p, "D", "--boundary", "SINIR", "--save", "K")
    run("cloud", "clean", p, "K", "--save", "T")
    assert "ground" in run("cloud", "ground", p, "T", "--save", "G")
    assert "triangles" in run("cloud", "surface", p, "G", "--cell", "2", "--save", "TOPO")
    text = run("cloud", "compare", p, "G", "TASARIM", "--cell", "5", "--tolerance", "0.1",
               "--asc", str(tmp_path / "d.asc"), "--save", "S")  # fmt: skip
    assert "dz mean +0.5" in text
    assert (tmp_path / "d.asc").read_text().startswith("ncols 36")
    run("cloud", "export", p, "S", str(tmp_path / "s.las"))
    back, _ = pc.read_las(tmp_path / "s.las")
    assert "dz" in back.attributes
    assert "classification" in back.attributes
    assert "S:" in run("cloud", "list", p)
