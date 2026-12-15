"""Kriging neighbourhood analysis (KNA), catalogue JK30.

For a few user-chosen test blocks, every combination of the scenario lists
(maximum samples, search ellipsoid factor, block size) is kriged and its
neighbourhood quality reported: kriging efficiency (KE), slope of regression
(SoR), kriging variance, Lagrange multiplier, the negative weights and, for
simple kriging, the weight given to the mean.

The kriging system is solved here with numpy, independently of the Rust
engine (:func:`minecore.estimation.kriging.estimate`), with the same
definitions so the two can be checked against each other:

* OK: ``[C 1; 1' 0] [w; mu] = [c; 1]``; ``KV = C_vv - w'c - mu``;
  ``SoR = w'c / (w'c - mu)``.
* SK: ``C w = c``; ``KV = C_vv - w'c``; SoR = 1; weight of the mean
  ``1 - sum(w)``.
* ``KE = (C_vv - KV) / C_vv`` with ``C_vv`` the mean point covariance over
  the block discretisation (the block variance).

Neighbour selection follows the engine: samples inside the (scaled) search
ellipsoid, nearest first by reduced distance, at most ``max_per_hole`` per
hole, at most ``max_samples``; fewer than ``min_samples`` leaves the block
unestimated. Target KE and SoR are optional user inputs; no default
thresholds are applied.
"""

from __future__ import annotations

import csv
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt

from minecore.estimation.kriging import Method, Search, _discretise
from minecore.estimation.variogram import Ellipsoid, EstimationError, VariogramModel

Floats = npt.NDArray[np.float64]
Size = tuple[float, float, float]


@dataclass(frozen=True)
class Scenario:
    max_samples: int
    factor: float
    """Search ellipsoid ranges times this factor."""
    block_size: Size


@dataclass(frozen=True)
class Neighbourhood:
    """Kriging of one block with one neighbourhood."""

    indices: npt.NDArray[np.int64]
    weights: Floats
    distances: Floats
    """Reduced (search-ellipsoid) distance of each sample, before the factor."""
    mu: float
    block_variance: float
    estimate: float
    variance: float
    efficiency: float
    slope: float
    mean_weight: float
    """Simple kriging: weight of the mean ``1 - sum(w)``; OK: 0."""

    @property
    def n(self) -> int:
        return len(self.indices)

    @property
    def negative_count(self) -> int:
        return int(np.count_nonzero(self.weights < 0))

    @property
    def negative_sum(self) -> float:
        return float(self.weights[self.weights < 0].sum())

    @property
    def negative_share(self) -> float:
        """Sum of |negative weights| over sum of |weights|, percent."""
        total = float(np.abs(self.weights).sum())
        return 100.0 * -self.negative_sum / total if total > 0 else math.nan


@dataclass(frozen=True)
class KnaRow:
    block: int
    centre: tuple[float, float, float]
    scenario: Scenario
    result: Neighbourhood | None
    """None: fewer than the minimum number of samples in the search."""


@dataclass(frozen=True)
class ScenarioSummary:
    scenario: Scenario
    blocks: int
    estimated: int
    mean_samples: float
    ke_mean: float
    ke_median: float
    ke_min: float
    sor_mean: float
    sor_median: float
    sor_min: float
    negative_share_mean: float
    negative_blocks: int
    meets_targets: bool | None
    """None when no target was given."""


@dataclass(frozen=True)
class KnaResult:
    method: Method
    rows: list[KnaRow]
    summaries: list[ScenarioSummary]
    target_ke: float | None
    target_sor: float | None
    samples: Floats = field(default_factory=lambda: np.zeros((0, 3)))
    """Usable samples (rows with finite coordinates and value)."""
    values: Floats = field(default_factory=lambda: np.zeros(0))
    source_rows: npt.NDArray[np.int64] = field(default_factory=lambda: np.zeros(0, np.int64))
    """Input row of each usable sample (0-based)."""
    notes: list[str] = field(default_factory=list)


def _cov_matrix(variogram: VariogramModel, a: Floats, b: Floats) -> Floats:
    return variogram.covariance(a[:, None, :] - b[None, :, :])


def block_variance(variogram: VariogramModel, offsets: Floats) -> float:
    """Mean point covariance over all pairs of discretisation points."""
    return float(_cov_matrix(variogram, offsets, offsets).mean())


def select(
    samples: Floats,
    centre: Floats,
    search: Search,
    holes: npt.NDArray[np.int64] | None = None,
) -> tuple[npt.NDArray[np.int64], Floats]:
    """Sample indices inside ``search`` around ``centre``, nearest first."""
    ell = search.ellipsoid
    reduced = ell.reduce(samples - centre)
    inside = np.flatnonzero(reduced <= 1.0)
    order = inside[np.argsort(reduced[inside], kind="stable")]
    chosen: list[int] = []
    counts: dict[int, int] = {}
    for i in order:
        if search.max_per_hole and holes is not None:
            h = int(holes[i])
            if counts.get(h, 0) >= search.max_per_hole:
                continue
            counts[h] = counts.get(h, 0) + 1
        chosen.append(int(i))
        if len(chosen) == search.max_samples:
            break
    idx = np.asarray(chosen, np.int64)
    return idx, reduced[idx]


def krige(  # noqa: PLR0913 - options are keyword-only
    samples: Floats,
    values: Floats,
    indices: npt.NDArray[np.int64],
    centre: Floats,
    variogram: VariogramModel,
    *,
    method: Method,
    offsets: Floats,
    mean: float = 0.0,
    distances: Floats | None = None,
) -> Neighbourhood:
    """Ordinary or simple kriging of the block at ``centre`` from ``indices``."""
    if not method.is_kriging:
        raise EstimationError("neighbourhood analysis needs ordinary or simple kriging")
    pts = samples[indices]
    n = len(indices)
    cvv = block_variance(variogram, offsets)
    c = _cov_matrix(variogram, pts, centre + offsets).mean(axis=1)
    cmat = _cov_matrix(variogram, pts, pts)
    if method is Method.ORDINARY_KRIGING:
        a = np.ones((n + 1, n + 1))
        a[:n, :n] = cmat
        a[n, n] = 0.0
        sol = np.linalg.solve(a, np.append(c, 1.0))
        w, mu = sol[:n], float(sol[n])
        est = float(w @ values[indices])
        mean_w = 0.0
    else:
        w = np.linalg.solve(cmat, c)
        mu = 0.0
        est = float(mean + w @ (values[indices] - mean))
        mean_w = float(1.0 - w.sum())
    wc = float(w @ c)
    kv = cvv - wc - mu
    var_est = wc - mu
    slope = wc / var_est if abs(var_est) > 1e-300 else math.nan
    ke = (cvv - kv) / cvv if cvv > 0 else math.nan
    return Neighbourhood(
        indices,
        w,
        np.zeros(n) if distances is None else distances,
        mu,
        cvv,
        est,
        kv,
        ke,
        slope,
        mean_w,
    )


def analyse(  # noqa: PLR0913 - options are keyword-only
    samples: Floats,
    values: Floats,
    blocks: Floats,
    variogram: VariogramModel,
    search: Ellipsoid,
    *,
    max_samples: Sequence[int],
    factors: Sequence[float],
    block_sizes: Sequence[Size],
    min_samples: int,
    max_per_hole: int = 0,
    holes: npt.NDArray[np.int64] | None = None,
    discretisation: tuple[int, int, int] = (2, 2, 2),
    method: Method = Method.ORDINARY_KRIGING,
    mean: float | None = None,
    target_ke: float | None = None,
    target_sor: float | None = None,
) -> KnaResult:
    """Krige every test block for every scenario of the three lists."""
    samples = np.asarray(samples, np.float64)
    values = np.asarray(values, np.float64)
    ok = np.isfinite(values) & np.isfinite(samples).all(axis=1)
    samples, values = samples[ok], values[ok]
    holes = None if holes is None else np.asarray(holes, np.int64)[ok]
    dropped = int(np.count_nonzero(~ok))
    blocks = np.atleast_2d(np.asarray(blocks, np.float64))
    if len(values) == 0:
        raise EstimationError("no usable samples")
    if len(blocks) == 0 or blocks.shape[1] != 3:
        raise EstimationError("give at least one test block (x, y, z)")
    if not (max_samples and factors and block_sizes):
        raise EstimationError("every scenario list needs at least one value")
    if any(k < min_samples for k in max_samples) or min_samples < 1:
        raise EstimationError("every maximum must be >= the minimum number of samples >= 1")
    if any(not f > 0 for f in factors):
        raise EstimationError("search factors must be > 0")
    if any(not all(s > 0 for s in b) for b in block_sizes):
        raise EstimationError("block sizes must be > 0")
    if method is Method.SIMPLE_KRIGING and mean is None:
        mean = float(values.mean())
    rows: list[KnaRow] = []
    scenarios = [
        Scenario(int(k), float(f), tuple(float(s) for s in b))  # type: ignore[arg-type]
        for b, f, k in itertools.product(block_sizes, factors, sorted(max_samples))
    ]
    offsets = {b: _discretise(b, discretisation) for b in {s.block_size for s in scenarios}}
    for sc in scenarios:
        e = search
        ell = Ellipsoid(
            e.major * sc.factor, e.semi * sc.factor, e.minor * sc.factor, e.azimuth, e.dip, e.rake
        )
        s = Search(ell, min_samples, sc.max_samples, max_per_hole)
        for b, centre in enumerate(blocks):
            idx, dist = select(samples, centre, s, holes)
            res = None
            if len(idx) >= min_samples:
                res = krige(
                    samples, values, idx, centre, variogram, method=method,
                    offsets=offsets[sc.block_size], mean=mean or 0.0, distances=dist * sc.factor,
                )  # fmt: skip
            rows.append(KnaRow(b, (float(centre[0]), float(centre[1]), float(centre[2])), sc, res))
    summaries = [_summary(sc, [r for r in rows if r.scenario == sc], target_ke, target_sor)
                 for sc in scenarios]  # fmt: skip
    notes = [f"{dropped} sample rows without coordinates or value skipped"] if dropped else []
    return KnaResult(method, rows, summaries, target_ke, target_sor, samples, values,
                     np.flatnonzero(ok), notes)  # fmt: skip


def _summary(
    sc: Scenario, rows: list[KnaRow], target_ke: float | None, target_sor: float | None
) -> ScenarioSummary:
    done = [r.result for r in rows if r.result is not None]
    ke = np.array([r.efficiency for r in done])
    sor = np.array([r.slope for r in done])
    neg = np.array([r.negative_share for r in done])

    def stat(a: Floats, f: str) -> float:
        return float(getattr(np, f)(a)) if len(a) else math.nan

    meets: bool | None = None
    if target_ke is not None or target_sor is not None:
        meets = len(done) == len(rows) and len(done) > 0
        if target_ke is not None:
            meets = meets and bool(np.all(ke >= target_ke))
        if target_sor is not None:
            meets = meets and bool(np.all(sor >= target_sor))
    return ScenarioSummary(
        sc,
        len(rows),
        len(done),
        stat(np.array([r.n for r in done], np.float64), "mean"),
        stat(ke, "mean"),
        stat(ke, "median"),
        stat(ke, "min"),
        stat(sor, "mean"),
        stat(sor, "median"),
        stat(sor, "min"),
        stat(neg, "mean"),
        sum(1 for r in done if r.negative_count > 0),
        meets,
    )


def _size(b: Size) -> str:
    return "x".join(f"{s:g}" for s in b)


def report(res: KnaResult) -> list[str]:
    name = "OK" if res.method is Method.ORDINARY_KRIGING else "SK"
    lines = [
        f"kriging neighbourhood analysis ({name}), {len({r.block for r in res.rows})} test blocks,"
        f" {len(res.summaries)} scenarios",
        f"{'block size':>12} {'factor':>6} {'max':>4} {'est':>5} {'n mean':>7} "
        f"{'KE mean':>8} {'KE min':>8} {'SoR mean':>9} {'SoR min':>8} {'neg %':>6} {'target':>6}",
    ]
    for s in res.summaries:
        flag = "" if s.meets_targets is None else ("yes" if s.meets_targets else "no")
        lines.append(
            f"{_size(s.scenario.block_size):>12} {s.scenario.factor:6.2f} "
            f"{s.scenario.max_samples:4d} {s.estimated:2d}/{s.blocks:<2d} {s.mean_samples:7.1f} "
            f"{s.ke_mean:8.3f} {s.ke_min:8.3f} {s.sor_mean:9.3f} {s.sor_min:8.3f} "
            f"{s.negative_share_mean:6.2f} {flag:>6}"
        )
    if res.target_ke is not None or res.target_sor is not None:
        good = [s for s in res.summaries if s.meets_targets]
        lines.append(
            f"targets KE >= {res.target_ke if res.target_ke is not None else '-'}, "
            f"SoR >= {res.target_sor if res.target_sor is not None else '-'} in every block: "
            f"{len(good)} of {len(res.summaries)} scenarios"
        )
        if good:
            best = min(good, key=lambda s: (s.scenario.max_samples, s.scenario.factor))
            lines.append(
                f"smallest such neighbourhood: max {best.scenario.max_samples} samples, "
                f"search x {best.scenario.factor:g}, block {_size(best.scenario.block_size)}"
            )
    lines.extend(res.notes)
    return lines


def write_rows(res: KnaResult, path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "block", "x", "y", "z", "block_size", "search_factor", "max_samples", "n_used",
            "estimate", "kriging_variance", "block_variance", "ke", "sor", "lagrange_mu",
            "negative_weights", "negative_weight_sum", "negative_weight_pct", "max_weight",
            "mean_weight", "mean_distance",
        ])  # fmt: skip
        for r in res.rows:
            head = [r.block + 1, *r.centre, _size(r.scenario.block_size), r.scenario.factor,
                    r.scenario.max_samples]  # fmt: skip
            n = r.result
            if n is None:
                w.writerow([*head, 0] + [""] * 12)
                continue
            w.writerow([
                *head, n.n, n.estimate, n.variance, n.block_variance, n.efficiency, n.slope,
                n.mu, n.negative_count, n.negative_sum, n.negative_share,
                float(n.weights.max()), n.mean_weight, float(n.distances.mean()),
            ])  # fmt: skip


def write_summary(res: KnaResult, path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "block_size", "search_factor", "max_samples", "blocks", "estimated", "n_mean",
            "ke_mean", "ke_median", "ke_min", "sor_mean", "sor_median", "sor_min",
            "negative_weight_pct_mean", "blocks_with_negative_weights", "meets_targets",
        ])  # fmt: skip
        for s in res.summaries:
            w.writerow([
                _size(s.scenario.block_size), s.scenario.factor, s.scenario.max_samples,
                s.blocks, s.estimated, s.mean_samples, s.ke_mean, s.ke_median, s.ke_min,
                s.sor_mean, s.sor_median, s.sor_min, s.negative_share_mean, s.negative_blocks,
                "" if s.meets_targets is None else int(s.meets_targets),
            ])  # fmt: skip


def write_weights(
    res: KnaResult,
    path: str | Path,
    block: int,
    scenario: Scenario,
) -> None:
    """Sample by sample weights of one block (0-based) and scenario."""
    row = next((r for r in res.rows if r.block == block and r.scenario == scenario), None)
    if row is None or row.result is None:
        raise EstimationError(f"block {block + 1} is not estimated in that scenario")
    n = row.result
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "input_row", "x", "y", "z", "value", "reduced_distance", "weight"])
        for k, (i, wt, d) in enumerate(zip(n.indices, n.weights, n.distances, strict=True)):
            w.writerow([k + 1, int(res.source_rows[i]) + 1, *res.samples[i], res.values[i], d, wt])
        if res.method is Method.SIMPLE_KRIGING:
            w.writerow(["mean", "", "", "", "", "", "", n.mean_weight])


def plot(res: KnaResult, path: str | Path) -> None:
    import matplotlib  # noqa: PLC0415 - heavy import

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure  # noqa: PLC0415

    fig = Figure(figsize=(8, 12))
    axes = [fig.add_subplot(3, 1, k) for k in (1, 2, 3)]
    groups: dict[tuple[Size, float], list[ScenarioSummary]] = {}
    for s in res.summaries:
        groups.setdefault((s.scenario.block_size, s.scenario.factor), []).append(s)
    for (size, factor), ss in groups.items():
        x = [s.scenario.max_samples for s in ss]
        label = f"blok {_size(size)}, arama x{factor:g}"
        axes[0].plot(x, [s.ke_mean for s in ss], marker="o", label=label)
        axes[1].plot(x, [s.sor_mean for s in ss], marker="o", label=label)
        axes[2].plot(x, [s.negative_share_mean for s in ss], marker="o", label=label)
    if res.target_ke is not None:
        axes[0].axhline(res.target_ke, color="k", linestyle="--", linewidth=1)
    if res.target_sor is not None:
        axes[1].axhline(res.target_sor, color="k", linestyle="--", linewidth=1)
    titles = (
        "Kriging verimliliği (KE), test blokları ortalaması",
        "Regresyon eğimi (SoR), test blokları ortalaması",
        "Negatif ağırlık payı, %",
    )
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(title)
        ax.set_xlabel("En çok örnek sayısı")
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def read_blocks(path: str | Path) -> Floats:
    """Test block centres from a CSV with x, y, z columns (or the first three columns)."""
    from minecore.contact import _read, _value  # noqa: PLC0415

    head, rows = _read(path)
    folded = [h.strip().lower() for h in head]
    try:
        cols = [folded.index(k) for k in ("x", "y", "z")]
    except ValueError:
        cols = [0, 1, 2]
    pts = [[_value(r[i]) for i in cols] for r in rows if len(r) > max(cols)]
    arr = np.asarray(pts, np.float64).reshape(-1, 3)
    if arr.size and not np.isfinite(arr[0]).all() and cols == [0, 1, 2]:
        arr = arr[1:]
    arr = arr[np.isfinite(arr).all(axis=1)]
    if len(arr) == 0:
        raise EstimationError(f"{path}: no test block coordinates")
    return arr


def read_samples(  # noqa: PLR0913
    path: str | Path,
    grade: str,
    *,
    x: str | None = None,
    y: str | None = None,
    z: str | None = None,
    hole: str | None = None,
) -> tuple[Floats, Floats, npt.NDArray[np.int64] | None]:
    """Sample points (x, y, z), grades and hole indices from a CSV."""
    from minecore.contact import _col, _read, _value  # noqa: PLC0415

    head, rows = _read(path)
    ix = _col(head, x, "x", path) if x else _find(head, ("x", "east", "easting", "mid_x", "dogu"))
    iy = (
        _col(head, y, "y", path) if y else _find(head, ("y", "north", "northing", "mid_y", "kuzey"))
    )
    iz = _col(head, z, "z", path) if z else _find(head, ("z", "rl", "elevation", "mid_z", "kot"))
    ig = _col(head, grade, grade, path)
    ih = _col(head, hole, "hole", path) if hole else None
    xyz, vals, ids = [], [], []
    names: dict[str, int] = {}
    for r in rows:
        if len(r) <= max(ix, iy, iz, ig, ih or 0):
            continue
        xyz.append([_value(r[ix]), _value(r[iy]), _value(r[iz])])
        vals.append(_value(r[ig]))
        if ih is not None:
            ids.append(names.setdefault(r[ih].strip(), len(names)))
    if not vals:
        raise EstimationError(f"{path}: no sample rows")
    return (
        np.asarray(xyz, np.float64),
        np.asarray(vals, np.float64),
        None if ih is None else np.asarray(ids, np.int64),
    )


def _find(head: list[str], names: Sequence[str]) -> int:
    folded = [h.strip().lower() for h in head]
    for n in names:
        if n in folded:
            return folded.index(n)
    raise EstimationError(f"cannot find a coordinate column ({'/'.join(names)}) in {head}; name it")
