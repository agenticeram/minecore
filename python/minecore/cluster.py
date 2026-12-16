"""Domain modelling by clustering multi-element data (catalogue JK26).

Unsupervised grouping of samples by their geochemistry, as a first cut of
domains or alteration zones to compare with the logged lithology.

Data: the element columns of a CSV (``geochem.read_geochem``: ``<DL``
codes replaced by a user fraction of the detection limit), transformed to
clr (default, compositions), log or standardised log values. Samples with
a missing or non-positive element are left out and get no cluster.

k-means (Lloyd's algorithm) with k-means++ seeding (Arthur and
Vassilvitskii 2007), the best of a user number of restarts by within-
cluster sum of squares (inertia). The seed is a user input so a run can be
repeated exactly. Choosing k: inertia (elbow) and the mean silhouette
width (Rousseeuw 1987; near 1 = well separated, near 0 = overlapping)
over a user range of k.

Gaussian mixture model: full-covariance components fitted by EM
(Dempster, Laird and Rubin 1977) from the k-means partition; each sample
gets a posterior probability per cluster, so transitional samples show
up. clr data lie on a plane and are fitted in ilr (Helmert) coordinates.
Choosing k: lowest BIC = -2 ln L + p ln n over a user range of k.

Comparison with the logged lithology: contingency table cluster x
lithology, the majority lithology of each cluster and the share of
samples that agree with it, the adjusted Rand index (Hubert and Arabie
1985; 1 = same partition, about 0 = chance) and Cramér's V with the
chi-square test. The lithology can come from a second file joined on a
sample key.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from minecore import geochem as gc

BASES = ("clr", "log", "logstd")


class ClusterError(gc.GeochemError):
    pass


@dataclass
class Prepared:
    data: np.ndarray  # complete rows x elements, transformed
    complete: np.ndarray  # mask over the table rows
    raw: np.ndarray  # complete rows x elements, original units (DL substituted)
    basis: str


def prepare(table: gc.GeoTable, fraction: float, basis: str = "clr") -> Prepared:
    if basis not in BASES:
        raise ClusterError(f"basis must be one of {', '.join(BASES)}")
    x = gc.substituted(table, fraction)
    if basis == "clr":
        lr = gc.log_ratio(table, fraction, "clr")
        complete, data = lr.complete, lr.values[lr.complete]
    else:
        complete = np.all(np.isfinite(x) & (x > 0), axis=1)
        if complete.sum() < 3:
            raise ClusterError("fewer than 3 samples have every element above zero")
        data = np.log(x[complete])
        if basis == "logstd":
            sd = data.std(axis=0, ddof=1)
            if np.any(sd == 0):
                raise ClusterError("an element has no spread")
            data = (data - data.mean(axis=0)) / sd
    return Prepared(data, complete, x[complete], basis)


@dataclass
class KMeans:
    k: int
    labels: np.ndarray  # 0..k-1 per complete row
    centres: np.ndarray  # k x elements, in the transformed space
    inertia: float
    iterations: int


def _sqdist(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    d = (x * x).sum(axis=1)[:, None] - 2 * x @ c.T + (c * c).sum(axis=1)[None, :]
    return np.asarray(np.maximum(d, 0.0), dtype=float)


def _plusplus(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    centres = [x[rng.integers(x.shape[0])]]
    d = _sqdist(x, np.array(centres))[:, 0]
    for _ in range(1, k):
        total = d.sum()
        i = int(rng.choice(x.shape[0], p=d / total)) if total > 0 else int(rng.integers(x.shape[0]))
        centres.append(x[i])
        d = np.minimum(d, _sqdist(x, x[i : i + 1])[:, 0])
    return np.array(centres)


def _lloyd(x: np.ndarray, c: np.ndarray, max_iter: int) -> KMeans:
    labels = np.zeros(x.shape[0], dtype=int)
    for it in range(1, max_iter + 1):
        d = _sqdist(x, c)
        new = d.argmin(axis=1)
        moved = it == 1 or bool(np.any(new != labels))
        labels = new
        for j in range(c.shape[0]):
            members = x[labels == j]
            if members.size:
                c[j] = members.mean(axis=0)
            else:  # empty cluster: restart it at the worst-fitted sample
                far = int(d.min(axis=1).argmax())
                c[j] = x[far]
                labels[far] = j
        if not moved:
            break
    inertia = float(_sqdist(x, c)[np.arange(x.shape[0]), labels].sum())
    return KMeans(c.shape[0], labels, c, inertia, it)


def kmeans(x: np.ndarray, k: int, *, restarts: int = 10, seed: int = 0,
           max_iter: int = 300) -> KMeans:  # fmt: skip
    if not 1 <= k <= x.shape[0]:
        raise ClusterError(f"k must be between 1 and the number of samples ({x.shape[0]})")
    if restarts < 1:
        raise ClusterError("restarts must be at least 1")
    rng = np.random.default_rng(seed)
    best: KMeans | None = None
    for _ in range(restarts):
        res = _lloyd(x, _plusplus(x, k, rng), max_iter)
        if best is None or res.inertia < best.inertia:
            best = res
    assert best is not None
    # number the clusters by size, largest first, so runs read the same
    order = np.argsort(-np.bincount(best.labels, minlength=k), kind="stable")
    remap = np.empty(k, dtype=int)
    remap[order] = np.arange(k)
    return KMeans(k, remap[best.labels], best.centres[order], best.inertia, best.iterations)


def silhouette(x: np.ndarray, labels: np.ndarray, chunk: int = 1000) -> float:
    """Mean silhouette width (Euclidean); samples in singleton clusters count 0."""
    k = int(labels.max()) + 1
    if k < 2:
        return math.nan
    counts = np.bincount(labels, minlength=k).astype(float)
    total = 0.0
    for s in range(0, x.shape[0], chunk):
        d = np.sqrt(_sqdist(x[s : s + chunk], x))
        sums = np.zeros((d.shape[0], k))
        for j in range(k):
            sums[:, j] = d[:, labels == j].sum(axis=1)
        own = labels[s : s + chunk]
        rows = np.arange(d.shape[0])
        n_own = counts[own]
        a = np.where(n_own > 1, sums[rows, own] / np.maximum(n_own - 1, 1), 0.0)
        mean_other = sums / counts[None, :]
        mean_other[rows, own] = np.inf
        b = mean_other.min(axis=1)
        sil = np.where(n_own > 1, (b - a) / np.maximum(np.maximum(a, b), 1e-300), 0.0)
        total += float(sil.sum())
    return float(total / x.shape[0])


@dataclass
class ScanRow:
    k: int
    inertia: float
    silhouette: float


def scan(x: np.ndarray, ks: range, *, restarts: int = 10, seed: int = 0,
         silhouette_limit: int = 5000) -> list[ScanRow]:  # fmt: skip
    """Inertia and mean silhouette for each k (silhouette on at most
    ``silhouette_limit`` samples, a seeded random subset beyond that)."""
    rng = np.random.default_rng(seed)
    sub = (rng.choice(x.shape[0], silhouette_limit, replace=False)
           if x.shape[0] > silhouette_limit else np.arange(x.shape[0]))  # fmt: skip
    out = []
    for k in ks:
        res = kmeans(x, k, restarts=restarts, seed=seed)
        out.append(
            ScanRow(k, res.inertia, silhouette(x[sub], res.labels[sub]) if k > 1 else math.nan)
        )
    return out


def _f(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}g}" if math.isfinite(x) else "-"


def kmeans_report(  # noqa: PLR0913, PLR0917
    table: gc.GeoTable,
    prep: Prepared,
    res: KMeans,
    scan_rows: list[ScanRow],
    fraction: float,
    seed: int,
) -> list[str]:
    names = table.names
    w = max(9, *(len(n) for n in names))
    lines = [
        f"samples: {table.values.shape[0]}, clustered (every element > 0): {prep.data.shape[0]}; "
        f"below detection replaced by {fraction:g} x DL; basis {prep.basis}; seed {seed}",
    ]
    if scan_rows:
        lines += ["", f"  {'k':>3} {'inertia':>12} {'silhouette':>11}"]
        lines += [f"  {r.k:>3} {_f(r.inertia, 6):>12} {_f(r.silhouette, 3):>11}" for r in scan_rows]
    sizes = np.bincount(res.labels, minlength=res.k)
    lines += ["", f"k-means, k = {res.k}: inertia {_f(res.inertia, 6)}, "
                  f"{res.iterations} iterations",
              "geometric mean per cluster (original units)",
              f"  {'cluster':>7} {'n':>6}" + "".join(f"{n:>{w + 1}}" for n in names)]  # fmt: skip
    for j in range(res.k):
        sel = res.labels == j
        gm = (
            np.exp(np.log(prep.raw[sel]).mean(axis=0))
            if sel.any()
            else np.full(len(names), math.nan)
        )
        lines.append(f"  {j + 1:>7} {sizes[j]:>6}" + "".join(f"{_f(v):>{w + 1}}" for v in gm))
    return lines


def write_labels(table: gc.GeoTable, prep: Prepared, labels: np.ndarray, path: str | Path,
                 column: str = "cluster") -> None:  # fmt: skip
    full = np.zeros(table.values.shape[0], dtype=int)
    full[prep.complete] = labels + 1
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([*table.head, column])
        for r, c in zip(table.rows, full, strict=True):
            w.writerow([*r, str(c) if c else ""])


def write_scan(rows: list[ScanRow], path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["k", "inertia", "silhouette"])
        for r in rows:
            w.writerow([r.k, f"{r.inertia:.8g}", f"{r.silhouette:.6g}"])


def plot_kmeans(prep: Prepared, res: KMeans, scan_rows: list[ScanRow], path: str | Path) -> None:
    import matplotlib  # noqa: PLC0415 - heavy import

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure  # noqa: PLC0415

    fig = Figure(figsize=(8, 11))
    ax = fig.add_subplot(2, 1, 1)
    centred = prep.data - prep.data.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    pcs = (
        centred @ vt[:2].T
        if vt.shape[0] > 1
        else np.column_stack([centred[:, 0], 0 * centred[:, 0]])
    )
    for j in range(res.k):
        sel = res.labels == j
        ax.plot(pcs[sel, 0], pcs[sel, 1], ".", ms=3, label=f"{j + 1} ({int(sel.sum())})")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"k-means clusters on the first two principal components ({prep.basis})",
                 fontsize=9)  # fmt: skip
    ax.legend(fontsize=7, markerscale=3)
    ax.grid(True, alpha=0.3)
    ax = fig.add_subplot(2, 1, 2)
    if scan_rows:
        ks = [r.k for r in scan_rows]
        ax.plot(ks, [r.inertia for r in scan_rows], "o-", label="inertia")
        ax.set_xlabel("k")
        ax.set_ylabel("inertia (elbow)")
        ax2 = ax.twinx()
        ax2.plot(ks, [r.silhouette for r in scan_rows], "s--", color="C1", label="silhouette")
        ax2.set_ylabel("mean silhouette")
        ax.set_title("choice of k: elbow and silhouette", fontsize=9)
    else:
        ax.axis("off")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(path), dpi=110)


# --- Gaussian mixture model (EM) ----------------------------------------------


def ilr_basis(d: int) -> np.ndarray:
    """Orthonormal d x (d-1) basis of the clr plane (Helmert contrasts)."""
    v = np.zeros((d, d - 1))
    for j in range(1, d):
        v[:j, j - 1] = 1.0 / j
        v[j, j - 1] = -1.0
        v[:, j - 1] *= math.sqrt(j / (j + 1))
    return v


@dataclass
class Gmm:
    k: int
    weights: np.ndarray  # k
    means: np.ndarray  # k x d (in the space it was fitted in)
    covariances: np.ndarray  # k x d x d
    resp: np.ndarray  # n x k posterior probabilities
    labels: np.ndarray
    loglik: float
    bic: float
    iterations: int
    converged: bool


def _log_gauss(x: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    d = x.shape[1]
    chol = np.linalg.cholesky(cov)
    z = np.linalg.solve(chol, (x - mean).T)
    logdet = 2.0 * float(np.log(np.diag(chol)).sum())
    return np.asarray(-0.5 * ((z * z).sum(axis=0) + d * math.log(2 * math.pi) + logdet))


def _logsumexp(a: np.ndarray) -> np.ndarray:
    m = a.max(axis=1, keepdims=True)
    return np.asarray(m[:, 0] + np.log(np.exp(a - m).sum(axis=1)))


def gmm(  # noqa: PLR0913
    x: np.ndarray,
    k: int,
    *,
    seed: int = 0,
    restarts: int = 10,
    max_iter: int = 500,
    tol: float = 1e-6,
    reg: float = 1e-6,
) -> Gmm:
    """Full-covariance Gaussian mixture by EM, started from k-means; ``reg``
    is added to each covariance diagonal (times the data variance) so a
    cluster cannot collapse onto one point."""
    n, d = x.shape
    if n <= k:
        raise ClusterError("more samples than components are needed")
    floor = reg * max(float(np.var(x, axis=0).mean()), 1e-300)
    start = kmeans(x, k, restarts=restarts, seed=seed)
    resp = np.zeros((n, k))
    resp[np.arange(n), start.labels] = 1.0
    prev = -math.inf
    ll = -math.inf
    converged = False
    it = 0
    w = means = covs = np.empty(0)
    for it in range(1, max_iter + 1):  # noqa: B007 - iteration count reported
        nk = resp.sum(axis=0) + 1e-300
        w = nk / n
        means = (resp.T @ x) / nk[:, None]
        covs = np.empty((k, d, d))
        for j in range(k):
            c = x - means[j]
            covs[j] = (resp[:, j, None] * c).T @ c / nk[j] + floor * np.eye(d)
        logp = np.column_stack([np.log(w[j]) + _log_gauss(x, means[j], covs[j]) for j in range(k)])
        norm_ = _logsumexp(logp)
        ll = float(norm_.sum())
        resp = np.exp(logp - norm_[:, None])
        if abs(ll - prev) < tol * n:
            converged = True
            break
        prev = ll
    p = (k - 1) + k * d + k * d * (d + 1) / 2
    bic = -2.0 * ll + p * math.log(n)
    labels = resp.argmax(axis=1)
    order = np.argsort(-np.bincount(labels, minlength=k), kind="stable")
    remap = np.empty(k, dtype=int)
    remap[order] = np.arange(k)
    return Gmm(k, w[order], means[order], covs[order], resp[:, order], remap[labels], ll, bic,
               it, converged)  # fmt: skip


def gmm_space(prep: Prepared) -> np.ndarray:
    """clr data lie on a plane (rows sum to 0): fit in ilr coordinates."""
    if prep.basis == "clr":
        return np.asarray(prep.data @ ilr_basis(prep.data.shape[1]), dtype=float)
    return prep.data


@dataclass
class BicRow:
    k: int
    loglik: float
    bic: float


def bic_scan(x: np.ndarray, ks: range, *, seed: int = 0, restarts: int = 5) -> list[BicRow]:
    out = []
    for k in ks:
        g = gmm(x, k, seed=seed, restarts=restarts)
        out.append(BicRow(k, g.loglik, g.bic))
    return out


def gmm_report(  # noqa: PLR0913, PLR0917
    table: gc.GeoTable,
    prep: Prepared,
    res: Gmm,
    rows: list[BicRow],
    fraction: float,
    seed: int,
) -> list[str]:
    names = table.names
    w = max(9, *(len(n) for n in names))
    lines = [
        f"samples: {table.values.shape[0]}, clustered (every element > 0): {prep.data.shape[0]}; "
        f"below detection replaced by {fraction:g} x DL; basis {prep.basis}; seed {seed}",
    ]
    if rows:
        best = min(rows, key=lambda r: r.bic)
        lines += ["", f"  {'k':>3} {'log-lik':>12} {'BIC':>12}"]
        lines += [f"  {r.k:>3} {_f(r.loglik, 7):>12} {_f(r.bic, 7):>12}"
                  + ("  <- lowest BIC" if r is best else "") for r in rows]  # fmt: skip
    conf = res.resp.max(axis=1)
    lines += [
        "",
        f"Gaussian mixture, k = {res.k}: log-likelihood {_f(res.loglik, 7)}, BIC {_f(res.bic, 7)}, "
        f"{res.iterations} EM iterations{'' if res.converged else ' (not converged)'}",
        f"samples with posterior < 0.9 (between clusters): {int((conf < 0.9).sum())}",
        "geometric mean per cluster (original units)",
        f"  {'cluster':>7} {'weight':>7} {'n':>6}" + "".join(f"{n:>{w + 1}}" for n in names),
    ]
    sizes = np.bincount(res.labels, minlength=res.k)
    for j in range(res.k):
        sel = res.labels == j
        gm = (np.exp(np.log(prep.raw[sel]).mean(axis=0)) if sel.any()
              else np.full(len(names), math.nan))  # fmt: skip
        lines.append(f"  {j + 1:>7} {res.weights[j]:7.3f} {sizes[j]:>6}"
                     + "".join(f"{_f(v):>{w + 1}}" for v in gm))  # fmt: skip
    return lines


def write_gmm_labels(table: gc.GeoTable, prep: Prepared, res: Gmm, path: str | Path) -> None:
    rows_idx = np.flatnonzero(prep.complete)
    pos = {int(r): i for i, r in enumerate(rows_idx)}
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([*table.head, "cluster", "probability",
                    *(f"p{j + 1}" for j in range(res.k))])  # fmt: skip
        for i, r in enumerate(table.rows):
            if i in pos:
                p = res.resp[pos[i]]
                w.writerow([*r, res.labels[pos[i]] + 1, f"{p.max():.4f}", *(f"{v:.4f}" for v in p)])
            else:
                w.writerow([*r, "", "", *([""] * res.k)])


def write_bic(rows: list[BicRow], path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["k", "loglik", "bic"])
        for r in rows:
            w.writerow([r.k, f"{r.loglik:.8g}", f"{r.bic:.8g}"])


def plot_gmm(prep: Prepared, res: Gmm, rows: list[BicRow], path: str | Path) -> None:
    import matplotlib  # noqa: PLC0415 - heavy import

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure  # noqa: PLC0415

    fig = Figure(figsize=(8, 11))
    ax = fig.add_subplot(2, 1, 1)
    centred = prep.data - prep.data.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    pcs = centred @ vt[:2].T
    conf = res.resp.max(axis=1)
    for j in range(res.k):
        sel = res.labels == j
        ax.scatter(pcs[sel, 0], pcs[sel, 1], s=4, alpha=np.clip(conf[sel], 0.15, 1.0),
                   label=f"{j + 1} ({int(sel.sum())})")  # fmt: skip
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Gaussian mixture clusters (faint = uncertain)", fontsize=9)
    ax.legend(fontsize=7, markerscale=3)
    ax.grid(True, alpha=0.3)
    ax = fig.add_subplot(2, 1, 2)
    if rows:
        ax.plot([r.k for r in rows], [r.bic for r in rows], "o-")
        ax.set_xlabel("k")
        ax.set_ylabel("BIC (lower is better)")
        ax.set_title("choice of k by BIC", fontsize=9)
    else:
        ax.axis("off")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(path), dpi=110)


# --- comparison with the logged lithology ----------------------------------------


@dataclass
class Comparison:
    clusters: list[str]
    liths: list[str]
    table: np.ndarray  # clusters x lithologies, counts
    ari: float
    cramers_v: float
    chi2: float
    p_value: float
    mapping: dict[str, str]  # cluster -> most frequent lithology
    agreement: float  # share of samples whose lithology is their cluster's majority
    skipped: int


def adjusted_rand(table: np.ndarray) -> float:
    """Adjusted Rand index (Hubert and Arabie 1985) of a contingency table."""
    n = float(table.sum())

    def c2(v: np.ndarray | float) -> np.ndarray | float:
        return v * (v - 1) / 2.0

    sum_ij = float(np.sum(c2(table)))
    a = float(np.sum(c2(table.sum(axis=1))))
    b = float(np.sum(c2(table.sum(axis=0))))
    expected = a * b / float(c2(n))
    top = 0.5 * (a + b)
    if top == expected:
        return 1.0
    return (sum_ij - expected) / (top - expected)


def compare(clusters: list[str], liths: list[str]) -> Comparison:
    from scipy.stats import chi2_contingency  # noqa: PLC0415

    pairs = [(c.strip(), lt.strip()) for c, lt in zip(clusters, liths, strict=True)]
    ok = [(c, lt) for c, lt in pairs if c and lt]
    if len(ok) < 2:
        raise ClusterError("fewer than 2 samples have both a cluster and a lithology")

    def key(v: str) -> tuple[int, float | str]:
        try:
            return (0, float(v))
        except ValueError:
            return (1, v)

    cs = sorted({c for c, _ in ok}, key=key)
    ls = sorted({lt for _, lt in ok})
    t = np.zeros((len(cs), len(ls)), dtype=int)
    ci = {c: i for i, c in enumerate(cs)}
    li = {lt: i for i, lt in enumerate(ls)}
    for c, lt in ok:
        t[ci[c], li[lt]] += 1
    chi2 = p = v = math.nan
    if len(cs) > 1 and len(ls) > 1:
        res = chi2_contingency(t, correction=False)
        chi2, p = float(res.statistic), float(res.pvalue)
        v = math.sqrt(chi2 / (t.sum() * (min(t.shape) - 1)))
    mapping = {c: ls[int(t[i].argmax())] for i, c in enumerate(cs)}
    agree = float(t.max(axis=1).sum() / t.sum())
    return Comparison(cs, ls, t, adjusted_rand(t), v, chi2, p, mapping, agree,
                      len(pairs) - len(ok))  # fmt: skip


def compare_report(res: Comparison, cluster_col: str, lith_col: str) -> list[str]:
    w = max(7, *(len(x) for x in res.liths))
    lines = [
        f"samples compared: {int(res.table.sum())} (skipped without {cluster_col} or "
        f"{lith_col}: {res.skipped})",
        "",
        f"  {'cluster':>8}"
        + "".join(f"{x:>{w + 1}}" for x in res.liths)
        + f"{'total':>8}  majority",
    ]
    for i, c in enumerate(res.clusters):
        row = res.table[i]
        share = row.max() / row.sum()
        lines.append(f"  {c:>8}" + "".join(f"{v:>{w + 1}d}" for v in row)
                     + f"{row.sum():>8d}  {res.mapping[c]} ({100 * share:.0f} %)")  # fmt: skip
    lines += [
        "",
        f"agreement with the majority lithology of each cluster: {100 * res.agreement:.1f} %",
        f"adjusted Rand index: {_f(res.ari, 4)} (1 = same partition, 0 = chance)",
        f"Cramér's V: {_f(res.cramers_v, 4)}; chi-square {_f(res.chi2, 6)}, "
        f"p = {_f(res.p_value, 3)}",
    ]
    return lines


def read_compare(path: str | Path, cluster_col: str, lith_col: str,
                 lith_file: str | Path | None = None, key: str | None = None
                 ) -> tuple[list[str], list[str]]:  # fmt: skip
    """Cluster and lithology per sample: both columns in one file, the
    lithology from a second file joined on a sample key column, or (no key)
    from a lithology log: the interval of the same hole that contains the
    sample's mid-depth."""
    from minecore.contact import _col, _read  # noqa: PLC0415

    head, rows = _read(path)
    ic = _col(head, cluster_col, cluster_col, path)
    if lith_file is None:
        il = _col(head, lith_col, lith_col, path)
        return ([r[ic] if ic < len(r) else "" for r in rows],
                [r[il] if il < len(r) else "" for r in rows])  # fmt: skip
    if not key:
        return [r[ic] if ic < len(r) else "" for r in rows], _interval_liths(
            head, rows, path, lith_file, lith_col
        )
    h2, rows2 = _read(lith_file)
    k1, k2 = _col(head, key, key, path), _col(h2, key, key, lith_file)
    il = _col(h2, lith_col, lith_col, lith_file)
    look = {r[k2].strip(): r[il] for r in rows2 if k2 < len(r) and il < len(r)}
    return ([r[ic] if ic < len(r) else "" for r in rows],
            [look.get(r[k1].strip(), "") if k1 < len(r) else "" for r in rows])  # fmt: skip


def _interval_liths(
    head: list[str],
    rows: list[list[str]],
    path: str | Path,
    lith_file: str | Path,
    lith_col: str,
) -> list[str]:
    from minecore.contact import _col, _read, _value  # noqa: PLC0415

    h2, rows2 = _read(lith_file)
    ih, i0, i1 = (_col(head, None, c, path) for c in ("hole_id", "from", "to"))
    jh, j0, j1 = (_col(h2, None, c, lith_file) for c in ("hole_id", "from", "to"))
    jl = _col(h2, lith_col, lith_col, lith_file)
    logs: dict[str, list[tuple[float, float, str]]] = {}
    for r in rows2:
        if max(jh, j0, j1, jl) < len(r):
            a, b = _value(r[j0]), _value(r[j1])
            if math.isfinite(a) and math.isfinite(b):
                logs.setdefault(r[jh].strip(), []).append((a, b, r[jl].strip()))
    out = []
    for r in rows:
        lith = ""
        if max(ih, i0, i1) < len(r):
            mid = 0.5 * (_value(r[i0]) + _value(r[i1]))
            for a, b, lt in logs.get(r[ih].strip(), []):
                if a <= mid < b:
                    lith = lt
                    break
        out.append(lith)
    return out


def write_compare(res: Comparison, path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cluster", *res.liths, "majority"])
        for i, c in enumerate(res.clusters):
            w.writerow([c, *res.table[i].tolist(), res.mapping[c]])


def plot_compare(res: Comparison, path: str | Path) -> None:
    import matplotlib  # noqa: PLC0415 - heavy import

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure  # noqa: PLC0415

    share = res.table / np.maximum(res.table.sum(axis=1, keepdims=True), 1)
    fig = Figure(
        figsize=(max(5.0, 0.8 * len(res.liths) + 3), max(4.0, 0.6 * len(res.clusters) + 2))
    )
    ax = fig.add_subplot(1, 1, 1)
    im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(res.liths)), res.liths, rotation=45, fontsize=8)
    ax.set_yticks(range(len(res.clusters)), res.clusters, fontsize=8)
    for i in range(len(res.clusters)):
        for j in range(len(res.liths)):
            ax.text(j, i, str(res.table[i, j]), ha="center", va="center", fontsize=7)
    ax.set_xlabel("logged lithology")
    ax.set_ylabel("cluster")
    fig.colorbar(im, ax=ax, shrink=0.8, label="share of the cluster")
    ax.set_title(f"clusters against lithology: ARI {_f(res.ari, 3)}, "
                 f"Cramér's V {_f(res.cramers_v, 3)}", fontsize=9)  # fmt: skip
    fig.tight_layout()
    fig.savefig(str(path), dpi=110)
