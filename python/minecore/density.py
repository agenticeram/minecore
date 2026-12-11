"""Bulk density data and block model density assignment (catalogue JK14).

Measurements come from one CSV, one row per measured piece. Column names are
case-insensitive; the method is taken from a ``method`` column or from the
user's default:

- ``archimedes`` (water immersion): ``mass_air``, ``mass_water``;
  V = (M_air - M_water) / rho_water.
- ``wax`` (paraffin coated, porous rock): ``mass_air`` (uncoated),
  ``mass_coated`` (coated, in air), ``mass_coated_water`` (coated, in water);
  V = (M_coated - M_coated_water) / rho_water - (M_coated - M_air) / rho_wax.
- ``caliper`` (geometric volume): ``mass_air`` and ``volume`` (cm3), or a core
  ``length`` and ``diameter`` (cm): V = pi d^2 / 4 L.
- ``direct``: a ``density`` column already measured (e.g. a calibrated gamma
  log or a lab report).

Masses in g, volumes in cm3, so densities are g/cm3 = t/m3. With an oven dry
mass (``mass_dry``) the moisture w = (M_air - M_dry) / M_dry and the dry bulk
density M_dry / V are reported, and the dry value is used. Water and wax
densities and the plausible density range are user inputs.

Per domain (lithology, oxidation ...): count, mean (length weighted when
``from``/``to`` are given), SD, CV, median, P10/P90, range; and an optional
multiple linear regression of density on grade columns (density = b0 + b1 g1
+ ...) by least squares with coefficient standard errors, R2 and RMSE.

Assignment to a block model, per block, in this order: inverse distance
estimate from samples of the same domain within a user search (when asked);
regression from the block's grades (when asked, clipped to the domain's
measured range unless switched off); the domain mean; the user default. A
companion attribute ``<name>_src`` records the source (1 estimate, 2
regression, 3 domain mean, 4 default).
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from minecore.qaqc import QaqcError, parse_value

METHODS = ("archimedes", "wax", "caliper", "direct")
SRC_ESTIMATE, SRC_REGRESSION, SRC_MEAN, SRC_DEFAULT = 1, 2, 3, 4
ALL = "ALL"


class DensityError(QaqcError):
    pass


@dataclass
class Measurement:
    row: int
    sample: str
    domain: str
    method: str
    wet: float  # as measured, mass in air / volume
    dry: float  # nan without an oven dry mass
    moisture: float  # % of dry mass, nan without a dry mass
    length: float  # interval length or 1
    xyz: tuple[float, float, float] | None
    grades: dict[str, float]
    status: str = "ok"

    @property
    def value(self) -> float:
        return self.dry if math.isfinite(self.dry) else self.wet


@dataclass
class Options:
    method: str = "archimedes"
    water_density: float = 1.0
    wax_density: float | None = None
    min_density: float | None = None
    max_density: float | None = None
    domain: str | None = None
    grades: list[str] = field(default_factory=list)


@dataclass
class Regression:
    names: list[str]
    coef: np.ndarray  # b0, b1, ...
    se: np.ndarray
    r2: float
    rmse: float
    n: int

    def predict(self, grades: np.ndarray) -> np.ndarray:
        return np.asarray(self.coef[0] + grades @ self.coef[1:], float)

    def formula(self) -> str:
        terms = [f"{self.coef[0]:.4f}"]
        terms += [f"{c:+.5f}*{n}" for c, n in zip(self.coef[1:], self.names, strict=True)]
        return " ".join(terms)


@dataclass
class DomainStats:
    domain: str
    n: int
    mean: float
    sd: float
    cv: float
    median: float
    p10: float
    p90: float
    lo: float
    hi: float
    values: np.ndarray
    regression: Regression | None = None


def _num(text: str | None) -> float:
    t = (text or "").strip()
    return parse_value(t) if t else math.nan


def _read(path: str | Path) -> tuple[dict[str, str], list[dict[str, str]]]:
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        text = f.read()
    head = text[:4096]
    delim = ";" if head.count(";") > head.count(",") else ","
    reader = csv.DictReader(text.splitlines(), delimiter=delim)
    if reader.fieldnames is None:
        raise DensityError(f"{path}: empty file")
    return {n.strip().lower(): n for n in reader.fieldnames}, list(reader)


def bulk_volume(method: str, m: dict[str, float], opt: Options) -> float:
    """Bulk volume in cm3 of one piece by the given method."""
    rw = opt.water_density
    if method == "archimedes":
        return (m["mass_air"] - m["mass_water"]) / rw
    if method == "wax":
        if opt.wax_density is None:
            raise DensityError("wax method needs the wax density")
        coated = m["mass_coated"]
        return (coated - m["mass_coated_water"]) / rw - (coated - m["mass_air"]) / opt.wax_density
    if method == "caliper":
        if math.isfinite(m["volume"]):
            return m["volume"]
        return math.pi * m["diameter"] ** 2 / 4.0 * m["length"]
    raise DensityError(f"unknown method {method!r}; use one of {', '.join(METHODS)}")


MASS_COLUMNS = ("mass_air", "mass_water", "mass_coated", "mass_coated_water", "mass_dry",
                "volume", "length", "diameter", "density")  # fmt: skip


def read_measurements(path: str | Path, opt: Options) -> list[Measurement]:  # noqa: PLR0912
    if opt.method not in METHODS:
        raise DensityError(f"unknown method {opt.method!r}; use one of {', '.join(METHODS)}")
    if not opt.water_density > 0:
        raise DensityError("water density must be > 0")
    names, records = _read(path)
    if opt.domain and opt.domain.lower() not in names:
        raise DensityError(f"missing domain column: {opt.domain}")
    for g in opt.grades:
        if g.lower() not in names:
            raise DensityError(f"missing grade column: {g}")
    has_xyz = all(c in names for c in ("x", "y", "z"))
    has_len = "from" in names and "to" in names
    out: list[Measurement] = []
    for i, r in enumerate(records, start=2):

        def col(c: str, r: dict[str, str] = r) -> str:
            return (r[names[c]] or "").strip() if c in names else ""

        method = (col("method") or opt.method).lower()
        m = {c: _num(col(c)) for c in MASS_COLUMNS}
        if all(math.isnan(v) for v in m.values()):
            continue
        sample = col("sample") or f"row{i}"
        domain = col(opt.domain.lower()) if opt.domain else ALL
        length = _num(col("to")) - _num(col("from")) if has_len else 1.0
        xyz = None
        if has_xyz and all(col(c) for c in ("x", "y", "z")):
            xyz = (_num(col("x")), _num(col("y")), _num(col("z")))
        grades = {g: _num(col(g.lower())) for g in opt.grades}
        status = "ok"
        dry = moist = math.nan
        if method == "direct":
            wet = m["density"]
        else:
            vol = bulk_volume(method, m, opt)
            wet = m["mass_air"] / vol if vol > 0 else math.nan
            if not vol > 0:
                status = "invalid volume"
            elif math.isfinite(m["mass_dry"]):
                dry = m["mass_dry"] / vol
                moist = 100.0 * (m["mass_air"] - m["mass_dry"]) / m["mass_dry"]
        if status == "ok" and not math.isfinite(wet):
            status = "missing value"
        meas = Measurement(len(out), sample, domain or "-", method, wet, dry, moist,
                           length, xyz, grades, status)  # fmt: skip
        if meas.status == "ok":
            v = meas.value
            if opt.min_density is not None and v < opt.min_density:
                meas.status = "below range"
            elif opt.max_density is not None and v > opt.max_density:
                meas.status = "above range"
            elif has_len and not length > 0:
                meas.status = "bad interval"
        out.append(meas)
    if not out:
        raise DensityError(f"{path}: no measurements")
    return out


def regression(values: np.ndarray, grades: np.ndarray, names: Sequence[str]) -> Regression | None:
    """Least squares density = b0 + sum b_i g_i; None if under-determined."""
    n, p = grades.shape
    if n < p + 2:
        return None
    design = np.column_stack([np.ones(n), grades])
    coef, *_ = np.linalg.lstsq(design, values, rcond=None)
    resid = values - design @ coef
    dof = n - p - 1
    s2 = float(resid @ resid) / dof
    try:
        cov = s2 * np.linalg.inv(design.T @ design)
    except np.linalg.LinAlgError:
        return None
    sst = float(((values - values.mean()) ** 2).sum())
    r2 = 1.0 - float(resid @ resid) / sst if sst > 0 else math.nan
    return Regression(list(names), coef, np.sqrt(np.diag(cov)), r2, math.sqrt(s2), n)


def analyse(rows: list[Measurement], opt: Options) -> list[DomainStats]:
    ok = [r for r in rows if r.status == "ok"]
    domains = sorted({r.domain for r in ok})
    if len(domains) > 1:
        domains.append(ALL)
    out: list[DomainStats] = []
    for d in domains:
        sel = [r for r in ok if d in (ALL, r.domain)]
        v = np.array([r.value for r in sel])
        w = np.array([r.length for r in sel])
        mean = float(np.average(v, weights=w))
        sd = float(np.sqrt(np.average((v - mean) ** 2, weights=w))) if len(v) > 1 else 0.0
        q = np.percentile(v, [10, 50, 90])
        st = DomainStats(d, len(v), mean, sd, sd / mean if mean else math.nan, float(q[1]),
                         float(q[0]), float(q[2]), float(v.min()), float(v.max()), v)  # fmt: skip
        if opt.grades:
            g = np.array([[r.grades[k] for k in opt.grades] for r in sel]).reshape(
                -1, len(opt.grades)
            )
            keep = np.all(np.isfinite(g), axis=1)
            st.regression = regression(v[keep], g[keep], opt.grades)
        out.append(st)
    return out


def report_lines(rows: list[Measurement], res: list[DomainStats], opt: Options) -> list[str]:
    bad = [r for r in rows if r.status != "ok"]
    lines = [f"measurements: {len(rows)}, used {len(rows) - len(bad)}, rejected {len(bad)}"]
    for r in bad[:30]:
        lines.append(f"  rejected {r.sample}: {r.status} ({r.value:.3f})")
    if len(bad) > 30:
        lines.append(f"  ... {len(bad) - 30} more")
    moist = [r.moisture for r in rows if r.status == "ok" and math.isfinite(r.moisture)]
    if moist:
        lines.append(f"dry basis for {len(moist)} pieces; moisture mean {np.mean(moist):.2f} %, "
                     f"range {min(moist):.2f}-{max(moist):.2f} %")  # fmt: skip
    lines.append("")
    lines.append(f"{'domain':<14}{'n':>6}{'mean':>9}{'sd':>8}{'cv':>7}{'median':>9}"
                 f"{'p10':>8}{'p90':>8}{'min':>8}{'max':>8}")  # fmt: skip
    for s in res:
        head = f"{s.domain:<14}{s.n:>6}{s.mean:>9.3f}{s.sd:>8.3f}{s.cv:>7.3f}"
        lines.append(f"{head}{s.median:>9.3f}{s.p10:>8.3f}{s.p90:>8.3f}{s.lo:>8.3f}{s.hi:>8.3f}")
    if opt.grades:
        lines.append("")
        lines.append(f"regression on {', '.join(opt.grades)} (t/m3):")
        for s in res:
            g = s.regression
            if g is None:
                lines.append(f"  {s.domain}: too few complete rows")
                continue
            se = ", ".join(f"{x:.4g}" for x in g.se)
            lines.append(f"  {s.domain}: density = {g.formula()}  (n {g.n}, R2 {g.r2:.3f}, "
                         f"RMSE {g.rmse:.4f}, SE {se})")  # fmt: skip
    return lines


def write_csv(rows: list[Measurement], path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample", "domain", "method", "wet_density", "dry_density",
                    "moisture_pct", "density", "status"])  # fmt: skip
        for r in rows:
            w.writerow([r.sample, r.domain, r.method, _fmt(r.wet), _fmt(r.dry),
                        _fmt(r.moisture), _fmt(r.value), r.status])  # fmt: skip


def write_table(res: list[DomainStats], path: str | Path) -> None:
    """Domain means and regression coefficients, one row per domain."""
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["domain", "n", "mean", "sd", "median", "min", "max", "regression", "r2"])
        for s in res:
            g = s.regression
            w.writerow([s.domain, s.n, _fmt(s.mean), _fmt(s.sd), _fmt(s.median), _fmt(s.lo),
                        _fmt(s.hi), g.formula() if g else "", _fmt(g.r2) if g else ""])  # fmt: skip


def _fmt(v: float) -> str:
    return f"{v:.4f}" if math.isfinite(v) else ""


def plot(res: list[DomainStats], rows: list[Measurement], opt: Options, path: str | Path) -> None:
    import matplotlib  # noqa: PLC0415 - heavy import

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure  # noqa: PLC0415

    show = [s for s in res if s.domain != ALL or len(res) == 1][:8]
    cols = 2 if opt.grades else 1
    fig = Figure(figsize=(6 * cols, 3.2 * len(show)))
    ok = [r for r in rows if r.status == "ok"]
    for i, s in enumerate(show):
        ax = fig.add_subplot(len(show), cols, cols * i + 1)
        ax.hist(s.values, bins=min(30, max(5, s.n // 3)), alpha=0.75)
        ax.axvline(s.mean, color="r", lw=1, label=f"mean {s.mean:.3f}")
        ax.set_title(f"{s.domain}: n {s.n}, sd {s.sd:.3f}", fontsize=9)
        ax.set_xlabel("density t/m3")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        if opt.grades:
            ax = fig.add_subplot(len(show), cols, cols * i + 2)
            g0 = opt.grades[0]
            sel = [r for r in ok if s.domain in (ALL, r.domain)]
            x = np.array([r.grades[g0] for r in sel])
            ax.plot(x, [r.value for r in sel], "o", ms=3, alpha=0.7)
            reg = s.regression
            if reg is not None and len(opt.grades) == 1 and np.isfinite(x).any():
                xs = np.linspace(np.nanmin(x), np.nanmax(x), 20)
                ax.plot(xs, reg.predict(xs[:, None]), "r--", lw=1, label=f"R2 {reg.r2:.3f}")
                ax.legend(fontsize=7)
            ax.set_xlabel(g0)
            ax.set_ylabel("density t/m3")
            ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(path), dpi=110)


# -- block model assignment ---------------------------------------------------


@dataclass
class AssignOptions:
    default: float
    domain_attribute: str | None = None
    domain_map: dict[str, float] = field(default_factory=dict)
    regression: bool = False
    clip: bool = True
    idw_radius: float | None = None
    idw_min: int = 3
    idw_max: int = 16
    idw_power: float = 2.0


def parse_domain_map(text: str) -> dict[str, float]:
    """``OX=1,SUL=2`` -> {"OX": 1.0, "SUL": 2.0}."""
    out: dict[str, float] = {}
    for part in text.replace(";", ",").split(","):
        if not part.strip():
            continue
        if "=" not in part:
            raise DensityError(f"domain map entry needs name=code: {part!r}")
        k, v = part.split("=", 1)
        out[k.strip()] = float(v)
    return out


def _code(domain: str, mapping: dict[str, float]) -> float:
    if domain in mapping:
        return mapping[domain]
    try:
        return float(domain.replace(",", "."))
    except ValueError:
        return math.nan


def assign(  # noqa: PLR0913, PLR0917
    centroids: np.ndarray,
    block_domain: np.ndarray | None,
    block_grades: np.ndarray | None,
    rows: list[Measurement],
    res: list[DomainStats],
    opt: AssignOptions,
) -> tuple[np.ndarray, np.ndarray]:
    """Density and source code per block (see module docstring for the order)."""
    if not opt.default > 0:
        raise DensityError("default density must be > 0")
    nb = len(centroids)
    dens = np.full(nb, opt.default)
    src = np.full(nb, float(SRC_DEFAULT))
    ok = [r for r in rows if r.status == "ok"]
    stats = {s.domain: s for s in res}
    if block_domain is None:
        groups: list[tuple[np.ndarray, DomainStats | None, list[Measurement]]] = [
            (np.ones(nb, bool), stats.get(ALL) or (res[0] if res else None), ok)
        ]
    else:
        groups = []
        for d in res:
            if d.domain == ALL:
                continue
            code = _code(d.domain, opt.domain_map)
            if math.isnan(code):
                raise DensityError(f"domain {d.domain!r} has no block code; give a domain map")
            groups.append((block_domain == code, d, [r for r in ok if r.domain == d.domain]))
    for mask, st, samples in groups:
        if st is None or not mask.any():
            continue
        s = st
        dens[mask] = s.mean
        src[mask] = SRC_MEAN
        reg = s.regression
        if opt.regression and reg is not None and block_grades is not None:
            g = block_grades[mask]
            good = np.all(np.isfinite(g), axis=1)
            pred = reg.predict(g[good])
            if opt.clip:
                pred = np.clip(pred, s.lo, s.hi)
            idx = np.flatnonzero(mask)[good]
            dens[idx] = pred
            src[idx] = SRC_REGRESSION
        if opt.idw_radius:
            pts = [r for r in samples if r.xyz is not None]
            if len(pts) >= opt.idw_min:
                _idw(centroids, mask, pts, opt, dens, src)
    return dens, src


def _idw(  # noqa: PLR0913, PLR0917
    centroids: np.ndarray,
    mask: np.ndarray,
    pts: list[Measurement],
    opt: AssignOptions,
    dens: np.ndarray,
    src: np.ndarray,
) -> None:
    assert opt.idw_radius is not None
    xyz = np.array([p.xyz for p in pts], float)
    val = np.array([p.value for p in pts])
    k = min(opt.idw_max, len(pts))
    idx = np.flatnonzero(mask)
    d, j = cKDTree(xyz).query(centroids[idx], k=k, distance_upper_bound=opt.idw_radius)
    d = d.reshape(len(idx), k)
    j = j.reshape(len(idx), k)
    found = np.isfinite(d)
    enough = found.sum(axis=1) >= opt.idw_min
    for b in np.flatnonzero(enough):
        dd, jj = d[b][found[b]], j[b][found[b]]
        if dd.min() < 1e-9:
            v = float(val[jj[np.argmin(dd)]])
        else:
            w = dd ** (-opt.idw_power)
            v = float((w * val[jj]).sum() / w.sum())
        dens[idx[b]] = v
        src[idx[b]] = SRC_ESTIMATE


def source_counts(src: np.ndarray) -> dict[str, int]:
    names = {SRC_ESTIMATE: "estimate", SRC_REGRESSION: "regression", SRC_MEAN: "domain mean",
             SRC_DEFAULT: "default"}  # fmt: skip
    return {v: int((src == k).sum()) for k, v in names.items()}
