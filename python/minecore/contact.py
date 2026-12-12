"""Contact analysis: is a domain boundary hard or soft? (catalogue JK17).

Input is downhole interval data (raw assays or composites): one CSV with
hole, from, to and a grade column. The domain comes either from a column of
the same file or from a separate interval file (lithology log) by the
interval midpoint. Column names are found by the drillhole importer's
aliases (``KUYU_NO``, ``BAŞLANGIÇ``, ``BİTİŞ`` ...) unless the user names
them. Comma or semicolon delimited, decimal comma accepted.

Method (downhole distance, both directions):

1. Per hole, intervals sorted by depth are merged into runs of one domain.
   A gap longer than the user's maximum gap breaks a run (no contact is
   placed across missing core).
2. Every change between domain A and domain B is a contact at the boundary
   depth (the midpoint of a gap when there is one). Contacts with A above B
   and with B above A are pooled.
3. Each sample of the two runs touching a contact gets a signed distance
   from the contact to its midpoint: negative inside A, positive inside B.
   Only the adjacent runs are used, so a sample is never measured past the
   next contact.
4. Samples within the user's maximum distance are binned by the user's bin
   width; per bin: count and length-weighted mean, SD.
5. Near-contact test: samples within the user's window on each side, Welch
   two-sample t-test on the means (p value), ratio of the means.
6. Transition distance per side: the smallest distance beyond which every
   bin mean stays within the user's tolerance (fraction) of the far-field
   mean of that side (bins in the outer half of the maximum distance).

Decision, only when the user gives both the significance level and the
tolerance: no significant step at the contact -> "no boundary" (grades
continuous; the domains may be estimated together); a significant step with
both transition distances within one bin -> "hard"; a significant step with
a gradual change on either side -> "soft", and the sharing distance (how far
samples of the other domain may be used) is the larger transition distance.
The decision is a statistical indication for the geologist, not a rule.
"""

from __future__ import annotations

import csv
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import stats

from minecore.drillholes.importer import ALIASES, fold
from minecore.qaqc import QaqcError, parse_value


class ContactError(QaqcError):
    pass


SKIPPED: dict[str, list[int]] = {}  # file -> line numbers of zero-length rows


@dataclass
class Interval:
    hole: str
    frm: float
    to: float
    domain: str
    value: float  # nan when missing

    @property
    def mid(self) -> float:
        return 0.5 * (self.frm + self.to)

    @property
    def length(self) -> float:
        return self.to - self.frm


@dataclass
class Columns:
    grade: str
    hole: str | None = None
    frm: str | None = None
    to: str | None = None
    domain: str | None = None


def _read(path: str | Path) -> tuple[list[str], list[list[str]]]:
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        text = f.read()
    head = text[:4096]
    delim = ";" if head.count(";") > head.count(",") else ","
    rows = list(csv.reader(text.splitlines(), delimiter=delim))
    if not rows:
        raise ContactError(f"{path}: empty file")
    return [h.strip() for h in rows[0]], [r for r in rows[1:] if any(c.strip() for c in r)]


def _col(headers: list[str], given: str | None, canonical: str, path: str | Path) -> int:
    if given:
        for i, h in enumerate(headers):
            if h == given or fold(h) == fold(given):
                return i
        raise ContactError(f"{path}: column {given!r} not found in {headers}")
    folded = [fold(h) for h in headers]
    for alias in (fold(canonical), *ALIASES.get(canonical, ())):
        if alias in folded:
            return folded.index(alias)
    raise ContactError(f"{path}: cannot find the {canonical} column in {headers}; name it")


def headers(path: str | Path) -> list[str]:
    return _read(path)[0]


def _value(text: str) -> float:
    t = text.strip()
    if not t:
        return math.nan
    try:
        return parse_value(t)
    except QaqcError:
        return math.nan  # codes such as NS, -, IS


def read_intervals(
    path: str | Path,
    cols: Columns,
    domain_file: str | Path | None = None,
    domain_cols: Columns | None = None,
) -> list[Interval]:
    """Intervals with a grade and a domain (``""`` when not logged)."""
    head, rows = _read(path)
    ih = _col(head, cols.hole, "hole_id", path)
    i0 = _col(head, cols.frm, "from", path)
    i1 = _col(head, cols.to, "to", path)
    ig = _col(head, cols.grade, cols.grade, path)
    idom = _col(head, cols.domain, "domain", path) if cols.domain and domain_file is None else None
    out: list[Interval] = []
    skipped: list[int] = []
    for n, r in enumerate(rows, 2):
        try:
            frm, to = parse_value(r[i0]), parse_value(r[i1])
        except (IndexError, QaqcError):
            skipped.append(n)  # unreadable from/to
            continue
        if not to > frm:
            skipped.append(n)  # zero or negative length: not a sample interval
            continue
        dom = r[idom].strip() if idom is not None and idom < len(r) else ""
        val = _value(r[ig]) if ig < len(r) else math.nan
        out.append(Interval(r[ih].strip(), frm, to, dom, val))
    out, overlaps = _drop_overlaps(out)
    skipped += overlaps
    if domain_file is not None:
        dc = domain_cols or Columns(grade="")
        if not dc.domain:
            raise ContactError("the domain file needs the domain column name")
        _assign_domains(out, domain_file, dc)
    SKIPPED[str(path)] = skipped
    return out


def _drop_overlaps(rows: list[Interval]) -> tuple[list[Interval], list[int]]:
    """Keep intervals in depth order per hole; drop ones overlapping the previous kept one."""
    kept: list[Interval] = []
    dropped: list[int] = []
    last: dict[str, float] = {}
    for i, iv in sorted(enumerate(rows), key=lambda t: (t[1].hole, t[1].frm, t[1].to)):
        if iv.frm < last.get(iv.hole, -math.inf) - 1e-6:
            dropped.append(i + 2)
            continue
        last[iv.hole] = iv.to
        kept.append(iv)
    return kept, dropped


def _assign_domains(rows: list[Interval], path: str | Path, dc: Columns) -> None:
    head, lines = _read(path)
    ih = _col(head, dc.hole, "hole_id", path)
    i0 = _col(head, dc.frm, "from", path)
    i1 = _col(head, dc.to, "to", path)
    idom = _col(head, dc.domain, "domain", path)
    logs: dict[str, list[tuple[float, float, str]]] = {}
    for r in lines:
        try:
            logs.setdefault(r[ih].strip(), []).append(
                (parse_value(r[i0]), parse_value(r[i1]), r[idom].strip())
            )
        except (IndexError, QaqcError):
            continue
    for iv in rows:
        for a, b, d in logs.get(iv.hole, ()):
            if a <= iv.mid < b:
                iv.domain = d
                break


@dataclass
class Options:
    domain_a: str | None = None
    domain_b: str | None = None
    bin_width: float = 1.0
    max_distance: float = 20.0
    window: float | None = None  # near-contact window, default one bin
    max_gap: float = 0.0  # gap that breaks a run, m
    alpha: float | None = None  # significance level for the decision
    tolerance: float | None = None  # fraction of the far-field mean
    min_contacts: int = 1


@dataclass
class Contact:
    hole: str
    depth: float
    upper: str
    lower: str


@dataclass
class Bin:
    lo: float
    hi: float
    n: int
    mean: float
    sd: float


@dataclass
class PairResult:
    a: str
    b: str
    contacts: list[Contact]
    dist: np.ndarray  # signed distance, negative in A
    value: np.ndarray
    weight: np.ndarray
    bins: list[Bin] = field(default_factory=list)
    near_a: float = math.nan
    near_b: float = math.nan
    n_near_a: int = 0
    n_near_b: int = 0
    p_value: float = math.nan
    far_a: float = math.nan
    far_b: float = math.nan
    trans_a: float = math.nan
    trans_b: float = math.nan
    decision: str = ""
    sharing: float = math.nan

    @property
    def ratio(self) -> float:
        return self.near_b / self.near_a if self.near_a else math.nan


def _runs(ivs: list[Interval], max_gap: float) -> list[list[Interval]]:
    runs: list[list[Interval]] = []
    for iv in sorted(ivs, key=lambda i: i.frm):
        if not iv.domain:
            runs.append([])  # unlogged interval separates runs
            continue
        last = runs[-1] if runs else []
        if last and last[-1].domain == iv.domain and iv.frm - last[-1].to <= max_gap + 1e-9:
            last.append(iv)
        else:
            runs.append([iv])
    return runs


def _pairs_in_hole(
    ivs: list[Interval], max_gap: float
) -> list[tuple[Contact, list[Interval], list[Interval]]]:
    runs = _runs(ivs, max_gap)
    out = []
    for up, low in itertools.pairwise(runs):
        if not up or not low or up[-1].domain == low[0].domain:
            continue
        gap = low[0].frm - up[-1].to
        if gap > max_gap + 1e-9:
            continue
        depth = 0.5 * (up[-1].to + low[0].frm)
        out.append((Contact(up[0].hole, depth, up[0].domain, low[0].domain), up, low))
    return out


def find_contacts(rows: Sequence[Interval], max_gap: float = 0.0) -> dict[tuple[str, str], int]:
    """Contact counts per unordered domain pair (sorted names)."""
    by_hole: dict[str, list[Interval]] = {}
    for r in rows:
        by_hole.setdefault(r.hole, []).append(r)
    counts: dict[tuple[str, str], int] = {}
    for ivs in by_hole.values():
        for c, _, _ in _pairs_in_hole(ivs, max_gap):
            key = (min(c.upper, c.lower), max(c.upper, c.lower))
            counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def _wstats(v: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    if v.size == 0:
        return math.nan, math.nan
    m = float(np.average(v, weights=w))
    return m, float(math.sqrt(np.average((v - m) ** 2, weights=w)))


def analyse_pair(rows: Sequence[Interval], a: str, b: str, opt: Options) -> PairResult:  # noqa: PLR0912
    if not opt.bin_width > 0 or not opt.max_distance > opt.bin_width:
        raise ContactError("bin width must be > 0 and below the maximum distance")
    by_hole: dict[str, list[Interval]] = {}
    for r in rows:
        by_hole.setdefault(r.hole, []).append(r)
    contacts: list[Contact] = []
    d: list[float] = []
    v: list[float] = []
    w: list[float] = []
    for ivs in by_hole.values():
        for c, up, low in _pairs_in_hole(ivs, opt.max_gap):
            if {c.upper, c.lower} != {a, b}:
                continue
            contacts.append(c)
            for iv in (*up, *low):
                if not math.isfinite(iv.value):
                    continue
                dist = abs(iv.mid - c.depth)
                if dist > opt.max_distance:
                    continue
                d.append(-dist if iv.domain == a else dist)
                v.append(iv.value)
                w.append(iv.length)
    res = PairResult(a, b, contacts, np.array(d), np.array(v), np.array(w))
    if not contacts:
        return res
    pos = np.arange(0.0, opt.max_distance - 1e-9, opt.bin_width)
    pos = np.append(pos, opt.max_distance)
    edges = np.concatenate([-pos[::-1], pos[1:]])  # symmetric, 0 is always an edge
    for lo, hi in itertools.pairwise(edges):
        sel = (res.dist >= lo) & (res.dist < hi) if hi <= 0 else (res.dist > lo) & (res.dist <= hi)
        m, s = _wstats(res.value[sel], res.weight[sel])
        res.bins.append(Bin(float(lo), float(hi), int(sel.sum()), m, s))
    win = opt.window or opt.bin_width
    na = (res.dist < 0) & (res.dist >= -win)
    nb = (res.dist > 0) & (res.dist <= win)
    res.n_near_a, res.n_near_b = int(na.sum()), int(nb.sum())
    res.near_a = _wstats(res.value[na], res.weight[na])[0]
    res.near_b = _wstats(res.value[nb], res.weight[nb])[0]
    if res.n_near_a >= 2 and res.n_near_b >= 2:
        t = stats.ttest_ind(res.value[nb], res.value[na], equal_var=False)
        res.p_value = float(t.pvalue)
    # far field: outer half of the distance actually sampled on each side
    da = -res.dist[res.dist < 0]
    db = res.dist[res.dist > 0]
    fa = res.dist <= -0.5 * da.max() if da.size else np.zeros(res.dist.size, bool)
    fb = res.dist >= 0.5 * db.max() if db.size else np.zeros(res.dist.size, bool)
    res.far_a = _wstats(res.value[fa], res.weight[fa])[0]
    res.far_b = _wstats(res.value[fb], res.weight[fb])[0]
    if opt.tolerance is not None:
        z = float(stats.norm.ppf(1 - opt.alpha / 2)) if opt.alpha else 2.0
        side_a = [x for x in res.bins if x.hi <= 0]
        side_b = [x for x in res.bins if x.lo >= 0]
        res.trans_a = _transition(side_a, res.far_a, res.near_b, opt.tolerance, z)
        res.trans_b = _transition(side_b, res.far_b, res.near_a, opt.tolerance, z)
    if opt.alpha is not None and opt.tolerance is not None:
        _decide(res, opt)
    return res


def _transition(side: list[Bin], far: float, other: float, tol: float, z: float) -> float:
    """Distance from the contact beyond which bin means stay near the far-field mean.

    A bin counts as transitional when its mean differs from the far-field
    mean by more than tol x far AND by more than z standard errors, towards
    the other domain's near-contact mean.
    """
    if not math.isfinite(far) or far == 0:
        return math.nan
    toward = math.copysign(1.0, other - far) if math.isfinite(other) else 0.0
    dist = 0.0
    for x in side:
        if x.n < 2:
            continue
        dev = x.mean - far
        se = x.sd / math.sqrt(x.n)
        if abs(dev) > tol * abs(far) and abs(dev) > z * se and dev * toward > 0:
            dist = max(dist, abs(x.lo), abs(x.hi))
    return dist


def _decide(res: PairResult, opt: Options) -> None:
    assert opt.alpha is not None
    if not math.isfinite(res.p_value):
        res.decision = "insufficient data"
        return
    if res.p_value >= opt.alpha:
        res.decision = "no boundary"
        return
    ta = res.trans_a if math.isfinite(res.trans_a) else 0.0
    tb = res.trans_b if math.isfinite(res.trans_b) else 0.0
    if max(ta, tb) <= opt.bin_width + 1e-9:
        res.decision = "hard"
    else:
        res.decision = "soft"
        res.sharing = max(ta, tb)


def analyse(rows: Sequence[Interval], opt: Options) -> list[PairResult]:
    if opt.domain_a and opt.domain_b:
        return [analyse_pair(rows, opt.domain_a, opt.domain_b, opt)]
    out = []
    for (a, b), n in find_contacts(rows, opt.max_gap).items():
        if n >= opt.min_contacts and (not opt.domain_a or opt.domain_a in (a, b)):
            first, second = (a, b) if not opt.domain_a or opt.domain_a == a else (b, a)
            out.append(analyse_pair(rows, first, second, opt))
    return out


def _f(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}g}" if math.isfinite(x) else "-"


def report_lines(
    rows: Sequence[Interval], res: list[PairResult], opt: Options, skipped: int = 0
) -> list[str]:
    holes = len({r.hole for r in rows})
    lines = [
        f"intervals: {len(rows)} in {holes} holes, with grade "
        f"{sum(math.isfinite(r.value) for r in rows)}; skipped {skipped} "
        "(bad or zero length or overlapping)",
        f"bin {opt.bin_width:g} m, max distance {opt.max_distance:g} m, near window "
        f"{(opt.window or opt.bin_width):g} m, max gap {opt.max_gap:g} m",
    ]
    if not res:
        lines.append("no contacts between logged domains")
    for p in res:
        lines.append("")
        lines.append(f"contact {p.a} | {p.b}: {len(p.contacts)} contacts, {p.value.size} samples")
        if not p.contacts:
            continue
        lines.append(f"  {'from m':>8} {'to m':>8} {'n':>5} {'mean':>10} {'sd':>10}")
        for x in p.bins:
            lines.append(
                f"  {x.lo + 0.0:8.2f} {x.hi + 0.0:8.2f} {x.n:5d} {_f(x.mean):>10} {_f(x.sd):>10}"
            )
        lines.append(
            f"  near contact: {p.a} mean {_f(p.near_a)} (n {p.n_near_a}), {p.b} mean "
            f"{_f(p.near_b)} (n {p.n_near_b}), ratio {p.b}/{p.a} {_f(p.ratio, 3)}, "
            f"Welch p {_f(p.p_value, 3)}"
        )
        lines.append(f"  far field: {p.a} {_f(p.far_a)}, {p.b} {_f(p.far_b)}")
        if opt.tolerance is not None:
            lines.append(
                f"  transition distance (tolerance {opt.tolerance:g}): {p.a} "
                f"{_f(p.trans_a)} m, {p.b} {_f(p.trans_b)} m"
            )
        if p.decision:
            extra = f", share samples within {p.sharing:g} m" if p.decision == "soft" else ""
            lines.append(f"  indication: {p.decision}{extra} (alpha {opt.alpha:g})")
    return lines


def write_table(res: list[PairResult], path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["domain_a", "domain_b", "contacts", "bin_from", "bin_to", "n", "mean", "sd"])
        for p in res:
            for x in p.bins:
                w.writerow([p.a, p.b, len(p.contacts), f"{x.lo:g}", f"{x.hi:g}", x.n,
                            _f(x.mean, 6), _f(x.sd, 6)])  # fmt: skip


def plot(res: list[PairResult], path: str | Path, grade: str = "grade") -> None:
    import matplotlib  # noqa: PLC0415 - heavy import

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure  # noqa: PLC0415

    show = [p for p in res if p.contacts][:6] or res[:1]
    fig = Figure(figsize=(8, 3.6 * max(1, len(show))))
    for i, p in enumerate(show):
        ax = fig.add_subplot(max(1, len(show)), 1, i + 1)
        ax.plot(p.dist, p.value, "o", ms=2, alpha=0.25, color="grey")
        mid = [0.5 * (x.lo + x.hi) for x in p.bins if x.n]
        ax.plot(mid, [x.mean for x in p.bins if x.n], "o-", color="C0", lw=1.5, label="bin mean")
        ax.axvline(0, color="k", lw=1)
        if p.decision == "soft" and math.isfinite(p.sharing):
            ax.axvspan(-p.sharing, p.sharing, color="C1", alpha=0.12, label="sharing distance")
        top = np.nanpercentile(p.value, 99) if p.value.size else 1.0
        ax.set_ylim(0, top * 1.2 if top > 0 else 1.0)
        title = f"{p.a} (-) | {p.b} (+): {len(p.contacts)} contacts"
        if p.decision:
            title += f", {p.decision}"
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("downhole distance from contact, m")
        ax.set_ylabel(grade)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(str(path), dpi=110)
