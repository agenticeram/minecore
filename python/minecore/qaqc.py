"""Assay QA/QC: certified reference material (CRM) control charts and blanks
(catalogue JK10, JK11).

Input is one CSV in laboratory order (row order = analysis order) with the
columns ``sample``, ``type`` and the grade column the user names; ``batch`` and
``standard`` are optional. ``type`` CRM/STD/STANDARD marks a reference
material, BLANK/BLK a blank, anything else a routine sample. A value written
``<x`` (below detection) is read as ``x``; decimal commas are accepted.

CRM: z = (value - certified mean) / certified SD. Westgard rules, chosen by
the user, are evaluated per standard in analysis order:

- ``1-2s`` warning: |z| > 2
- ``1-3s`` fail: |z| > 3
- ``2-2s`` fail: two consecutive z > 2, or both < -2
- ``R-4s`` fail: two consecutive results, one z > 2 and the other z < -2
- ``4-1s`` fail: four consecutive z > 1, or all < -1
- ``Nx`` fail (e.g. ``9x``, ``10x``): N consecutive results on the same side
  of the certified mean

A batch fails when any CRM in it fails. Bias % = (mean / certified - 1) x 100.
Drift is the least-squares slope of the value over the analysis row number,
in % of the certified mean per 100 rows.

Blanks: fail above the user threshold (an absolute grade, or detection limit
x factor). Carry-over is checked against the nearest preceding routine sample;
the Pearson correlation of blank value against that grade is reported.
Certified values, thresholds and rules are user inputs; no defaults exist.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


class QaqcError(ValueError):
    pass


CRM_TYPES = {"CRM", "STD", "STANDARD", "STANDART", "SRM"}
BLANK_TYPES = {"BLANK", "BLK", "KOR", "KÖR"}
_NX = re.compile(r"^(\d+)X$")


@dataclass
class Row:
    index: int  # analysis order, 0-based
    sample: str
    kind: str  # "crm" | "blank" | "sample"
    batch: str
    standard: str
    value: float
    z: float = float("nan")
    flags: list[str] = field(default_factory=list)
    status: str = ""
    prev_sample: str = ""
    prev_grade: float = float("nan")


@dataclass
class Certificate:
    standard: str
    expected: float
    sd: float


@dataclass
class CrmSummary:
    standard: str
    n: int
    expected: float
    sd: float
    mean: float
    bias_pct: float
    sd_ratio: float  # observed SD / certified SD
    drift_pct_per_100: float
    n_warn: int
    n_fail: int


@dataclass
class BlankSummary:
    n: int
    threshold: float
    n_fail: int
    correlation: float  # blank value vs preceding routine grade


@dataclass
class Result:
    rows: list[Row]
    crm: list[CrmSummary]
    blank: BlankSummary | None
    failed_batches: list[str]
    unknown_standards: list[str]


def parse_value(text: str) -> float:
    t = text.strip().replace(" ", "")
    if t.startswith("<"):
        t = t[1:]
    if "," in t and "." not in t:
        t = t.replace(",", ".")
    try:
        return float(t)
    except ValueError as exc:
        raise QaqcError(f"not a number: {text!r}") from exc


def _read(path: str | Path) -> tuple[dict[str, str], list[dict[str, str]]]:
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        text = f.read()
    head = text[:4096]
    delim = ";" if head.count(";") > head.count(",") else ","
    reader = csv.DictReader(text.splitlines(), delimiter=delim)
    if reader.fieldnames is None:
        raise QaqcError(f"{path}: empty file")
    names = {n.strip().lower(): n for n in reader.fieldnames}
    return names, list(reader)


def read_samples(path: str | Path, grade: str) -> list[Row]:
    names, records = _read(path)
    for need in ("sample", "type", grade.lower()):
        if need not in names:
            raise QaqcError(f"missing column: {need}")
    rows: list[Row] = []
    for r in records:
        sid = (r[names["sample"]] or "").strip()
        raw = (r[names[grade.lower()]] or "").strip()
        if not sid or not raw:
            continue
        t = (r[names["type"]] or "").strip().upper()
        kind = "crm" if t in CRM_TYPES else "blank" if t in BLANK_TYPES else "sample"
        batch = (r[names["batch"]] or "").strip() if "batch" in names else ""
        std = (r[names["standard"]] or "").strip() if "standard" in names else ""
        if kind == "crm" and not std:
            raise QaqcError(f"CRM {sid} has no standard name")
        rows.append(Row(len(rows), sid, kind, batch or "-", std, parse_value(raw)))
    return rows


def read_certificates(path: str | Path) -> dict[str, Certificate]:
    names, records = _read(path)
    for need in ("standard", "expected", "sd"):
        if need not in names:
            raise QaqcError(f"CRM library: missing column {need}")
    out = {}
    for r in records:
        s = (r[names["standard"]] or "").strip()
        if not s:
            continue
        c = Certificate(s, parse_value(r[names["expected"]]), parse_value(r[names["sd"]]))
        if c.sd <= 0:
            raise QaqcError(f"CRM {s}: SD must be positive")
        out[s] = c
    return out


def parse_rules(text: str) -> list[str]:
    rules = [r.strip().upper() for r in text.split(",") if r.strip()]
    for r in rules:
        if r not in {"1-2S", "1-3S", "2-2S", "R-4S", "4-1S"} and not _NX.match(r):
            raise QaqcError(f"unknown rule {r!r}; use 1-2s,1-3s,2-2s,R-4s,4-1s,Nx")
    return rules


def _runs(z: np.ndarray, test: np.ndarray, n: int) -> np.ndarray:
    """Mark every point inside a run of >= n consecutive True values."""
    hit = np.zeros(len(z), bool)
    count = 0
    for i, t in enumerate(test):
        count = count + 1 if t else 0
        if count >= n:
            hit[i - n + 1 : i + 1] = True
    return hit


def westgard(z: np.ndarray, rules: Sequence[str]) -> list[list[str]]:
    """Rule names violated by each point (``1-2S`` is a warning)."""
    flags: list[list[str]] = [[] for _ in z]

    def mark(rule: str, hit: np.ndarray) -> None:
        for i in np.flatnonzero(hit):
            flags[i].append(rule)

    pair_hi = np.zeros(len(z), bool)
    for rule in rules:
        if rule == "1-2S":
            mark(rule, np.abs(z) > 2)
        elif rule == "1-3S":
            mark(rule, np.abs(z) > 3)
        elif rule == "2-2S":
            mark(rule, _runs(z, z > 2, 2) | _runs(z, z < -2, 2))
        elif rule == "R-4S":
            pair_hi[:] = False
            for i in range(1, len(z)):
                a, b = z[i - 1], z[i]
                if (a > 2 and b < -2) or (a < -2 and b > 2):
                    pair_hi[i - 1] = pair_hi[i] = True
            mark(rule, pair_hi)
        elif rule == "4-1S":
            mark(rule, _runs(z, z > 1, 4) | _runs(z, z < -1, 4))
        else:
            m = _NX.match(rule)
            assert m
            n = int(m.group(1))
            mark(rule, _runs(z, z > 0, n) | _runs(z, z < 0, n))
    return flags


def evaluate(
    rows: list[Row],
    certificates: dict[str, Certificate],
    rules: Sequence[str],
    blank_threshold: float | None,
) -> Result:
    crm_out: list[CrmSummary] = []
    unknown = sorted({r.standard for r in rows if r.kind == "crm"} - set(certificates))
    failed: set[str] = set()
    for name in sorted({r.standard for r in rows if r.kind == "crm"} & set(certificates)):
        c = certificates[name]
        sel = [r for r in rows if r.kind == "crm" and r.standard == name]
        v = np.array([r.value for r in sel])
        z = (v - c.expected) / c.sd
        flags = westgard(z, rules)
        n_warn = n_fail = 0
        for r, zi, f in zip(sel, z, flags, strict=True):
            r.z = float(zi)
            r.flags = f
            fails = [x for x in f if x != "1-2S"]
            r.status = "FAIL" if fails else "WARN" if f else "PASS"
            n_fail += bool(fails)
            n_warn += r.status == "WARN"
            if fails:
                failed.add(r.batch)
        idx = np.array([r.index for r in sel], float)
        drift = float(np.polyfit(idx, v, 1)[0]) if len(sel) > 1 and np.ptp(idx) > 0 else 0.0
        crm_out.append(
            CrmSummary(
                name, len(sel), c.expected, c.sd, float(v.mean()),
                (float(v.mean()) / c.expected - 1) * 100 if c.expected else float("nan"),
                float(v.std(ddof=1)) / c.sd if len(sel) > 1 else float("nan"),
                drift * 100 / c.expected * 100 if c.expected else float("nan"),
                n_warn, n_fail,
            )
        )  # fmt: skip
    blanks = [r for r in rows if r.kind == "blank"]
    blank: BlankSummary | None = None
    if blanks:
        last: Row | None = None
        for r in rows:
            if r.kind == "sample":
                last = r
            elif r.kind == "blank" and last is not None:
                r.prev_sample, r.prev_grade = last.sample, last.value
        n_fail = 0
        if blank_threshold is not None:
            for r in blanks:
                r.status = "FAIL" if r.value > blank_threshold else "PASS"
                n_fail += r.status == "FAIL"
        pairs = np.array([(r.value, r.prev_grade) for r in blanks if r.prev_sample])
        corr = float("nan")
        if len(pairs) > 2 and np.ptp(pairs[:, 0]) > 0 and np.ptp(pairs[:, 1]) > 0:
            corr = float(np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1])
        blank = BlankSummary(
            len(blanks), blank_threshold if blank_threshold is not None else float("nan"),
            n_fail, corr,
        )  # fmt: skip
    return Result(rows, crm_out, blank, sorted(failed), unknown)


def report_lines(res: Result) -> list[str]:
    out: list[str] = []
    n = {k: sum(r.kind == k for r in res.rows) for k in ("sample", "crm", "blank")}
    out.append(f"{len(res.rows)} rows: {n['sample']} routine, {n['crm']} CRM, {n['blank']} blank")
    if res.crm:
        out.append(
            "standard      n   certified        SD        mean   bias%  SDratio"
            "  drift%/100  warn fail"
        )
        for c in res.crm:
            out.append(
                f"{c.standard:<10}{c.n:>5}{c.expected:>12.4g}{c.sd:>10.4g}{c.mean:>12.4g}"
                f"{c.bias_pct:>8.2f}{c.sd_ratio:>9.2f}{c.drift_pct_per_100:>12.3f}"
                f"{c.n_warn:>6}{c.n_fail:>5}"
            )
    for s in res.unknown_standards:
        out.append(f"standard {s}: not in the CRM library, not evaluated")
    for r in res.rows:
        if r.kind == "crm" and r.status == "FAIL":
            out.append(
                f"  FAIL {r.sample} batch {r.batch} {r.standard} value {r.value:g} "
                f"z {r.z:+.2f} rules {','.join(r.flags)}"
            )
    if res.failed_batches:
        out.append("failed batches (re-assay): " + ", ".join(res.failed_batches))
    elif res.crm:
        out.append("no batch failed the CRM rules")
    b = res.blank
    if b is not None:
        if np.isnan(b.threshold):
            out.append(f"{b.n} blanks: no threshold given, not evaluated")
        else:
            out.append(
                f"{b.n} blanks, threshold {b.threshold:g}: {b.n_fail} fail "
                f"({100 * b.n_fail / b.n:.1f} %)"
            )
        out.append(f"blank vs preceding sample grade: r = {b.correlation:.3f}")
        for r in res.rows:
            if r.kind == "blank" and r.status == "FAIL":
                prev = f"after {r.prev_sample} ({r.prev_grade:g})" if r.prev_sample else ""
                out.append(f"  FAIL blank {r.sample} batch {r.batch} value {r.value:g} {prev}")
    return out


def write_csv(res: Result, path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["order", "sample", "type", "batch", "standard", "value", "z", "rules",
                    "status", "prev_sample", "prev_grade"])  # fmt: skip
        for r in res.rows:
            if r.kind == "sample":
                continue
            w.writerow([
                r.index + 1, r.sample, r.kind.upper(), r.batch, r.standard, f"{r.value:g}",
                "" if np.isnan(r.z) else f"{r.z:.3f}", ";".join(r.flags), r.status,
                r.prev_sample, "" if np.isnan(r.prev_grade) else f"{r.prev_grade:g}",
            ])  # fmt: skip


def plot(res: Result, certificates: dict[str, Certificate], path: str | Path) -> None:
    import matplotlib  # noqa: PLC0415 - heavy import

    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure  # noqa: PLC0415

    panels = len(res.crm) + (2 if res.blank else 0)
    if panels == 0:
        raise QaqcError("nothing to plot: no evaluated CRM or blank")
    cols = 2 if panels > 1 else 1
    nrows = (panels + cols - 1) // cols
    fig = Figure(figsize=(6 * cols, 3.4 * nrows))
    k = 1
    for c in res.crm:
        ax = fig.add_subplot(nrows, cols, k)
        k += 1
        sel = [r for r in res.rows if r.kind == "crm" and r.standard == c.standard]
        x = np.arange(1, len(sel) + 1)
        v = np.array([r.value for r in sel])
        ax.plot(x, v, "-o", ms=3, lw=0.8, color="tab:blue")
        warn = np.array([r.status == "WARN" for r in sel])
        ax.plot(x[warn], v[warn], "o", color="orange", ms=5)
        bad = np.array([r.status == "FAIL" for r in sel])
        ax.plot(x[bad], v[bad], "o", color="red", ms=5, label="fail")
        for m, style in ((0, "-"), (2, "--"), (3, ":")):
            for sgn in (1,) if m == 0 else (1, -1):
                ax.axhline(c.expected + sgn * m * c.sd, color="k", ls=style, lw=0.8)
        ax.set_title(f"{c.standard}: bias {c.bias_pct:+.2f} %", fontsize=9)
        ax.set_xlabel("insertion no.")
        ax.grid(True, alpha=0.3)
    if res.blank:
        bl = [r for r in res.rows if r.kind == "blank"]
        ax = fig.add_subplot(nrows, cols, k)
        v = np.array([r.value for r in bl])
        x = np.arange(1, len(bl) + 1)
        ax.plot(x, v, "o", ms=3)
        if not np.isnan(res.blank.threshold):
            ax.axhline(res.blank.threshold, color="red", ls="--", lw=0.8)
            ax.plot(x[v > res.blank.threshold], v[v > res.blank.threshold], "o", color="red")
        ax.set_title("blanks", fontsize=9)
        ax.set_xlabel("insertion no.")
        ax.grid(True, alpha=0.3)
        ax = fig.add_subplot(nrows, cols, k + 1)
        p = [(r.prev_grade, r.value) for r in bl if r.prev_sample]
        if p:
            a = np.array(p)
            ax.plot(a[:, 0], a[:, 1], "o", ms=3)
        ax.set_xlabel("preceding sample grade")
        ax.set_ylabel("blank value")
        ax.set_title(f"carry-over, r = {res.blank.correlation:.2f}", fontsize=9)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(path), dpi=110)
