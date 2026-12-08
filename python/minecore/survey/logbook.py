"""Survey logbook, control checks and the monthly survey report (OC20).

Logbook
    One project object (kind ``survey_log``) per survey: date, kind (topo,
    stockpile, stake-out, control, scan, other), surveyor, instrument, CRS,
    data files, notes and, when given, the control check made that day.

Control check
    Measured control points against their known coordinates (name, Y, X, Z):
    dY, dX, dZ, plan residual; each point and the survey pass or fail on the
    user's plan and height tolerances. Points measured but not in the known
    list, and known points not measured, are listed.

Monthly report
    For a month (YYYY-MM): the logbook entries, their control checks, the
    stored stockpile surveys of that month with the change since each pile's
    previous survey, and any extra CSV tables the user adds (for example a
    month-end excavation table). Written as PDF (A4, text pages) and CSV.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from minecore._core import MineCoreError
from minecore.project import Project
from minecore.survey import stockpiles as sp
from minecore.survey.fieldcodes import FieldPoint

KIND = "survey_log"
KINDS = ("topo", "stockpile", "stake-out", "control", "scan", "other")


class LogError(MineCoreError):
    """Invalid logbook entry or report request."""


@dataclass(frozen=True)
class ControlRow:
    name: str
    dy: float
    dx: float
    dz: float  # NaN when either height is missing
    plan: float
    ok: bool


@dataclass(frozen=True)
class ControlCheck:
    plan_tolerance: float
    z_tolerance: float
    rows: list[ControlRow]
    not_known: list[str]
    not_measured: list[str]

    @property
    def ok(self) -> bool:
        return bool(self.rows) and all(r.ok for r in self.rows)


def control_check(
    known: Sequence[FieldPoint],
    measured: Sequence[FieldPoint],
    *,
    plan_tolerance: float,
    z_tolerance: float,
) -> ControlCheck:
    if plan_tolerance <= 0 or z_tolerance <= 0:
        raise LogError("control check tolerances must be positive (user values)")
    ref = {p.name: p for p in known}
    rows = []
    for m in measured:
        k = ref.get(m.name)
        if k is None:
            continue
        dy, dx = m.y - k.y, m.x - k.x
        dz = m.z - k.z if math.isfinite(m.z) and math.isfinite(k.z) else math.nan
        plan = math.hypot(dy, dx)
        ok = plan <= plan_tolerance and (math.isnan(dz) or abs(dz) <= z_tolerance)
        rows.append(ControlRow(m.name, dy, dx, dz, plan, ok))
    names = {m.name for m in measured}
    return ControlCheck(
        plan_tolerance, z_tolerance, rows,
        sorted(n for n in names if n not in ref), sorted(n for n in ref if n not in names),
    )  # fmt: skip


@dataclass(frozen=True)
class LogEntry:
    date: str  # YYYY-MM-DD
    kind: str
    surveyor: str
    instrument: str = ""
    crs: str = ""
    files: list[str] = field(default_factory=list)
    note: str = ""
    control: ControlCheck | None = None


def _check_date(date: str) -> None:
    parts = date.split("-")
    if len(parts) != 3 or not all(p.isdigit() for p in parts) or len(parts[0]) != 4:
        raise LogError(f"date {date!r} must be YYYY-MM-DD")


def add_entry(project: Project, entry: LogEntry) -> str:
    _check_date(entry.date)
    if entry.kind not in KINDS:
        raise LogError(f"kind must be one of {', '.join(KINDS)}")
    if not entry.surveyor.strip():
        raise LogError("the surveyor's name is required")
    meta = asdict(entry)
    meta["format"] = 1
    if entry.control is not None:
        meta["control"]["rows"] = [
            {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()}
            for r in meta["control"]["rows"]
        ]
    n = sum(1 for r in project.objects(KIND) if r.name.startswith(entry.date))
    label = f"{entry.date} #{n + 1} {entry.kind}"
    return project.register_object(KIND, label, metadata=meta).object_id


def _entry(meta: dict[str, object]) -> LogEntry:
    c = meta.get("control")
    control = None
    if isinstance(c, dict):
        rows = [
            ControlRow(
                r["name"],
                r["dy"],
                r["dx"],
                math.nan if r["dz"] is None else r["dz"],
                r["plan"],
                r["ok"],
            )
            for r in c["rows"]
        ]
        control = ControlCheck(
            c["plan_tolerance"], c["z_tolerance"], rows, c["not_known"], c["not_measured"]
        )
    files = meta.get("files") or []
    assert isinstance(files, list)
    return LogEntry(
        str(meta["date"]),
        str(meta["kind"]),
        str(meta["surveyor"]),
        str(meta.get("instrument", "")),
        str(meta.get("crs", "")),
        [str(f) for f in files],
        str(meta.get("note", "")),
        control,
    )


def entries(project: Project, start: str = "", end: str = "9999") -> list[LogEntry]:
    """Logbook entries with start <= date <= end (string compare on YYYY-MM-DD)."""
    out = [_entry(r.metadata) for r in project.objects(KIND)]
    return sorted((e for e in out if start <= e.date <= end), key=lambda e: e.date)


# -- monthly report ------------------------------------------------------------------------


@dataclass(frozen=True)
class PileRow:
    name: str
    material: str
    date: str
    volume: float
    tonnes: float | None
    change_volume: float | None
    change_tonnes: float | None
    previous: str


@dataclass(frozen=True)
class MonthlyReport:
    month: str
    entries: list[LogEntry]
    piles: list[PileRow]
    tables: list[tuple[str, list[list[str]]]]


def monthly_report(
    project: Project, month: str, tables: Sequence[tuple[str, str | Path]] = ()
) -> MonthlyReport:
    if len(month) != 7 or month[4] != "-":
        raise LogError("the month must be YYYY-MM")
    es = entries(project, f"{month}-01", f"{month}-31")
    piles = []
    for r in sp.surveys(project):
        if not r.survey_date.startswith(month):
            continue
        ch = sp.change_since_previous(project, r)
        piles.append(
            PileRow(
                r.name,
                r.material,
                r.survey_date,
                r.volume,
                r.tonnes,
                None if ch is None else ch.volume,
                None if ch is None else ch.tonnes,
                "" if ch is None else ch.previous_date,
            )
        )
    extra = []
    for title, path in tables:
        with Path(path).open(encoding="utf-8-sig", newline="") as f:
            text = f.read()
        delim = ";" if text.count(";") > text.count(",") else ","
        extra.append((title, list(csv.reader(text.splitlines(), delimiter=delim))))
    return MonthlyReport(month, es, piles, extra)


def _f(v: float | None, fmt: str = ",.1f") -> str:
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, fmt)


def _table(rows: Sequence[Sequence[str]]) -> list[str]:
    if not rows:
        return []
    w = [max(len(str(r[i])) if i < len(r) else 0 for r in rows) for i in range(len(rows[0]))]
    out = []
    for k, r in enumerate(rows):
        out.append("  ".join(str(c).ljust(w[i]) for i, c in enumerate(r[: len(w)])).rstrip())
        if k == 0:
            out.append("  ".join("-" * x for x in w))
    return out


def report_lines(rep: MonthlyReport, title: str = "") -> list[str]:
    out = [title or "Monthly survey report", f"Month: {rep.month}", ""]
    out.append(f"1. Survey logbook ({len(rep.entries)} entries)")
    rows = [["date", "kind", "surveyor", "instrument", "CRS", "control", "note"]]
    for e in rep.entries:
        ctl = "" if e.control is None else ("PASS" if e.control.ok else "FAIL")
        rows.append([e.date, e.kind, e.surveyor, e.instrument, e.crs, ctl, e.note[:40]])
    out += [*_table(rows), ""]
    checked = [e for e in rep.entries if e.control is not None]
    out.append(f"2. Control checks ({len(checked)})")
    for e in checked:
        c = e.control
        assert c is not None
        out.append(
            f"{e.date} {e.kind}: tolerance plan {c.plan_tolerance} m, height {c.z_tolerance} m"
        )
        rows = [["point", "dY mm", "dX mm", "dZ mm", "plan mm", "result"]]
        for r in c.rows:
            rows.append([r.name, _f(1000 * r.dy, ".0f"), _f(1000 * r.dx, ".0f"),
                         _f(1000 * r.dz, ".0f"), _f(1000 * r.plan, ".0f"),
                         "OK" if r.ok else "OUT"])  # fmt: skip
        out += _table(rows)
        if c.not_measured:
            out.append("not measured: " + ", ".join(c.not_measured))
        if c.not_known:
            out.append("not in the control list: " + ", ".join(c.not_known))
        out.append("")
    out.append(f"3. Stockpile surveys ({len(rep.piles)})")
    rows = [["pile", "material", "date", "volume m3", "tonnes", "change m3", "change t", "since"]]
    for p in rep.piles:
        rows.append([p.name, p.material, p.date, _f(p.volume), _f(p.tonnes, ",.0f"),
                     _f(p.change_volume), _f(p.change_tonnes, ",.0f"), p.previous])  # fmt: skip
    out += [*_table(rows), ""]
    for k, (t, table) in enumerate(rep.tables, start=4):
        out.append(f"{k}. {t}")
        out += [*_table(table), ""]
    out += ["", "Prepared by: ____________________    Checked by: ____________________",
            "Date:        ____________________    Date:       ____________________"]  # fmt: skip
    return out


def write_report_pdf(lines: Sequence[str], path: str | Path, lines_per_page: int = 70) -> int:
    """A4 portrait text pages; returns the page count."""
    import matplotlib  # noqa: PLC0415 - heavy import

    matplotlib.use("Agg", force=False)
    from matplotlib.backends.backend_pdf import PdfPages  # noqa: PLC0415
    from matplotlib.figure import Figure  # noqa: PLC0415

    pages = [lines[i : i + lines_per_page] for i in range(0, max(len(lines), 1), lines_per_page)]
    width = max((len(x) for x in lines), default=80)
    size = min(8.0, 8.0 * 110 / max(width, 1))
    with PdfPages(Path(path)) as pdf:
        for k, page in enumerate(pages, start=1):
            fig = Figure(figsize=(8.27, 11.69))
            fig.text(0.06, 0.96, "\n".join(page), family="monospace", fontsize=size, va="top")
            fig.text(0.94, 0.03, f"{k} / {len(pages)}", ha="right", fontsize=8)
            pdf.savefig(fig)
    return len(pages)


def write_entries_csv(es: Sequence[LogEntry], path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["date", "kind", "surveyor", "instrument", "crs", "files", "control", "note"])
        for e in es:
            ctl = "" if e.control is None else ("PASS" if e.control.ok else "FAIL")
            w.writerow([e.date, e.kind, e.surveyor, e.instrument, e.crs, "|".join(e.files), ctl,
                        e.note])  # fmt: skip
