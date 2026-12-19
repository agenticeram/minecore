"""CLI commands for the modelling chain: drillholes, surfaces, block models, pits.

Each command calls the same public API as the workbench, so the whole chain
from CSV files to a pit schedule runs headless:

    minecore drillholes import P.mcproj FOLDER
    minecore drillholes composite P.mcproj assay AU_PPM --length 2
    minecore surface from-collars P.mcproj topo
    minecore bm create P.mcproj BM --source assay_komp_2m/AU_PPM --size 10 10 5
    minecore surface flag P.mcproj topo BM
    minecore bm variogram P.mcproj assay_komp_2m/AU_PPM --lag 15 --save au_vg
    minecore bm estimate P.mcproj BM assay_komp_2m/AU_PPM au_ok --method ok --variogram au_vg
    minecore bm report P.mcproj BM au_ok --cutoffs 0 0.2 0.5 1
    minecore pit optimise P.mcproj BM au_ok --price 2000 --price-unit ozt ...
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import numpy.typing as npt

from minecore import cli_surfacetools, strings, surfaces
from minecore.blockmodel import BlockModel, BlockModelError, Grid
from minecore.blockmodel.calc import calculate
from minecore.blockmodel.classify import Criteria, classify
from minecore.blockmodel.importer import import_block_csv, parse_units
from minecore.blockmodel.reblock import reblock
from minecore.blockmodel.validation import swath
from minecore.blockmodel.workflow import (
    estimate_blocks,
    interval_samples,
    load_variograms,
    save_variogram,
)
from minecore.drillholes import DrillholeDatabase, Severity, validate
from minecore.drillholes.importer import import_folder
from minecore.drillholes.workflow import composite_table, hole_geometry, save_composites
from minecore.estimation import Ellipsoid, Method, Search, experimental, fit_spherical
from minecore.geology.implicit import interval_contacts, model_domain
from minecore.gradecontrol import GradeControlError, grade_control, read_holes_csv
from minecore.haulroads import RoadNetwork
from minecore.io.dxf import Polyline, write_dxf
from minecore.io.omf_io import export_omf, import_omf
from minecore.pitopt import Economics, PriceUnit, SlopeProfile, optimise_pit, pushbacks, schedule
from minecore.pitopt.benchdesign import (
    BenchGeometry,
    Ramp,
    design_from_model,
    design_from_toes,
    parse_exits,
    parse_sectors,
)
from minecore.pitopt.cashflow import CashFlow, FinancialTerms, cash_flow, parse_capital
from minecore.pitopt.cutoff import cutoffs_from_model
from minecore.pitopt.design import edge_blocks, export_pit, period_surfaces
from minecore.pitopt.economics import PitOptError, parse_penalties, parse_products, parse_routes
from minecore.pitopt.milp import OptimisedSchedule, schedule_optimised
from minecore.pitopt.optimise import PitResult, Schedule, route_tonnes, store
from minecore.pitopt.phases import best_pushbacks
from minecore.pitopt.scenarios import (
    Scenario,
    comparison,
    delete_scenario,
    list_scenarios,
    results_of,
    save_scenario,
    write_comparison,
)
from minecore.pitopt.scheduling import (
    ConstrainedSchedule,
    Limits,
    parse_blends,
    parse_periods,
    resolve_blends,
    schedule_constrained,
)
from minecore.pitopt.sensitivity import (
    Case,
    Input,
    Plan,
    Sensitivity,
    parse_changes,
    sensitivity,
)
from minecore.pitopt.width import apply_mining_width
from minecore.plots import SectionSpec, section_plot
from minecore.project import Project
from minecore.reserves import bench_reserves, between_fraction
from minecore.solids import Solid, SolidError, flag_blocks, load_solid, read_solid, save_solid
from minecore.solidtools import (
    DEFAULT_TOLERANCE,
    Boolean,
    boolean,
    cut_by_plane,
    cut_by_surface,
    plane_normal,
    repair,
    union_all,
    verify,
)
from minecore.solidtools import properties as solid_properties
from minecore.survey import volumes
from minecore.underground.development import DeclineDesign, development_from_model
from minecore.underground.devschedule import DevRates, schedule_development
from minecore.underground.stopes import stopes_from_model

METHODS = {
    "nn": Method.NEAREST,
    "idw": Method.INVERSE_DISTANCE,
    "ok": Method.ORDINARY_KRIGING,
    "sk": Method.SIMPLE_KRIGING,
}


def add_parsers(commands: Any) -> None:  # noqa: PLR0915 - argument tables
    dh = commands.add_parser("drillholes", help="import, validate and composite drillholes")
    dh_cmds = dh.add_subparsers(dest="dh_command", metavar="ACTION", required=True)
    imp = dh_cmds.add_parser("import", help="import collar/survey/interval files from a folder")
    imp.add_argument("project")
    imp.add_argument("folder")
    val = dh_cmds.add_parser("validate", help="print the validation summary")
    val.add_argument("project")
    comp = dh_cmds.add_parser("composite", help="fixed-length composites of numeric fields")
    comp.add_argument("project")
    comp.add_argument("table")
    comp.add_argument("fields", nargs="+")
    comp.add_argument("--length", type=float, default=2.0)
    comp.add_argument("--domain")
    comp.add_argument("--min-coverage", type=float, default=0.5)

    sf = commands.add_parser("surface", help="topography surfaces")
    sf_cmds = sf.add_subparsers(dest="sf_command", metavar="ACTION", required=True)
    s_imp = sf_cmds.add_parser(
        "import", help="surface from an x, y, z points file or an ASCII DXF, with breaklines"
    )
    s_imp.add_argument("project")
    s_imp.add_argument("name")
    s_imp.add_argument("file", help=".csv/.txt/.xyz points or .dxf")
    s_imp.add_argument("--points-layer", action="append", help="DXF layer of spot heights")
    s_imp.add_argument("--breakline-layer", action="append", help="DXF layer of breaklines")
    s_imp.add_argument("--boundary-layer", help="DXF layer of closed boundary rings")
    s_imp.add_argument("--breaklines", action="append", default=[], help="string set as breaklines")
    s_imp.add_argument("--boundary", help="string set of closed boundary rings (holes inside)")
    s_imp.add_argument("--max-edge", type=float, help="remove triangles with a longer edge, m")
    s_imp.add_argument("--tolerance", type=float, default=0.001, help="vertex merge distance, m")
    s_imp.add_argument("--z-tolerance", type=float, default=0.001, help="crossing z check, m")
    s_clip = sf_cmds.add_parser("clip", help="part of a surface inside closed strings")
    s_clip.add_argument("project")
    s_clip.add_argument("surface")
    s_clip.add_argument("boundary", help="string set of closed rings")
    s_clip.add_argument("--save", required=True, help="name of the clipped surface")
    s_col = sf_cmds.add_parser("from-collars", help="surface through the collars")
    s_col.add_argument("project")
    s_col.add_argument("name")
    s_vol = sf_cmds.add_parser("volume", help="cut and fill volume between two surfaces")
    s_vol.add_argument("project")
    s_vol.add_argument("upper", help="surface a (cut where a is above b)")
    s_vol.add_argument("lower", nargs="?", help="surface b (or give --level)")
    s_vol.add_argument("--level", type=float, help="constant elevation instead of surface b")
    s_vol.add_argument(
        "--method",
        choices=("triangle", "grid", "sections"),
        default="triangle",
        help="triangle: exact overlay; grid: cell centres; sections: along --axis",
    )
    s_vol.add_argument("--cell", type=float, help="grid cell, m (grid method, --grid-csv)")
    s_vol.add_argument("--axis", help="string set whose first string is the section axis")
    s_vol.add_argument("--interval", type=float, help="section spacing along the axis, m")
    s_vol.add_argument("--half-width", type=float, help="section reach each side of the axis, m")
    s_vol.add_argument("--limit", help="string set of closed rings limiting the area")
    s_vol.add_argument("--density", type=float, help="t/m3 to report tonnes")
    s_vol.add_argument("--sections-csv", help="write section areas and volumes")
    s_vol.add_argument("--grid-csv", help="write the thickness grid (needs --cell)")
    cli_surfacetools.add_parsers(sf_cmds)
    s_flag = sf_cmds.add_parser("flag", help="write kaya=1 below the surface into a block model")
    s_flag.add_argument("project")
    s_flag.add_argument("surface")
    s_flag.add_argument("model")

    stg = commands.add_parser("strings", help="polylines and section linking")
    stg_cmds = stg.add_subparsers(dest="st_command", metavar="ACTION", required=True)
    st_imp = stg_cmds.add_parser("import", help="DXF LWPOLYLINE/POLYLINE")
    st_imp.add_argument("project")
    st_imp.add_argument("name")
    st_imp.add_argument("file")
    st_link = stg_cmds.add_parser("link", help="link closed section outlines into a solid")
    st_link.add_argument("project")
    st_link.add_argument("name")
    st_link.add_argument("solid")

    sol = commands.add_parser("solid", help="wireframe solids: import, flag blocks")
    sol_cmds = sol.add_subparsers(dest="solid_command", metavar="ACTION", required=True)
    so_imp = sol_cmds.add_parser("import", help="OBJ, STL or DXF 3DFACE")
    so_imp.add_argument("project")
    so_imp.add_argument("name")
    so_imp.add_argument("file")
    so_ver = sol_cmds.add_parser("verify", help="check a solid; --repair stores a fixed copy")
    so_ver.add_argument("project")
    so_ver.add_argument("solid")
    so_ver.add_argument("--repair", metavar="NAME", help="store the repaired solid as NAME")
    so_bool = sol_cmds.add_parser("boolean", help="exact union, intersection or difference")
    so_bool.add_argument("project")
    so_bool.add_argument("a")
    so_bool.add_argument("op", choices=[b.value for b in Boolean])
    so_bool.add_argument("b")
    so_bool.add_argument("name", help="result solid name")
    _exact_options(so_bool)
    so_join = sol_cmds.add_parser("join", help="exact union of several solids")
    so_join.add_argument("project")
    so_join.add_argument("name", help="result solid name")
    so_join.add_argument("solids", nargs="+", help="solids to join")
    _exact_options(so_join)
    so_cut = sol_cmds.add_parser("cut", help="exact part of a solid below/above a surface")
    so_cut.add_argument("project")
    so_cut.add_argument("solid")
    so_cut.add_argument("surface")
    so_cut.add_argument("name", help="result solid name")
    so_cut.add_argument("--above", action="store_true", help="keep the part above")
    so_cut.add_argument("--other", metavar="NAME", help="also store the other part as NAME")
    _exact_options(so_cut)
    so_plane = sol_cmds.add_parser(
        "plane-cut", help="exact cut by a plane: both halves and the section outline"
    )
    so_plane.add_argument("project")
    so_plane.add_argument("solid")
    so_plane.add_argument("--point", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"))
    orient = so_plane.add_mutually_exclusive_group(required=True)
    orient.add_argument(
        "--dip", nargs=2, type=float, metavar=("DIP", "DIPDIR"), help="dip and dip direction, deg"
    )
    orient.add_argument("--normal", nargs=3, type=float, metavar=("NX", "NY", "NZ"))
    so_plane.add_argument("--upper", metavar="NAME", help="store the half the normal points to")
    so_plane.add_argument("--lower", metavar="NAME", help="store the other half")
    so_plane.add_argument("--section", metavar="NAME", help="store the outline as a string set")
    _exact_options(so_plane)
    so_prop = sol_cmds.add_parser("properties", help="volume, area, centroid, box, shells")
    so_prop.add_argument("project")
    so_prop.add_argument("solids", nargs="+")
    so_prop.add_argument("--density", type=float, help="t/m3: also report tonnes")
    so_flag = sol_cmds.add_parser("flag", help="dom_<solid> (and _pct fractions) in a model")
    so_flag.add_argument("project")
    so_flag.add_argument("solid")
    so_flag.add_argument("model")
    so_flag.add_argument("--subdivisions", type=int, default=1, help="partial blocks: n^3 samples")

    geo = commands.add_parser("geo", help="implicit domain modelling")
    geo_cmds = geo.add_subparsers(dest="geo_command", metavar="ACTION", required=True)
    imp_dom = geo_cmds.add_parser("implicit", help="domain solid from drillhole intervals (RBF)")
    imp_dom.add_argument("project")
    imp_dom.add_argument("source", help="table/field")
    imp_dom.add_argument("model", help="block model giving the grid")
    imp_dom.add_argument("name")
    imp_dom.add_argument("--threshold", type=float, help="numeric field: inside if >= threshold")
    imp_dom.add_argument("--codes", nargs="+", default=[], help="category field: inside codes")
    imp_dom.add_argument("--max-distance", type=float, default=10.0)
    imp_dom.add_argument("--smoothing", type=float, default=0.0)
    imp_dom.add_argument(
        "--anisotropy",
        type=float,
        nargs=6,
        metavar=("MAJOR", "SEMI", "MINOR", "AZ", "DIP", "RAKE"),
    )

    plot = commands.add_parser("plot", help="printable section/plan plots (PDF, PNG, SVG)")
    plot.add_argument("project")
    plot.add_argument("out", help="output file: .pdf, .png or .svg")
    plot.add_argument("--axis", choices=["x", "y", "z"], required=True, help="x: N-S section")
    plot.add_argument("--at", type=float, required=True, help="plane coordinate, m")
    plot.add_argument("--width", type=float, default=20.0, help="slab thickness, m")
    plot.add_argument("--model")
    plot.add_argument("--attribute")
    plot.add_argument("--drill", help="table/field of samples to colour")
    plot.add_argument("--surface", action="append", default=[])
    plot.add_argument("--solid", action="append", default=[])
    plot.add_argument("--title", default="")

    bm = commands.add_parser("bm", help="block models, variograms, estimation, reports")
    bm_cmds = bm.add_subparsers(dest="bm_command", metavar="ACTION", required=True)
    create = bm_cmds.add_parser("create", help="regular model covering a data table")
    create.add_argument("project")
    create.add_argument("name")
    create.add_argument("--source", required=True, help="table/field to cover")
    create.add_argument("--size", type=float, nargs=3, required=True, metavar=("DX", "DY", "DZ"))
    create.add_argument("--padding", type=float, default=0.0)
    create.add_argument(
        "--azimuth",
        type=float,
        default=0.0,
        help="model rotation: bearing of the +j (row) axis, degrees clockwise from north",
    )
    bimp = bm_cmds.add_parser("import", help="block model from CSV (centroids, attributes)")
    bimp.add_argument("project")
    bimp.add_argument("name")
    bimp.add_argument("file")
    bimp.add_argument("--units", default="", help="e.g. 'au=g/t; cu=%%'")
    bimp.add_argument(
        "--azimuth",
        type=float,
        default=0.0,
        help="model rotation: bearing of the +j (row) axis, degrees clockwise from north",
    )
    vg = bm_cmds.add_parser("variogram", help="omnidirectional variogram and spherical fit")
    vg.add_argument("project")
    vg.add_argument("source", help="table/field")
    vg.add_argument("--lag", type=float, required=True)
    vg.add_argument("--nlags", type=int, default=15)
    vg.add_argument("--save", help="store the fitted model under this name")
    est = bm_cmds.add_parser("estimate", help="estimate an attribute")
    est.add_argument("project")
    est.add_argument("model")
    est.add_argument("source", help="table/field")
    est.add_argument("attribute")
    est.add_argument("--method", choices=sorted(METHODS), default="ok")
    est.add_argument("--variogram")
    est.add_argument("--radius", type=float, nargs="+", default=[100.0], help="1 or 3 ranges")
    est.add_argument("--angles", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    est.add_argument("--min", type=int, default=4)
    est.add_argument("--max", type=int, default=16)
    est.add_argument("--per-hole", type=int, default=0)
    est.add_argument("--sectors", type=int, choices=(0, 4, 8), default=0,
                     help="sector search: 4 quadrants or 8 octants of the ellipsoid")  # fmt: skip
    est.add_argument("--per-sector", type=int, default=0, help="max samples per sector")
    est.add_argument("--min-sectors", type=int, default=0, help="min occupied sectors")
    est.add_argument("--power", type=float, default=2.0)
    est.add_argument("--rock-only", action="store_true", help="only blocks with kaya=1")
    est.add_argument("--top-cut", type=float, help="cap sample values before estimation")
    est.add_argument(
        "--pass",
        dest="passes",
        action="append",
        default=[],
        type=lambda spec: ("factor", spec),
        metavar="FACTOR:MIN_SAMPLES",
        help="extra search pass: ellipsoid x FACTOR, at least MIN_SAMPLES (repeatable)",
    )
    est.add_argument(
        "--pass-ellipsoid",
        dest="passes",
        action="append",
        type=lambda spec: ("ellipsoid", spec),
        metavar="'MAJOR SEMI MINOR AZ DIP RAKE MIN MAX'",
        help="extra search pass with its own ellipsoid, orientation and sample counts; "
        "passes run in the order given (repeatable)",
    )
    est.add_argument(
        "--mean", type=float, default=None, help="simple kriging mean (default: sample mean)"
    )
    est.add_argument(
        "--local-mean",
        help="block attribute with a locally varying mean for simple kriging (trend model)",
    )
    sw = bm_cmds.add_parser("swath", help="swath plot: block estimate vs samples per slice")
    sw.add_argument("project")
    sw.add_argument("model")
    sw.add_argument("attribute")
    sw.add_argument("source", help="table/field")
    sw.add_argument("--axis", choices=["x", "y", "z"], default="x")
    sw.add_argument("--width", type=float, required=True, help="slice width, m")
    sw.add_argument("--json", action="store_true")
    rep = bm_cmds.add_parser("report", help="grade-tonnage table")
    rep.add_argument("project")
    rep.add_argument("model")
    rep.add_argument("attribute")
    rep.add_argument("--cutoffs", type=float, nargs="+", required=True)
    rep.add_argument("--density", default="2.7", help="t/m3 or a density attribute")
    rep.add_argument("--json", action="store_true")
    rep.add_argument("--filter", nargs=3, metavar=("ATTR", "MIN", "MAX"), help="report subset")
    rep.add_argument("--weight", help="block fraction attribute (e.g. dom_ore_pct)")
    reb = bm_cmds.add_parser("reblock", help="combine blocks into larger blocks")
    reb.add_argument("project")
    reb.add_argument("model")
    reb.add_argument("name")
    reb.add_argument("--factors", type=int, nargs=3, required=True, metavar=("FX", "FY", "FZ"))
    reb.add_argument("--density", default="2.7")
    calc = bm_cmds.add_parser("calc", help="new attribute from an expression")
    calc.add_argument("project")
    calc.add_argument("model")
    calc.add_argument("attribute")
    calc.add_argument("expression")
    calc.add_argument("--unit")
    cls = bm_cmds.add_parser(
        "classify", help="confidence categories (not a JORC/NI 43-101 classification)"
    )
    cls.add_argument("project")
    cls.add_argument("model")
    cls.add_argument("attribute")
    cls.add_argument("--distance", type=float, nargs="+", required=True, help="per category")
    cls.add_argument("--samples", type=int, nargs="+", required=True, help="per category")
    cls.add_argument("--kv", type=float, nargs="+", help="max KV / sill per category (0 = none)")
    cls.add_argument(
        "--max-pass",
        type=int,
        nargs="+",
        help="latest search pass allowed per category, 1 = first pass (0 = none)",
    )
    cls.add_argument(
        "--min-slope",
        type=float,
        nargs="+",
        help="min slope of regression per category (0 = none)",
    )

    ug = commands.add_parser("ug", help="underground: stope envelope and stopes")
    ug.add_argument("project")
    ug.add_argument("model")
    ug.add_argument("grade")
    ug.add_argument("--size", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    ug.add_argument("--cutoff", type=float, required=True)
    ug.add_argument("--density", default="2.7")
    ug.add_argument("--rock")
    ug.add_argument("--dxf")

    om = commands.add_parser("omf", help="Open Mining Format exchange")
    om_cmds = om.add_subparsers(dest="omf_command", required=True)
    om_ex = om_cmds.add_parser(
        "export", help="write block models, surfaces, solids, strings, holes"
    )
    om_ex.add_argument("project")
    om_ex.add_argument("path")
    om_ex.add_argument("--model", action="append", help="block model (repeat; default all)")
    om_ex.add_argument("--surface", action="append", help="surface (repeat; default all)")
    om_ex.add_argument("--solid", action="append", help="solid (repeat; default all)")
    om_ex.add_argument("--strings", action="append", help="string set (repeat; default all)")
    om_ex.add_argument("--no-holes", action="store_true", help="leave out drillhole traces")
    om_im = om_cmds.add_parser("import", help="read every supported element")
    om_im.add_argument("project")
    om_im.add_argument("path")
    hr = commands.add_parser("haul", help="shortest haul route along road strings")
    hr.add_argument("project")
    hr.add_argument("roads", help="string set with the road centrelines")
    hr.add_argument("--from", dest="start", type=float, nargs=3, required=True)
    hr.add_argument("--to", dest="end", type=float, nargs=3, required=True)
    hr.add_argument("--snap", type=float, default=1.0, help="join vertices closer than this, m")
    hr.add_argument("--ramp-grade", type=float, default=0.03)
    hr.add_argument("--save", help="store the route as a string set")
    gcp = commands.add_parser("gc", help="grade control: blasthole grades to dig lines")
    gcp.add_argument("project")
    gcp.add_argument("outline", help="string set with the closed blast outline (z = bench toe)")
    gcp.add_argument("holes", help="CSV with x, y and the grade column")
    gcp.add_argument("--grade", required=True, help="grade column in the CSV")
    gcp.add_argument("--cutoff", type=float, action="append", required=True, help="repeat")
    gcp.add_argument("--bench-height", type=float, default=10.0)
    gcp.add_argument("--density", type=float, default=2.7)
    gcp.add_argument("--cell", type=float, default=1.0)
    gcp.add_argument("--radius", type=float, default=15.0)
    gcp.add_argument("--smu", type=float, default=5.0, help="minimum mining width, m")
    gcp.add_argument("--save", help="store the dig lines as this string set")
    gcp.add_argument("--dxf")
    dec = commands.add_parser("decline", help="underground decline, level crosscuts and ore drives")
    dec.add_argument("project")
    dec.add_argument("model")
    dec.add_argument("--portal", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    dec.add_argument("--ore", default="ug_pano", help="ore flag attribute (default ug_pano)")
    dec.add_argument("--levels", type=float, nargs="+", help="level elevations")
    dec.add_argument("--level-interval", type=float, default=25.0)
    dec.add_argument("--gradient", type=float, default=1 / 7)
    dec.add_argument("--radius", type=float, default=25.0)
    dec.add_argument("--standoff", type=float, default=40.0)
    dec.add_argument("--drive", type=float, nargs=2, default=[5.0, 5.5], metavar=("W", "H"))
    dec.add_argument("--density", type=float, default=2.7)
    dec.add_argument("--anticlockwise", action="store_true")
    dec.add_argument("--no-drives", action="store_true", help="crosscuts only, no ore drives")
    dec.add_argument("--dxf")
    dec.add_argument("--save", default="dekline", help="store centrelines as a string set")
    dec.add_argument(
        "--schedule",
        type=float,
        nargs=5,
        metavar=("DECLINE_M_Y", "LEVEL_M_Y", "CREWS", "LEAD_Y", "COST_M"),
        help="development schedule: decline and level advance m/year, level crews, "
        "stoping lead time (years), cost per metre",
    )

    pit = commands.add_parser("pit", help="open-pit optimisation")
    pit_cmds = pit.add_subparsers(dest="pit_command", metavar="ACTION", required=True)
    opt = pit_cmds.add_parser("optimise", help="nested shells, pushbacks, schedule")
    opt.add_argument("project")
    opt.add_argument("model")
    opt.add_argument("grade")
    opt.add_argument(
        "--save-scenario", metavar="NAME", help="keep inputs and results as a scenario"
    )
    opt.add_argument("--price", type=float)
    opt.add_argument("--price-unit", choices=[u.value for u in PriceUnit])
    opt.add_argument("--recovery", type=float, help="fraction, e.g. 0.9")
    opt.add_argument("--nsr", action="store_true", help="GRADE is an NSR value per tonne")
    opt.add_argument("--mining-cost", type=float, required=True)
    opt.add_argument("--processing-cost", type=float, required=True)
    opt.add_argument("--selling-cost", type=float, default=0.0)
    opt.add_argument("--bench-cost", type=float, default=0.0)
    opt.add_argument("--density", default="2.7")
    opt.add_argument("--mining-recovery", type=float, default=1.0, help="fraction of ore mined")
    opt.add_argument("--dilution", type=float, default=0.0, help="zero-grade dilution fraction")
    opt.add_argument("--payable", type=float, default=1.0, help="fraction of metal paid for")
    opt.add_argument("--royalty", type=float, default=0.0, help="fraction of sales revenue")
    opt.add_argument(
        "--coproduct",
        action="append",
        default=[],
        metavar="ATTR:PRICE:UNIT:REC[:PAYABLE[:SELLING[:R2/R3]]]",
        help="further metal valued with GRADE (repeatable), e.g. ag:24:ozt:70:95",
    )
    fin = opt.add_argument_group("project cash flow (needs --plant)")
    fin.add_argument(
        "--capex", default="", metavar="T:AMOUNT;...", help="capital by period, 0 = pre-production"
    )
    fin.add_argument("--fixed-cost", type=float, default=0.0, help="fixed cost per year")
    fin.add_argument("--closure", type=float, default=0.0, help="closure cost after the last year")
    fin.add_argument("--tax", type=float, default=0.0, help="income tax rate, fraction")
    fin.add_argument("--depreciation", type=int, default=5, help="straight-line years")
    fin.add_argument("--mid-period", action="store_true", help="discount at mid-year")
    opt.add_argument("--slope", type=float, default=45.0)
    opt.add_argument("--revenue-factors", type=float, nargs="+", default=[0.5, 0.75, 1.0, 1.25])
    opt.add_argument("--final-rf", type=float, default=1.0)
    opt.add_argument("--rate", type=float, default=10e6, help="total mining t/year")
    opt.add_argument("--discount", type=float, default=0.08)
    opt.add_argument("--phase-ore", type=float, help="minimum ore tonnes per pushback")
    opt.add_argument("--rock", help="rock/air attribute (kaya)")
    opt.add_argument("--plant", type=float, help="plant capacity, ore t/year (enables limits)")
    opt.add_argument("--lag", type=int, default=2, help="bench lag between pushbacks")
    opt.add_argument("--sinking", type=int, default=6, help="max benches per pushback per year")
    opt.add_argument("--min-width", type=float, default=0.0, help="minimum mining width, m")
    opt.add_argument(
        "--route",
        action="append",
        default=[],
        metavar="NAME:RECOVERY:COST",
        help="extra process route (e.g. leach:0.6:4); repeat for each route",
    )
    opt.add_argument(
        "--route-capacity",
        type=float,
        action="append",
        default=[],
        help="ore t/year of each extra route, in --route order (with --plant)",
    )
    opt.add_argument(
        "--grade-bins",
        type=float,
        nargs="+",
        default=[],
        metavar="EDGE",
        help="feed-grade edges of the stockpile bins, ascending (with --plant)",
    )
    opt.add_argument(
        "--stockpile-capacity",
        type=float,
        action="append",
        default=[],
        help="stockpile t of each route, main route first (with --plant; default unlimited)",
    )
    opt.add_argument("--rehandle-cost", type=float, default=0.0, help="per t reclaimed")
    opt.add_argument(
        "--schedule",
        choices=["greedy", "milp"],
        default="greedy",
        help="greedy rules or NPV-maximising MILP (with --plant)",
    )
    opt.add_argument("--time-limit", type=float, default=60.0, help="MILP time limit, s")
    opt.add_argument("--mining-factor", help="attribute multiplying the mining cost (MCAF)")
    opt.add_argument("--processing-factor", help="attribute multiplying the processing cost (PCAF)")
    opt.add_argument(
        "--concentrate-grade",
        type=float,
        default=0.0,
        help="main metal fraction in the concentrate, e.g. 0.25 (enables TC and penalties)",
    )
    opt.add_argument("--treatment-charge", type=float, default=0.0, help="per concentrate tonne")
    opt.add_argument(
        "--penalty",
        action="append",
        default=[],
        metavar="ATTR:REC:LIMIT:STEP:RATE",
        help="penalty element in the concentrate, e.g. as:30:2000:1000:3; repeat",
    )
    opt.add_argument(
        "--period-years",
        default="",
        metavar="LIST",
        help="length of each period in years, e.g. '0.25*4; 1' (last repeats; with --plant)",
    )
    opt.add_argument(
        "--mining-rates",
        default="",
        metavar="LIST",
        help="mining t/year by period, e.g. '20e6*2; 30e6' (last repeats; default --rate)",
    )
    opt.add_argument(
        "--plant-rates",
        default="",
        metavar="LIST",
        help="plant ore t/year by period (ramp-up; last repeats; default --plant)",
    )
    opt.add_argument(
        "--blend",
        action="append",
        default=[],
        metavar="ATTR:MIN:MAX[:ROUTE]",
        help="feed blending target per period, e.g. grade:0.8:- or as:-:500",
    )
    opt.add_argument(
        "--best-pushbacks",
        action="store_true",
        help="group the shells into pushbacks by schedule NPV (with --plant)",
    )
    opt.add_argument("--max-pushbacks", type=int, help="at most this many pushbacks")
    opt.add_argument(
        "--sensitivity",
        nargs="*",
        choices=[i.value for i in Input],
        help="NPV sensitivity to these inputs (none listed: all; with --plant)",
    )
    opt.add_argument(
        "--changes",
        default="-20;-10;10;20",
        help="sensitivity changes in percent, e.g. --changes=-20;-10;10;20",
    )
    opt.add_argument(
        "--reoptimise", action="store_true", help="re-optimise the pit in every sensitivity case"
    )
    des = pit_cmds.add_parser("design", help="bench design around the optimised pit")
    des.add_argument("project")
    des.add_argument("model")
    des.add_argument("--face", type=float, required=True, help="bench face angle, degrees")
    des.add_argument("--height", type=float, required=True, help="bench height, m")
    des.add_argument("--berm", type=float, required=True, help="berm width, m")
    des.add_argument("--shell", type=int, help="last shell of the pit (default: all)")
    des.add_argument("--topography")
    des.add_argument("--save-surface")
    des.add_argument("--flag", help="attribute for blocks inside the design")
    des.add_argument("--dxf")
    des.add_argument("--ramp-width", type=float, help="haul road width, m (adds a spiral ramp)")
    des.add_argument("--ramp-gradient", type=float, default=0.10, help="e.g. 0.10 for 10 %%")
    des.add_argument("--ramp-exit", type=float, default=0.0, help="exit azimuth, degrees")
    des.add_argument(
        "--ramp-exits",
        default="",
        help="exit azimuths of the 2nd, 3rd... separate pit (largest first), e.g. '180;270'",
    )
    des.add_argument("--ramp-ccw", action="store_true", help="spiral counter-clockwise going down")
    des.add_argument(
        "--switchback",
        type=float,
        default=0.0,
        metavar="SPAN",
        help="switchback ramp on one wall: arc in degrees centred on the exit (0 = spiral)",
    )
    des.add_argument("--turn-length", type=float, help="flat road at each switchback, m")
    des.add_argument(
        "--bund", type=float, default=0.0, help="safety bund width on the open side of the road, m"
    )
    des.add_argument(
        "--sector",
        action="append",
        default=[],
        metavar="AZ:FACE:BERM",
        help="geotechnical sector from azimuth AZ (0 = north wall); repeat for each sector",
    )
    toe = pit_cmds.add_parser("design-toes", help="bench design expanded from closed toe strings")
    toe.add_argument("project")
    toe.add_argument("strings", help="string set with closed toe outlines (z = floor)")
    toe.add_argument("--topography", help="ground surface (else --ground)")
    toe.add_argument("--ground", type=float, help="flat ground elevation, m")
    toe.add_argument("--face", type=float, default=70.0)
    toe.add_argument("--height", type=float, default=10.0)
    toe.add_argument("--berm", type=float, default=6.0)
    toe.add_argument("--ramp-width", type=float, default=0.0, help="0 = no ramp")
    toe.add_argument("--ramp-gradient", type=float, default=0.1)
    toe.add_argument("--ramp-exit", type=float, default=0.0)
    toe.add_argument(
        "--bund", type=float, default=0.0, help="safety bund width on the open side of the road, m"
    )
    toe.add_argument("--resolution", type=float, default=2.0)
    toe.add_argument("--save", default="tasarim_taban", help="surface and string set name")
    toe.add_argument("--dxf")
    scn = pit_cmds.add_parser("scenarios", help="list, compare or delete saved pit scenarios")
    scn.add_argument("project")
    scn.add_argument("--delete", metavar="NAME")
    scn.add_argument("--csv", help="write the side-by-side comparison to a CSV file")
    per = pit_cmds.add_parser("periods", help="end-of-period surfaces from the schedule")
    per.add_argument("project")
    per.add_argument("model")
    per.add_argument("--topography")
    per.add_argument("--prefix", default="donem")
    per.add_argument("--dxf")
    res = pit_cmds.add_parser("reserves", help="ore and waste per bench between two surfaces")
    res.add_argument("project")
    res.add_argument("model")
    res.add_argument("grade")
    res.add_argument("--bottom", required=True, help="pit design (or period) surface")
    res.add_argument("--top", help="upper surface, e.g. topography (default: none)")
    res.add_argument("--cutoff", type=float, required=True)
    res.add_argument("--density", default="2.7", help="t/m3 or a density attribute")
    res.add_argument("--bench-height", type=float, help="default: block height")
    res.add_argument("--by", help="split each bench by this attribute (rock type, category)")
    res.add_argument("--json", action="store_true")
    exp = pit_cmds.add_parser("export", help="pit outlines, surface and solid to DXF")
    exp.add_argument("project")
    exp.add_argument("model")
    exp.add_argument("dxf")
    exp.add_argument("--shell", type=int, help="last shell of the pit (default: all shells)")
    exp.add_argument("--phases", action="store_true", help="one layer set per pushback")
    exp.add_argument("--topography", help="surface to complete the mined-out surface")
    exp.add_argument("--save-surface", help="store the mined-out surface under this name")
    opt.add_argument("--json", action="store_true")
    cut = pit_cmds.add_parser("cutoff", help="Lane cut-off grades per year inside the pit")
    cut.add_argument("project")
    cut.add_argument("model")
    cut.add_argument("grade")
    cut.add_argument("--price", type=float)
    cut.add_argument("--price-unit", choices=[u.value for u in PriceUnit])
    cut.add_argument("--recovery", type=float)
    cut.add_argument("--nsr", action="store_true", help="GRADE is an NSR value per tonne")
    cut.add_argument("--mining-cost", type=float, required=True)
    cut.add_argument("--processing-cost", type=float, required=True)
    cut.add_argument("--selling-cost", type=float, default=0.0)
    cut.add_argument(
        "--coproduct",
        action="append",
        default=[],
        metavar="ATTR:PRICE:UNIT:REC[:PAYABLE[:SELLING[:R2/R3]]]",
        help="further metal valued with GRADE (repeatable), e.g. ag:24:ozt:70:95",
    )
    cut.add_argument("--fixed-cost", type=float, default=0.0, help="fixed cost per year")
    cut.add_argument("--mine", type=float, required=True, help="mining capacity, t/year")
    cut.add_argument("--mill", type=float, required=True, help="plant capacity, ore t/year")
    cut.add_argument("--market", type=float, help="sales capacity, metal units/year")
    cut.add_argument("--discount", type=float, default=0.10)
    cut.add_argument("--density", default="2.7")
    cut.add_argument("--shell", type=int, help="last shell of the pit (default: all)")
    cut.add_argument("--rock", help="rock/air attribute (kaya)")
    cut.add_argument("--json", action="store_true")


def _db(project: Project) -> DrillholeDatabase:
    dbs = project.objects("drillhole_db")
    return (
        DrillholeDatabase(project, dbs[0].object_id)
        if dbs
        else DrillholeDatabase.create(project, "Sondajlar")
    )


def _source(text: str) -> tuple[str, str]:
    if "/" not in text:
        raise SystemExit("source must be table/field")
    table, field = text.split("/", 1)
    return table, field


def strings_command(args: argparse.Namespace, out: TextIO) -> int:
    with Project.open(args.project) as project:
        if args.st_command == "import":
            found = strings.read_dxf_strings(Path(args.file))
            strings.save_strings(project, args.name, found)
            out.write(f"{args.name}: {len(found)} strings\n")
            return 0
        ordered = strings.section_order(strings.load_strings(project, args.name))
        solid = strings.link_sections([s.points for s in ordered])
        save_solid(project, args.solid, solid)
        out.write(
            f"{args.solid}: {len(ordered)} sections, volume {solid.volume():,.0f} m3, "
            f"open edges {solid.open_edges()}\n"
        )
    return 0


def _exact_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_TOLERANCE,
        help=f"m: vertex merge and kernel tolerance (default {DEFAULT_TOLERANCE})",
    )
    parser.add_argument(
        "--repair", action="store_true", help="repair the inputs first (merge, orient)"
    )


def solid_command(args: argparse.Namespace, out: TextIO) -> int:
    with Project.open(args.project) as project:
        if args.solid_command == "import":
            solid = read_solid(Path(args.file))
            save_solid(project, args.name, solid)
            out.write(
                f"{args.name}: {len(solid.triangles):,} triangles, volume "
                f"{solid.volume():,.0f} m3, open edges {solid.open_edges()}\n"
            )
            return 0
        if args.solid_command in ("verify", "boolean", "cut", "join", "plane-cut", "properties"):
            return _solid_tools(project, args, out)
        model = BlockModel.open(project, args.model)
        attribute = f"dom_{args.solid}"
        n = flag_blocks(model, load_solid(project, args.solid), attribute, args.subdivisions)
        out.write(f"{attribute}: {n:,} blocks inside\n")
        if args.subdivisions > 1:
            pct = model.values(f"{attribute}_pct")
            out.write(f"{attribute}_pct: volume {pct.sum() * model.grid.block_volume:,.0f} m3\n")
    return 0


def _solid_tools(project: Project, args: argparse.Namespace, out: TextIO) -> int:
    if args.solid_command == "verify":
        r = verify(load_solid(project, args.solid))
        out.write(
            f"{args.solid}: {r.triangles:,} triangles, {r.shells} shells, "
            f"volume {r.volume:,.0f} m3, "
            f"open edges {r.open_edges}, non-manifold {r.non_manifold_edges}, degenerate "
            f"{r.degenerate}, duplicates {r.duplicates}, flipped {r.flipped_edges}: "
            + ("valid\n" if r.valid else "needs repair\n")
        )
        if args.repair:
            fixed = repair(load_solid(project, args.solid))
            save_solid(project, args.repair, fixed)
            f = verify(fixed)
            out.write(f"{args.repair}: volume {f.volume:,.0f} m3, open edges {f.open_edges}\n")
        return 0
    if args.solid_command == "properties":
        return _solid_properties(project, args, out)
    if args.solid_command == "plane-cut":
        return _plane_cut(project, args, out)
    if args.solid_command == "cut":
        cut = cut_by_surface(
            load_solid(project, args.solid),
            surfaces.load_surface(project, args.surface),
            args.tolerance,
            repair_input=args.repair,
        )
        keep, other = (cut.above, cut.below) if args.above else (cut.below, cut.above)
        if keep is None:
            raise SolidError("nothing of the solid is on that side of the surface")
        _store_solid(project, args.name, keep, out)
        if args.other:
            if other is None:
                out.write(f"{args.other}: not stored, the other side is empty\n")
            else:
                _store_solid(project, args.other, other, out)
        out.write(
            f"below {cut.volume_below:,.3f} m3, above {cut.volume_above:,.3f} m3, "
            f"outside the surface footprint {cut.volume_outside:,.3f} m3\n"
        )
        return 0
    if args.solid_command == "join":
        result = union_all(
            [load_solid(project, n) for n in args.solids], args.tolerance, repair_inputs=args.repair
        )
    else:
        result = boolean(
            load_solid(project, args.a),
            load_solid(project, args.b),
            Boolean(args.op),
            args.tolerance,
            repair_inputs=args.repair,
        )
    _store_solid(project, args.name, result, out)
    return 0


def _store_solid(project: Project, name: str, solid: Solid, out: TextIO) -> None:
    save_solid(project, name, solid)
    p = solid_properties(solid)
    out.write(
        f"{name}: {len(solid.triangles):,} triangles, {len(p.shell_volumes)} shells, "
        f"volume {p.volume:,.3f} m3, area {p.area:,.3f} m2\n"
    )


def _plane_cut(project: Project, args: argparse.Namespace, out: TextIO) -> int:
    normal = plane_normal(*args.dip) if args.dip else np.asarray(args.normal, np.float64)
    cut = cut_by_plane(
        load_solid(project, args.solid),
        np.asarray(args.point, np.float64),
        normal,
        args.tolerance,
        repair_input=args.repair,
    )
    out.write(
        f"upper {cut.volume_upper:,.3f} m3, lower {cut.volume_lower:,.3f} m3, section "
        f"{cut.section_area:,.3f} m2 in {len(cut.section)} rings\n"
    )
    for name, piece in ((args.upper, cut.upper), (args.lower, cut.lower)):
        if name and piece is not None:
            _store_solid(project, name, piece, out)
        elif name:
            out.write(f"{name}: not stored, that side is empty\n")
    if args.section and cut.section:
        strings.save_strings(
            project, args.section, [strings.String(r, closed=True) for r in cut.section]
        )
        out.write(f"{args.section}: {len(cut.section)} section rings\n")
    return 0


def _solid_properties(project: Project, args: argparse.Namespace, out: TextIO) -> int:
    out.write(
        "solid,triangles,shells,closed,volume_m3,area_m2,cx,cy,cz,xmin,ymin,zmin,xmax,ymax,zmax"
    )
    out.write(",tonnes\n" if args.density else "\n")
    for name in args.solids:
        s = load_solid(project, name)
        p = solid_properties(s)
        row = [name, f"{len(s.triangles)}", f"{len(p.shell_volumes)}", "yes" if p.closed else "no"]
        row += [f"{p.volume:.3f}", f"{p.area:.3f}"]
        row += [f"{v:.3f}" for v in (*p.centroid, *p.lower, *p.upper)]
        if args.density:
            row.append(f"{p.volume * args.density:.3f}")
        out.write(",".join(row) + "\n")
    return 0


def geo_command(args: argparse.Namespace, out: TextIO) -> int:
    with Project.open(args.project) as project:
        data = interval_contacts(
            _db(project),
            *_source(args.source),
            threshold=args.threshold,
            codes=tuple(args.codes),
            max_distance=args.max_distance,
        )
        r = model_domain(
            BlockModel.open(project, args.model),
            data,
            args.name,
            anisotropy=Ellipsoid(*args.anisotropy) if args.anisotropy else None,
            smoothing=args.smoothing,
        )
        save_solid(project, args.name, r.solid)
        out.write(
            f"{args.name}: {data.contacts} contacts, volume {r.solid.volume():,.0f} m3, "
            f"open edges {r.solid.open_edges()}, {r.blocks_inside} blocks inside "
            f"(dom_{args.name}, imp_{args.name})\n"
        )
    return 0


def plot_command(args: argparse.Namespace, out: TextIO) -> int:
    with Project.open(args.project) as project:
        spec = SectionSpec(
            "xyz".index(args.axis),
            args.at,
            args.width,
            model=args.model,
            attribute=args.attribute,
            drill=_source(args.drill) if args.drill else None,
            surfaces=tuple(args.surface),
            solids=tuple(args.solid),
            title=args.title,
        )
        r = section_plot(project, spec, Path(args.out))
        out.write(
            f"{args.out}: {r.blocks} blocks, {r.holes} holes, {r.samples} samples, "
            f"surfaces {r.surface_lines}, solids {r.solid_segments}\n"
        )
    return 0


def omf_command(args: argparse.Namespace, out: TextIO) -> int:
    with Project.open(args.project) as project:
        if args.omf_command == "export":
            report = export_omf(
                project,
                Path(args.path),
                block_models=args.model,
                surfaces=args.surface,
                solids=args.solid,
                strings=args.strings,
                drillholes=not args.no_holes,
            )
        else:
            report = import_omf(project, Path(args.path))
    for line in report.written:
        out.write(f"ok: {line}\n")
    for line in report.skipped:
        out.write(f"skipped: {line}\n")
    return 0


def haul_command(args: argparse.Namespace, out: TextIO) -> int:
    with Project.open(args.project) as project:
        net = RoadNetwork(strings.load_strings(project, args.roads), args.snap)
        r = net.route(tuple(args.start), tuple(args.end), args.ramp_grade)
        if args.save:
            strings.save_strings(project, args.save, [strings.String(r.points, False)])
    out.write(
        f"route {r.length:,.0f} m (ramp {r.ramp_m:,.0f} m, flat {r.flat_m:,.0f} m), "
        f"climb {r.climb:,.1f} m, descent {r.descent:,.1f} m; "
        f"start {r.snap_start:,.1f} m and end {r.snap_end:,.1f} m off the network\n"
    )
    return 0


def gc_command(args: argparse.Namespace, out: TextIO) -> int:
    with Project.open(args.project) as project:
        rings = [s.points for s in strings.load_strings(project, args.outline) if s.closed]
        if not rings:
            raise GradeControlError(f"{args.outline!r} holds no closed outline")
        gc = grade_control(
            rings[0],
            read_holes_csv(Path(args.holes), args.grade),
            tuple(sorted(args.cutoff)),
            bench_height=args.bench_height,
            density=args.density,
            cell=args.cell,
            radius=args.radius,
            smu=args.smu,
        )
        lines = [Polyline(f"GC_CLASS_{c}", p, True) for c, p in gc.lines]
        if args.save:
            found = [strings.String(p.points, True, p.layer) for p in lines]
            strings.save_strings(project, args.save, found)
        if args.dxf:
            write_dxf(Path(args.dxf), lines)
    out.write(
        f"{'class':>5} {'area m2':>10} {'tonnes':>12} {'grade':>8} {'ideal t':>12} {'polys':>5}\n"
    )
    for r in gc.rows:
        grade = f"{r.grade:8.3f}" if math.isfinite(r.grade) else f"{'-':>8}"
        out.write(
            f"{r.cls:5d} {r.area:10,.0f} {r.tonnes:12,.0f} {grade} {r.ideal_tonnes:12,.0f} "
            f"{r.polygons:5d}\n"
        )
    out.write(
        f"ore loss {gc.ore_loss_t:,.0f} t, dilution {gc.dilution_t:,.0f} t, "
        f"misrouted ore {gc.misrouted_t:,.0f} t\n"
    )
    return 0


def decline_command(args: argparse.Namespace, out: TextIO) -> int:
    with Project.open(args.project) as project:
        design = DeclineDesign(
            args.gradient,
            args.radius,
            args.standoff,
            args.drive[0],
            args.drive[1],
            args.density,
            not args.anticlockwise,
            not args.no_drives,
        )
        dev = development_from_model(
            BlockModel.open(project, args.model),
            (args.portal[0], args.portal[1], args.portal[2]),
            design,
            ore_attribute=args.ore,
            level_interval=args.level_interval,
            levels=args.levels,
            dxf=Path(args.dxf) if args.dxf else None,
            project=project,
            save_as=args.save,
        )
        for a in dev.accesses:
            out.write(
                f"level {a.elevation:.1f}: crosscut {a.length:,.0f} m, "
                f"ore drive {a.drive_length:,.0f} m\n"
            )
        out.write(
            f"decline {dev.decline_length:,.0f} m, crosscuts {dev.crosscut_length:,.0f} m, "
            f"ore drives {dev.drive_length:,.0f} m, "
            f"total {dev.total_length:,.0f} m, {dev.volume:,.0f} m3, {dev.tonnes:,.0f} t\n"
        )
        if args.schedule:
            d_rate, l_rate, crews, lead, cost = args.schedule
            ds = schedule_development(dev, DevRates(d_rate, l_rate, int(crews), lead, cost))
            for lv in ds.levels:
                out.write(
                    f"level {lv.elevation:.1f}: decline arrives {lv.reached:.2f} y, "
                    f"developed {lv.start:.2f}-{lv.finish:.2f} y, ready {lv.ready:.2f} y\n"
                )
            for y in ds.years:
                out.write(
                    f"year {y.year}: decline {y.decline_m:,.0f} m, levels {y.level_m:,.0f} m, "
                    f"cost {y.cost:,.0f}\n"
                )
    return 0


def ug_command(args: argparse.Namespace, out: TextIO) -> int:
    with Project.open(args.project) as project:
        r = stopes_from_model(
            BlockModel.open(project, args.model),
            args.grade,
            tuple(args.size),
            args.cutoff,
            density=_density(args.density),
            rock_attribute=args.rock,
            dxf=Path(args.dxf) if args.dxf else None,
        )
        tonnes = sum(s.tonnes for s in r.stopes)
        metal = sum(s.metal for s in r.stopes)
        out.write(
            f"envelope {r.envelope_tonnes:,.0f} t at {r.envelope_grade:.4g}; "
            f"{len(r.stopes)} stopes {tonnes:,.0f} t at {metal / tonnes if tonnes else 0:.4g}\n"
        )
    return 0


def drillholes_command(args: argparse.Namespace, out: TextIO) -> int:
    with Project.open(args.project) as project:
        db = _db(project)
        if args.dh_command == "import":
            for r in import_folder(db, Path(args.folder)):
                out.write(f"{r.table.name}: {r.table.role.value}, {r.table.rows} rows\n")
            return 0
        if args.dh_command == "validate":
            report = validate(db)
            out.write(
                f"{len(report.holes)} usable holes, "
                f"{report.count(severity=Severity.ERROR)} errors, "
                f"{report.count(severity=Severity.WARNING)} warnings\n"
            )
            return 0
        result = composite_table(
            db,
            args.table,
            args.fields,
            args.length,
            domain_field=args.domain,
            min_coverage=args.min_coverage,
            report=validate(db),
        )
        name = f"{args.table}_komp_{args.length:g}m"
        save_composites(db, name, result, args.table, args.fields)
        out.write(f"{result.table.num_rows} composites written to {name}\n")
        return 0


def _surface_import(project: Project, args: argparse.Namespace, out: TextIO) -> None:
    lines = [st.points for name in args.breaklines for st in strings.load_strings(project, name)]
    rings = (
        [st.points for st in strings.load_strings(project, args.boundary) if st.closed]
        if args.boundary
        else []
    )
    path = Path(args.file)
    limits = {"tolerance": args.tolerance, "z_tolerance": args.z_tolerance}
    if path.suffix.lower() == ".dxf":
        layers = surfaces.DxfSurfaceLayers(
            args.points_layer, args.breakline_layer, args.boundary_layer
        )
        if lines or rings:
            raise SystemExit("with a DXF, give breaklines and boundary as DXF layers")
        s, report = surfaces.read_dxf_surface(path, layers, max_edge=args.max_edge, **limits)
    else:
        points = surfaces.read_points_csv(path).points
        s, report = surfaces.build_surface(points, lines, rings, max_edge=args.max_edge, **limits)
    surfaces.save_surface(project, args.name, s)
    out.write(
        f"surface {args.name}: {len(s.points)} points, {report.triangles} triangles; "
        f"{report.breakline_vertices} breakline vertices, {report.inserted} inserted, "
        f"{report.crossings_split} crossings split, {report.duplicates_merged} duplicates "
        f"merged ({report.elevation_conflicts} with different z), "
        f"{report.points_on_breaklines} spot points on breaklines dropped\n"
    )


def _surface_volume(project: Project, args: argparse.Namespace, out: TextIO) -> None:
    upper = surfaces.load_surface(project, args.upper)
    if (args.lower is None) == (args.level is None):
        raise SystemExit("give either a lower surface or --level")
    lower: surfaces.Surface | float = (
        surfaces.load_surface(project, args.lower) if args.lower else float(args.level)
    )
    limit = (
        [st.points[:, :2] for st in strings.load_strings(project, args.limit) if st.closed]
        if args.limit
        else []
    )
    if args.method == "triangle":
        reports = [volumes.triangle_volume(upper, lower, limit=limit)]
    elif args.method == "grid":
        if args.cell is None:
            raise SystemExit("the grid method needs --cell")
        reports = [volumes.grid_volume(upper, lower, args.cell, limit=limit)]
    else:
        reports = _section_reports(project, upper, lower, limit, args)
    for v in reports:
        line = (
            f"{v.method}: cut {v.cut:,.1f} m3, fill {v.fill:,.1f} m3, net {v.net:,.1f} m3, "
            f"gross {v.gross:,.1f} m3"
        )
        if math.isfinite(v.area):
            line += f" over {v.area:,.1f} m2"
        if args.density is not None:
            ct, ft = v.tonnes(args.density)
            line += f"; {ct:,.0f} t cut, {ft:,.0f} t fill at {args.density:g} t/m3"
        out.write(line + "\n")
    if args.grid_csv:
        if args.cell is None:
            raise SystemExit("--grid-csv needs --cell")
        grid = volumes.thickness_grid(upper, lower, args.cell, limit=limit)
        _write_grid_csv(Path(args.grid_csv), grid)


def _section_reports(
    project: Project,
    upper: surfaces.Surface,
    lower: surfaces.Surface | float,
    limit: list[npt.NDArray[np.float64]],
    args: argparse.Namespace,
) -> list[volumes.VolumeReport]:
    if args.axis is None or args.interval is None or args.half_width is None:
        raise SystemExit("the sections method needs --axis, --interval and --half-width")
    if limit:
        raise SystemExit("--limit is not used by the sections method")
    axis = strings.load_strings(project, args.axis)[0].points
    sec = volumes.section_volumes(upper, lower, axis, args.interval, args.half_width)
    if args.sections_csv:
        _write_sections_csv(Path(args.sections_csv), sec)
    return [sec.total("end_area"), sec.total("prismoidal")]


def _write_grid_csv(path: Path, g: volumes.ThicknessGrid) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["x", "y", "thickness_m"])
        for i, x in enumerate(g.x):
            for j, y in enumerate(g.y):
                if math.isfinite(g.dz[i, j]):
                    w.writerow([f"{x:.3f}", f"{y:.3f}", f"{g.dz[i, j]:.3f}"])


def _write_sections_csv(path: Path, sec: volumes.SectionReport) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["station_m", "cut_area_m2", "fill_area_m2"])
        for r in sec.sections:
            w.writerow([f"{r.station:.3f}", f"{r.cut_area:.3f}", f"{r.fill_area:.3f}"])
        w.writerow([])
        w.writerow(
            [
                "from_m",
                "to_m",
                "mid_cut_area_m2",
                "mid_fill_area_m2",
                "cut_end_area_m3",
                "fill_end_area_m3",
                "cut_prismoidal_m3",
                "fill_prismoidal_m3",
            ]
        )
        for i in sec.intervals:
            w.writerow(
                [
                    f"{v:.3f}"
                    for v in (
                        i.start,
                        i.end,
                        i.mid_cut_area,
                        i.mid_fill_area,
                        i.cut_end_area,
                        i.fill_end_area,
                        i.cut_prismoidal,
                        i.fill_prismoidal,
                    )
                ]
            )


def surface_command(args: argparse.Namespace, out: TextIO) -> int:
    with Project.open(args.project) as project:
        if cli_surfacetools.run(project, args, out):
            pass
        elif args.sf_command == "import":
            _surface_import(project, args, out)
        elif args.sf_command == "clip":
            rings = [st.points for st in strings.load_strings(project, args.boundary) if st.closed]
            clipped = surfaces.clip_surface(surfaces.load_surface(project, args.surface), rings)
            surfaces.save_surface(project, args.save, clipped)
            out.write(f"surface {args.save}: {len(clipped.triangles())} triangles\n")
        elif args.sf_command == "volume":
            _surface_volume(project, args, out)
        elif args.sf_command == "from-collars":
            db = _db(project)
            geo = hole_geometry(db, validate(db))
            s = surfaces.Surface(np.array([g.collar for g in geo.values()]))
            surfaces.save_surface(project, args.name, s)
            out.write(f"surface {args.name}: {len(s.points)} collars\n")
        else:
            model = BlockModel.open(project, args.model)
            rock, outside = surfaces.flag_below(model, surfaces.load_surface(project, args.surface))
            out.write(
                f"kaya: {rock} rock blocks of {model.grid.blocks}; {outside} columns outside\n"
            )
    return 0


def _search_pass(search: Search, spec: str | tuple[str, str]) -> Search:
    """A later pass: ``("factor", "F:MIN")`` scales the first ellipsoid;
    ``("ellipsoid", "MAJOR SEMI MINOR AZ DIP RAKE MIN MAX")`` is a pass with
    its own ellipsoid and sample counts (hole and sector limits are kept)."""
    if isinstance(spec, tuple):
        kind, spec = spec
        if kind == "ellipsoid":
            return _ellipsoid_pass(search, spec)
    try:
        factor_text, min_text = spec.split(":")
        factor, min_samples = float(factor_text), int(min_text)
    except ValueError as exc:
        raise BlockModelError(f"--pass expects FACTOR:MIN_SAMPLES, got {spec!r}") from exc
    return search.expanded(factor, min(min_samples, search.max_samples))


def _ellipsoid_pass(search: Search, spec: str) -> Search:
    try:
        v = [float(t) for t in spec.replace(",", " ").split()]
        if len(v) != 8:
            raise ValueError
        r = sorted(v[:3], reverse=True)
        ell = Ellipsoid(r[0], r[1], r[2], v[3], v[4], v[5])
        min_samples, max_samples = int(v[6]), int(v[7])
    except ValueError as exc:
        raise BlockModelError(
            f"--pass-ellipsoid expects 'MAJOR SEMI MINOR AZ DIP RAKE MIN MAX', got {spec!r}"
        ) from exc
    return replace(search, ellipsoid=ell, min_samples=min_samples, max_samples=max_samples)


def _bm_swath(project: Project, model: BlockModel, args: argparse.Namespace, out: TextIO) -> int:
    samples = interval_samples(_db(project), *_source(args.source))
    rows = swath(samples, model, args.attribute, "xyz".index(args.axis), args.width)
    if args.json:
        json.dump([r.__dict__ for r in rows], out, indent=2)
        out.write("\n")
        return 0
    out.write(f"{'centre':>10} {'samples':>8} {'mean':>10} {'blocks':>8} {'estimate':>10}\n")
    for r in rows:
        out.write(
            f"{r.centre:10.1f} {r.samples:8d} {r.sample_mean:10.4g} "
            f"{r.blocks:8d} {r.block_mean:10.4g}\n"
        )
    return 0


def _bm_derive(project: Project, model: BlockModel, args: argparse.Namespace, out: TextIO) -> int:
    if args.bm_command == "swath":
        return _bm_swath(project, model, args, out)
    if args.bm_command == "reblock":
        new = reblock(
            project, model, args.name, tuple(args.factors), density=_density(args.density)
        )
        out.write(f"{args.name}: {new.grid.count} blocks of {new.grid.size}\n")
        return 0
    if args.bm_command == "calc":
        values = calculate(model, args.attribute, args.expression, args.unit)
        known = int(np.isfinite(values).sum())
        out.write(f"{args.attribute}: {known} values, {values.size - known} missing\n")
        return 0
    if args.bm_command == "classify":
        n = len(args.distance)
        kv = args.kv or [0.0] * n
        if len(args.samples) != n or len(kv) != n:
            raise BlockModelError("give one --distance, --samples (and --kv) per category")
        passes = args.max_pass or [0] * n
        slopes = args.min_slope or [0.0] * n
        if any(len(x) != n for x in (args.samples, kv, passes, slopes)):
            raise BlockModelError(
                "give one --distance, --samples (and --kv, --max-pass, --min-slope) per category"
            )
        criteria = [
            Criteria(d, k, v if v > 0 else None, p if p > 0 else None, s if s > 0 else None)
            for d, k, v, p, s in zip(args.distance, args.samples, kv, passes, slopes, strict=True)
        ]
        counts = classify(model, args.attribute, criteria)
        for cat, count in counts.items():
            out.write(f"category {cat}: {count} blocks\n")
        out.write("note: not a JORC/NI 43-101 classification; needs a Competent Person\n")
        return 0
    raise AssertionError(args.bm_command)


def _bm_estimate(project: Project, model: BlockModel, args: argparse.Namespace, out: TextIO) -> int:
    samples = interval_samples(_db(project), *_source(args.source))
    r = args.radius * 3 if len(args.radius) == 1 else args.radius
    r = sorted(r, reverse=True)
    search = Search(
        Ellipsoid(r[0], r[1], r[2], *args.angles), args.min, args.max, args.per_hole,
        sectors=args.sectors, max_per_sector=args.per_sector, min_sectors=args.min_sectors,
    )  # fmt: skip
    passes = [search] + [_search_pass(search, spec) for spec in args.passes]
    variogram = load_variograms(project).get(args.variogram) if args.variogram else None
    mask = model.values("kaya") > 0.5 if args.rock_only else None
    missed = estimate_blocks(
        model,
        samples,
        args.attribute,
        method=METHODS[args.method],
        search=passes,
        variogram=variogram,
        power=args.power,
        mean=args.mean,
        mask=mask,
        top_cut=args.top_cut,
        local_mean=args.local_mean,
    )
    out.write(f"{args.attribute}: estimated; {missed} blocks without enough samples\n")
    pass_attr = f"{args.attribute}_pass"
    if len(passes) > 1:
        # reopen: the estimate stored new metadata, the open handle is stale
        pass_no = BlockModel.open(project, args.model).values(pass_attr)
        for number in range(1, len(passes) + 1):
            out.write(f"pass {number}: {int(np.sum(pass_no == number))} blocks\n")
        out.write(f"not estimated: {int(np.sum(np.isnan(pass_no)))} blocks\n")
    return 0


def bm_command(args: argparse.Namespace, out: TextIO) -> int:
    with Project.open(args.project) as project:
        if args.bm_command == "create":
            samples = interval_samples(_db(project), *_source(args.source))
            grid = Grid.covering(samples.xyz, tuple(args.size), args.padding, args.azimuth)
            BlockModel.create(project, args.name, grid)
            turned = f", azimuth {grid.azimuth:g}" if grid.rotated else ""
            out.write(
                f"{args.name}: {grid.count} = {grid.blocks} blocks, origin {grid.origin}{turned}\n"
            )
            return 0
        if args.bm_command == "import":
            imported = import_block_csv(
                project,
                Path(args.file),
                args.name,
                units=parse_units(args.units),
                azimuth=args.azimuth,
            )
            out.write(
                f"{args.name}: {imported.rows} rows -> {imported.model.grid.count}, "
                f"{imported.blocks_filled} blocks, "
                f"{imported.merged_rows} merged sub-blocks; "
                f"attributes {', '.join(imported.attributes)}\n"
            )
            return 0
        if args.bm_command == "variogram":
            samples = interval_samples(_db(project), *_source(args.source))
            exp = experimental(samples.xyz, samples.values, args.lag, args.nlags)
            fitted = fit_spherical(exp)
            for h, g, n in zip(exp.mean_distance, exp.gamma, exp.pairs, strict=True):
                out.write(f"lag {h:9.2f}  gamma {g:12.6g}  pairs {n}\n")
            s = fitted.structures[0]
            out.write(
                f"fit: nugget {fitted.nugget:.6g}, sill {s.sill:.6g}, range {s.ranges.major:.2f}\n"
            )
            if args.save:
                save_variogram(project, args.save, fitted, {"data": args.source, "lag": args.lag})
                out.write(f"saved variogram {args.save}\n")
            return 0
        model = BlockModel.open(project, args.model)
        if args.bm_command == "estimate":
            return _bm_estimate(project, model, args, out)
        if args.bm_command in ("calc", "classify", "reblock", "swath"):
            return _bm_derive(project, model, args, out)
        density: float | str = _density(args.density)
        mask = None
        if args.filter:
            f = model.values(args.filter[0])
            mask = np.isfinite(f) & (f >= float(args.filter[1])) & (f <= float(args.filter[2]))
        weight = model.values(args.weight) if args.weight else None
        gt = model.grade_tonnage(
            args.attribute, args.cutoffs, density=density, mask=mask, weight=weight
        )
        if args.json:
            json.dump([r.__dict__ for r in gt.rows], out, indent=2)
            out.write("\n")
        else:
            out.write(
                f"{'cutoff':>10} {'tonnes':>14} {'grade':>10} {'metal':>14} ({gt.metal_unit})\n"
            )
            for row in gt.rows:
                out.write(
                    f"{row.cutoff:10.4g} {row.tonnes:14,.0f} {row.grade:10.4g} {row.metal:14,.1f}\n"
                )
            out.write(f"unestimated blocks excluded: {gt.unestimated_blocks}\n")
        return 0


def _density(text: str) -> float | str:
    try:
        return float(text)
    except ValueError:
        return text


def pit_export(project: Project, args: argparse.Namespace, out: TextIO) -> int:
    e = export_pit(
        project,
        BlockModel.open(project, args.model),
        Path(args.dxf),
        last_shell=args.shell,
        phases=args.phases,
        topography=args.topography,
        save_surface=args.save_surface,
    )
    out.write(
        f"pit to shell {e.last_shell}: {e.blocks} blocks, solid {e.volume:,.0f} m3, "
        f"{e.outlines} outlines -> {args.dxf}\n"
    )
    return 0


def pit_design(project: Project, args: argparse.Namespace, out: TextIO) -> int:
    geometry = BenchGeometry(args.face, args.height, args.berm)
    r = design_from_model(
        project,
        BlockModel.open(project, args.model),
        geometry,
        last_shell=args.shell,
        topography=args.topography,
        save_surface=args.save_surface,
        flag_attribute=args.flag,
        dxf=Path(args.dxf) if args.dxf else None,
        ramp=Ramp(
            args.ramp_width,
            args.ramp_gradient,
            args.ramp_exit,
            not args.ramp_ccw,
            args.switchback,
            args.turn_length,
            parse_exits(args.ramp_exits),
            bund=args.bund,
        )
        if args.ramp_width
        else None,
        sectors=parse_sectors(";".join(args.sector), args.height),
    )
    for s in r.pit.sectors:
        out.write(
            f"sector from {s.azimuth % 360.0:.0f} deg: face {s.geometry.face_angle:g}, "
            f"berm {s.geometry.berm:g}, overall {s.geometry.overall_angle:.1f} deg\n"
        )
    if r.pit.pits > 1 or r.pit.bottoms > 1:
        out.write(f"separate pits {r.pit.pits}, pit bottoms {r.pit.bottoms}\n")
    for k, road in enumerate(r.pit.ramps, 1):
        length = float(np.linalg.norm(np.diff(road, axis=0), axis=1).sum())
        out.write(f"ramp {k}: {length:,.0f} m from {road[0, 2]:.1f} to {road[-1, 2]:.1f}\n")
    if r.pit.pits_without_ramp:
        out.write(f"pits too small for the ramp (no road): {r.pit.pits_without_ramp}\n")
    out.write(
        f"overall slope {geometry.overall_angle:.1f} deg; volume {r.pit.volume():,.0f} m3; "
        f"blocks {r.shell_blocks} in shell, {r.design_blocks} in design; "
        f"value {r.shell_value:,.0f} -> {r.design_value:,.0f}\n"
    )
    outside = r.pit.volume(outside_model_only=True)
    if outside > 0:
        out.write(f"warning: {outside:,.0f} m3 of the design lies outside the block model\n")
    if r.pit.reaches_edge:
        out.write("warning: the design reaches the edge of the model area\n")
    return 0


def _write_routes(result: PitResult, econ: Economics, final: int, out: TextIO) -> None:
    for p, metal in zip(econ.coproducts, result.rows[final - 1].coproduct_metal, strict=True):
        out.write(f"co-product {p.attribute}: {metal:,.1f} {p.price_unit.value} recovered\n")
    if econ.routes:
        for name, feed_t, metal in route_tonnes(result, econ, final):
            out.write(f"route {name}: {feed_t:,.0f} t feed, {metal:,.1f} metal\n")


def pit_command(args: argparse.Namespace, out: TextIO) -> int:  # noqa: PLR0911 - dispatch
    with Project.open(args.project) as project:
        if args.pit_command == "export":
            return pit_export(project, args, out)
        if args.pit_command == "design":
            return pit_design(project, args, out)
        if args.pit_command == "cutoff":
            return pit_cutoff(project, args, out)
        if args.pit_command == "reserves":
            return pit_reserves(project, args, out)
        if args.pit_command == "design-toes":
            return pit_design_toes(project, args, out)
        if args.pit_command == "scenarios":
            if args.delete:
                delete_scenario(project, args.delete)
            scenarios = list_scenarios(project)
            if args.csv:
                write_comparison(Path(args.csv), scenarios)
            for row in comparison(scenarios):
                out.write(" | ".join(f"{c:>18}" for c in row) + "\n")
            return 0
        if args.pit_command == "periods":
            ends = period_surfaces(
                project,
                BlockModel.open(project, args.model),
                topography=args.topography,
                prefix=args.prefix,
                dxf=Path(args.dxf) if args.dxf else None,
            )
            for e in ends:
                out.write(f"{e.name}: {e.blocks} blocks (cumulative {e.cumulative_blocks})\n")
            return 0
        return pit_optimise(project, args, out)


def _save_scenario(  # noqa: PLR0913, PLR0917 - the parts of one study
    project: Project,
    args: argparse.Namespace,
    result: PitResult,
    final: int,
    phase: npt.NDArray[np.int64],
    sched: Schedule | ConstrainedSchedule,
    flow: CashFlow | None,
) -> None:
    if not args.save_scenario:
        return
    inputs = {k: v for k, v in vars(args).items() if k not in ("func", "project")}
    save_scenario(
        project,
        Scenario(
            args.save_scenario,
            datetime.now(UTC).isoformat(timespec="seconds"),
            args.model,
            json.loads(json.dumps(inputs, default=str)),
            results_of(
                result,
                final,
                int(phase.max()) if phase.size else 0,
                sched if isinstance(sched, ConstrainedSchedule) else None,
                flow,
            ),
        ),
    )


def pit_optimise(project: Project, args: argparse.Namespace, out: TextIO) -> int:
    model = BlockModel.open(project, args.model)
    if not args.nsr and None in (args.price, args.price_unit, args.recovery):
        raise PitOptError("--price, --price-unit and --recovery are required without --nsr")
    econ = Economics(
        args.price or 1.0,
        PriceUnit(args.price_unit or "t"),
        args.recovery or 1.0,
        args.mining_cost,
        args.processing_cost,
        args.selling_cost,
        args.bench_cost,
        _density(args.density),
        args.mining_recovery,
        args.dilution,
        args.nsr,
        parse_routes(";".join(args.route)),
        args.payable,
        args.royalty,
        parse_products(";".join(args.coproduct)),
        mining_factor=args.mining_factor or "",
        processing_factor=args.processing_factor or "",
        concentrate_grade=args.concentrate_grade,
        treatment_charge=args.treatment_charge,
        penalties=parse_penalties(";".join(args.penalty)),
    )
    terms = FinancialTerms(
        parse_capital(args.capex),
        args.fixed_cost,
        args.closure,
        args.tax,
        args.depreciation,
        args.discount,
        args.mid_period,
        args.royalty,
    )
    financial = bool(terms.capital or args.fixed_cost or args.closure or args.tax)
    if financial and not args.plant:
        raise PitOptError("the project cash flow needs the constrained schedule: give --plant")
    slope = SlopeProfile(args.slope)
    factors = sorted(set(args.revenue_factors) | {args.final_rf})
    result = optimise_pit(
        model,
        args.grade,
        econ,
        slope,
        factors,
        mining_rate=args.rate,
        discount_rate=args.discount,
        rock_attribute=args.rock,
    )
    final = factors.index(args.final_rf) + 1
    phase_ore = args.phase_ore or max(result.rows[final - 1].ore_t / 3, 1.0)
    limits = _limits(args, model)
    if limits is not None and args.best_pushbacks:
        choice = best_pushbacks(
            result, final, limits, min_ore_t=phase_ore, max_pushbacks=args.max_pushbacks
        )
        phase = choice.phase
        sys.stderr.write(
            f"pushbacks by NPV: shells grouped at {list(choice.boundaries)} "
            f"({choice.evaluations} designs, {'all' if choice.exhaustive else 'local search'}); "
            f"NPV {choice.start_npv:,.0f} -> {choice.npv:,.0f}\n"
        )
    else:
        phase = pushbacks(result, final, phase_ore)
    if args.min_width > 0:
        phase = apply_mining_width(model.grid, phase, slope, args.min_width).phase
    sched: Schedule | ConstrainedSchedule
    flow: CashFlow | None = None
    sens: Sensitivity | None = None
    if limits is not None:
        if args.schedule == "milp":
            sched = schedule_optimised(result, phase, limits, time_limit=args.time_limit)
        else:
            sched = schedule_constrained(result, phase, limits)
        flow = cash_flow(sched.rows, terms)
        if args.sensitivity is not None:
            plan = Plan(
                model,
                args.grade,
                econ,
                slope,
                limits,
                terms,
                tuple(factors),
                args.final_rf,
                phase_ore,
                args.min_width,
                args.rock,
            )
            sens = sensitivity(
                plan,
                [Input(i) for i in args.sensitivity] or tuple(Input),
                parse_changes(args.changes),
                reoptimise=args.reoptimise,
                base=(result, phase),
            )
    else:
        sched = schedule(result, phase, args.rate, args.discount)
    store(model, result, econ, slope, phase, sched)
    _save_scenario(project, args, result, final, phase, sched, flow)
    edge = edge_blocks(model.grid, result.shell > 0)
    if edge:
        sys.stderr.write(
            f"warning: the largest shell touches the model side with {edge} blocks; "
            "it may be truncated (create the model with padding)\n"
        )
    if args.json:
        json.dump(_optimise_json(result, sched, flow, sens), out, indent=2)
        out.write("\n")
        return 0
    _write_optimise(result, econ, final, phase, sched, flow, sens, out)
    return 0


def _limits(args: argparse.Namespace, model: BlockModel) -> Limits | None:
    """Schedule limits when a plant capacity is given; options that need them otherwise fail."""
    blends = parse_blends(";".join(args.blend))
    needs = {
        "--schedule milp": args.schedule == "milp",
        "--period-years": bool(args.period_years),
        "--sensitivity": args.sensitivity is not None,
        "--best-pushbacks": args.best_pushbacks,
    }
    if not args.plant:
        for option, used in needs.items():
            if used:
                raise PitOptError(f"{option} needs the constrained schedule: give --plant")
        return None
    return Limits(
        args.rate,
        args.plant,
        args.lag,
        args.sinking,
        args.discount,
        route_capacities=tuple(args.route_capacity),
        grade_bins=tuple(args.grade_bins),
        stockpile_capacities=tuple(args.stockpile_capacity),
        rehandle_cost=args.rehandle_cost,
        period_years=parse_periods(args.period_years),
        mining_rates=parse_periods(args.mining_rates),
        plant_rates=parse_periods(args.plant_rates),
        blends=resolve_blends(blends, model.values),
    )


def _optimise_json(
    result: PitResult,
    sched: Schedule | ConstrainedSchedule,
    flow: CashFlow | None,
    sens: Sensitivity | None,
) -> dict[str, object]:
    return {
        "shells": [r.__dict__ for r in result.rows],
        "schedule": [p.__dict__ for p in sched.rows],
        "npv": sched.npv,
        **(
            {
                "cash_flow": [r.__dict__ for r in flow.rows],
                "project": {
                    "npv": flow.npv,
                    "irr": _finite(flow.irr()),
                    "payback": _finite(flow.payback()),
                    "undiscounted": flow.undiscounted,
                },
            }
            if flow is not None
            else {}
        ),
        **({"sensitivity": _sensitivity_json(sens)} if sens is not None else {}),
        **(
            {
                "milp": {
                    "method": sched.method,
                    "status": sched.status,
                    "mip_gap": _finite(sched.mip_gap),
                    "greedy_npv": sched.greedy_npv,
                }
            }
            if isinstance(sched, OptimisedSchedule)
            else {}
        ),
    }


def _write_optimise(  # noqa: PLR0913, PLR0917 - the parts of one report
    result: PitResult,
    econ: Economics,
    final: int,
    phase: npt.NDArray[np.int64],
    sched: Schedule | ConstrainedSchedule,
    flow: CashFlow | None,
    sens: Sensitivity | None,
    out: TextIO,
) -> None:
    out.write(
        f"{'shell':>5} {'RF':>5} {'ore t':>14} {'waste t':>14} {'best NPV':>14} {'worst NPV':>14}\n"
    )
    for r in result.rows:
        out.write(
            f"{r.shell:5d} {r.revenue_factor:5.2f} {r.ore_t:14,.0f} {r.waste_t:14,.0f} "
            f"{r.best_npv:14,.0f} {r.worst_npv:14,.0f}\n"
        )
    _write_routes(result, econ, final, out)
    out.write(
        f"pushbacks: {int(phase.max())}; schedule: {len(sched.rows)} years; NPV {sched.npv:,.0f}\n"
    )
    if isinstance(sched, OptimisedSchedule):
        out.write(
            f"schedule method: {sched.method} ({sched.status}); "
            f"greedy NPV {sched.greedy_npv:,.0f}\n"
        )
    if isinstance(sched, ConstrainedSchedule):
        reclaimed = sum(p.reclaimed_t for p in sched.rows)
        lost = sum(p.discarded_t for p in sched.rows)
        if reclaimed > 0 or lost > 0:
            out.write(f"stockpiles: {reclaimed:,.0f} t reclaimed, {lost:,.0f} t ore to waste\n")
    if flow is not None:
        _write_cash_flow(flow, out)
    if sens is not None:
        _write_sensitivity(sens, out)


def _case_json(c: Case) -> dict[str, object]:
    return {
        "input": None if c.input is None else c.input.value,
        "change": c.change,
        "npv": _finite(c.npv),
        "irr": _finite(c.irr),
        "ore_t": _finite(c.ore_t),
        "metal": _finite(c.metal),
        "years": c.years,
        "pit_t": _finite(c.pit_t),
    }


def _sensitivity_json(s: Sensitivity) -> dict[str, object]:
    return {
        "reoptimised": s.reoptimised,
        "base": _case_json(s.base),
        "cases": [_case_json(c) for c in s.cases],
    }


def _write_sensitivity(s: Sensitivity, out: TextIO) -> None:
    changes = sorted({c.change for c in s.cases})
    mode = "re-optimised pit" if s.reoptimised else "fixed pit design"
    out.write(f"sensitivity of the project NPV ({mode}; base {s.base.npv:,.0f})\n")
    out.write(f"{'input':<11}" + "".join(f"{c:>+15.0%}" for c in changes) + "\n")
    for which in dict.fromkeys(c.input for c in s.cases):
        cells = []
        for change in changes:
            npv = next(c.npv for c in s.cases if c.input == which and c.change == change)
            cells.append(f"{npv:>15,.0f}" if math.isfinite(npv) else f"{'-':>15}")
        out.write(f"{which.value if which else '':<11}" + "".join(cells) + "\n")


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _write_cash_flow(flow: CashFlow, out: TextIO) -> None:
    out.write(
        f"{'year':>4} {'revenue':>14} {'royalty':>12} {'opex':>14} {'tax':>12} "
        f"{'capital':>13} {'cash flow':>14} {'discounted':>14}\n"
    )
    for r in flow.rows:
        opex = r.processing + r.mining + r.fixed + r.closure
        out.write(
            f"{r.period:4d} {r.revenue:14,.0f} {r.royalty:12,.0f} {opex:14,.0f} {r.tax:12,.0f} "
            f"{r.capital:13,.0f} {r.cash:14,.0f} {r.discounted:14,.0f}\n"
        )
    irr, payback = flow.irr(), flow.payback()
    out.write(
        f"project NPV {flow.npv:,.0f}; IRR "
        + (f"{irr:.1%}" if math.isfinite(irr) else "none")
        + "; payback "
        + (f"{payback:.1f} years" if math.isfinite(payback) else "not reached")
        + f"; undiscounted {flow.undiscounted:,.0f}\n"
    )


def pit_design_toes(project: Project, args: argparse.Namespace, out: TextIO) -> int:
    rings = [s.points for s in strings.load_strings(project, args.strings) if s.closed]
    if not rings:
        raise PitOptError(f"{args.strings!r} holds no closed string")
    pit = design_from_toes(
        rings,
        BenchGeometry(args.face, args.height, args.berm),
        topography=surfaces.load_surface(project, args.topography) if args.topography else None,
        ground_z=args.ground,
        resolution=args.resolution,
        ramp=Ramp(args.ramp_width, args.ramp_gradient, args.ramp_exit, bund=args.bund)
        if args.ramp_width
        else None,
    )
    surfaces.save_surface(project, args.save, pit.surface())
    lines = pit.strings(args.save.upper())
    found = [strings.String(p.points, p.closed, p.layer) for p in lines]
    strings.save_strings(project, f"{args.save}_cizgiler", found)
    if args.dxf:
        write_dxf(Path(args.dxf), lines)
    out.write(
        f"volume {pit.volume():,.0f} m3; bottoms {pit.bottoms}; pits {pit.pits}; "
        f"ramp {pit.ramp_length:,.0f} m; surface {args.save}, strings {args.save}_cizgiler\n"
    )
    return 0


def pit_reserves(project: Project, args: argparse.Namespace, out: TextIO) -> int:
    model = BlockModel.open(project, args.model)
    top = surfaces.load_surface(project, args.top) if args.top else None
    frac = between_fraction(model, top, surfaces.load_surface(project, args.bottom))
    rows = bench_reserves(
        model,
        args.grade,
        args.cutoff,
        frac,
        density=_density(args.density),
        bench_height=args.bench_height,
        category=args.by,
    )
    if args.json:
        json.dump([r.__dict__ for r in rows], out, indent=2)
        out.write("\n")
        return 0
    out.write(
        f"{'toe':>8} {'class':>6} {'total t':>13} {'ore t':>13} {'grade':>8} {'waste t':>13}\n"
    )
    for r in rows:
        grade = f"{r.grade:8.3f}" if math.isfinite(r.grade) else f"{'-':>8}"
        out.write(
            f"{r.toe:8.1f} {r.category:>6} {r.total_t:13,.0f} {r.ore_t:13,.0f} {grade} "
            f"{r.waste_t:13,.0f}\n"
        )
    ore = sum(r.ore_t for r in rows)
    waste = sum(r.waste_t for r in rows)
    metal = sum(r.metal for r in rows)
    out.write(
        f"total ore {ore:,.0f} t at {metal / ore if ore else math.nan:.3f}, waste {waste:,.0f} t, "
        f"strip ratio {waste / ore if ore else math.inf:.2f}\n"
    )
    return 0


def pit_cutoff(project: Project, args: argparse.Namespace, out: TextIO) -> int:
    model = BlockModel.open(project, args.model)
    if not args.nsr and None in (args.price, args.price_unit, args.recovery):
        raise PitOptError("--price, --price-unit and --recovery are required without --nsr")
    econ = Economics(
        args.price or 1.0,
        PriceUnit(args.price_unit or "t"),
        args.recovery or 1.0,
        args.mining_cost,
        args.processing_cost,
        0.0 if args.nsr else args.selling_cost,
        density=_density(args.density),
        nsr=args.nsr,
        coproducts=parse_products(";".join(args.coproduct)),
    )
    result = cutoffs_from_model(
        model,
        args.grade,
        econ,
        mine_capacity=args.mine,
        mill_capacity=args.mill,
        fixed=args.fixed_cost,
        market_capacity=args.market or math.inf,
        discount=args.discount,
        last_shell=args.shell,
        rock_attribute=args.rock,
    )
    if args.json:
        json.dump({"years": [y.__dict__ for y in result.years], "npv": result.npv}, out, indent=2)
        out.write("\n")
        return 0
    out.write(
        f"{'year':>4} {'cut-off':>8} {'material t':>13} {'ore t':>13} {'grade':>8} "
        f"{'metal':>12} {'cash flow':>14} {'limit':>6}\n"
    )
    for y in result.years:
        out.write(
            f"{y.year:4d} {y.cutoff:8.3f} {y.material_t:13,.0f} {y.ore_t:13,.0f} {y.grade:8.3f} "
            f"{y.metal:12,.1f} {y.cash:14,.0f} {y.limit:>6}\n"
        )
    out.write(f"NPV {result.npv:,.0f} ({result.iterations} iterations)\n")
    if result.policy == "constant":
        out.write("a constant cut-off beats Lane's policy here; it is reported instead\n")
    return 0


HANDLERS = {
    "drillholes": drillholes_command,
    "surface": surface_command,
    "bm": bm_command,
    "pit": pit_command,
    "ug": ug_command,
    "strings": strings_command,
    "solid": solid_command,
    "geo": geo_command,
    "plot": plot_command,
    "decline": decline_command,
    "gc": gc_command,
    "haul": haul_command,
    "omf": omf_command,
}
