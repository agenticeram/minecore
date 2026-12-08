"""CLI for point clouds (OC11, OC14), under ``minecore cloud``.

    minecore cloud import P.mcproj drone_2026_11.laz --name DRONE_KASIM --thin 0.5
    minecore cloud list P.mcproj
    minecore cloud info P.mcproj DRONE_KASIM
    minecore cloud crop P.mcproj DRONE_KASIM --boundary SAHA --zmin 600 --save SAHA_BULUT
    minecore cloud clean P.mcproj SAHA_BULUT --neighbours 8 --std 3 --save TEMIZ
    minecore cloud thin P.mcproj TEMIZ --cell 1 --mode lowest --save SEYREK
    minecore cloud ground P.mcproj TEMIZ --cell 1 --slope 0.5 --window 18 \\
        --threshold 0.5 --scalar 1.25 --save ZEMIN_SINIFLI
    minecore cloud surface P.mcproj ZEMIN_SINIFLI --cell 2 --max-edge 10 --save TOPO_KASIM
    minecore cloud compare P.mcproj ZEMIN_SINIFLI PIT_TASARIM --tolerance 0.3 \\
        --limits -1 -0.3 0.3 1 --cell 2 --asc sapma.asc --csv sapma.csv --save SAPMA
    minecore cloud export P.mcproj SAPMA sapma.laz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from minecore import pointcloud as pc
from minecore import strings, surfaces
from minecore.project import Project

CLASS_TR = {
    0: "hiç sınıflanmamış",
    1: "sınıfsız",
    2: "zemin",
    3: "alçak bitki",
    4: "orta bitki",
    5: "yüksek bitki",
    6: "bina",
    7: "gürültü",
    9: "su",
}


def add_parsers(commands: Any) -> None:  # noqa: PLR0915 - one parser per action
    cl = commands.add_parser("cloud", help="point clouds: LAS/LAZ, cleaning, ground, deviation")
    cmds = cl.add_subparsers(dest="cloud_command", metavar="ACTION", required=True)
    im = cmds.add_parser("import", help="read LAS/LAZ or x y z text into the project")
    im.add_argument("project")
    im.add_argument("file")
    im.add_argument("--name", help="cloud name (default: file name)")
    im.add_argument("--thin", type=float, help="keep one point per plan cell of N m while reading")
    im.add_argument("--thin-mode", choices=("lowest", "highest", "centre"), default="lowest")
    ex = cmds.add_parser("export", help="write a cloud to .las/.laz or text (.csv/.xyz/.txt)")
    ex.add_argument("project")
    ex.add_argument("cloud")
    ex.add_argument("file")
    ex.add_argument("--scale", type=float, default=0.001, help="LAS coordinate resolution, m")
    li = cmds.add_parser("list", help="point clouds in the project")
    li.add_argument("project")
    li.add_argument("--json", action="store_true")
    inf = cmds.add_parser("info", help="count, extent, density, classes")
    inf.add_argument("project")
    inf.add_argument("cloud")
    inf.add_argument("--json", action="store_true")
    cr = cmds.add_parser("crop", help="keep points inside closed strings and a z range")
    cr.add_argument("project")
    cr.add_argument("cloud")
    cr.add_argument("--boundary", help="string set; its closed strings are the limit")
    cr.add_argument("--zmin", type=float)
    cr.add_argument("--zmax", type=float)
    cr.add_argument("--outside", action="store_true", help="keep the points outside instead")
    cr.add_argument("--save", required=True)
    cn = cmds.add_parser("clean", help="remove statistical outliers (noise, birds, low blunders)")
    cn.add_argument("project")
    cn.add_argument("cloud")
    cn.add_argument("--neighbours", type=int, default=8, help="k nearest points")
    cn.add_argument("--std", type=float, default=3.0, help="limit = mean + N x std")
    cn.add_argument("--save", required=True)
    th = cmds.add_parser("thin", help="one point per plan cell or 3D voxel")
    th.add_argument("project")
    th.add_argument("cloud")
    th.add_argument("--cell", type=float, required=True, help="cell / voxel size, m")
    th.add_argument("--mode", choices=pc.THIN_MODES, default="lowest")
    th.add_argument("--voxel", action="store_true", help="3D voxels (underground scans)")
    th.add_argument("--save", required=True)
    gr = cmds.add_parser("ground", help="classify ground (SMRF): vehicles, plants, buildings out")
    gr.add_argument("project")
    gr.add_argument("cloud")
    d = pc.GroundParameters()
    gr.add_argument("--cell", type=float, default=d.cell, help="grid cell, m")
    gr.add_argument(
        "--slope", type=float, default=d.slope, help="terrain slope kept, rise/run (pits 0.5-0.7)"
    )
    gr.add_argument("--window", type=float, default=d.window, help="largest object to remove, m")
    gr.add_argument("--threshold", type=float, default=d.threshold, help="height limit, m")
    gr.add_argument("--scalar", type=float, default=d.scalar, help="m added per unit slope")
    gr.add_argument("--ground-only", action="store_true", help="save only the ground points")
    gr.add_argument("--save", required=True)
    su = cmds.add_parser("surface", help="TIN surface from (ground) points")
    su.add_argument("project")
    su.add_argument("cloud")
    su.add_argument("--cell", type=float, required=True, help="one point per cell, m")
    su.add_argument("--mode", choices=pc.THIN_MODES, default="lowest")
    su.add_argument("--all-points", action="store_true", help="use all classes, not only ground")
    su.add_argument("--max-edge", type=float, help="drop triangles longer than this, m (gaps)")
    su.add_argument("--save", required=True, help="surface name")
    co = cmds.add_parser("compare", help="vertical deviation of a cloud from a surface")
    co.add_argument("project")
    co.add_argument("cloud")
    co.add_argument("surface", help="design or reference surface")
    co.add_argument("--tolerance", type=float, default=0.2, help="+- m counted as conforming")
    co.add_argument("--limits", type=float, nargs="+", help="deviation class edges, m")
    co.add_argument("--cell", type=float, help="mean-dz grid cell, m (volumes, --asc)")
    co.add_argument("--asc", help="ESRI ASCII grid of mean dz (needs --cell)")
    co.add_argument("--csv", help="x, y, z, dz per point")
    co.add_argument("--save", help="store the cloud with a dz attribute (coloured in 3D)")
    co.add_argument("--json", action="store_true")


def _rings(project: Project, name: str) -> list[np.ndarray]:
    rings = [s.points[:, :2] for s in strings.load_strings(project, name) if s.closed]
    if not rings:
        raise pc.PointCloudError(f"string set {name!r} has no closed string")
    return rings


def _summary_lines(s: pc.CloudSummary) -> list[str]:
    lines = [
        f"points: {s.points:,}",
        f"x {s.lower[0]:.3f} .. {s.upper[0]:.3f}",
        f"y {s.lower[1]:.3f} .. {s.upper[1]:.3f}",
        f"z {s.lower[2]:.3f} .. {s.upper[2]:.3f}",
        f"occupied area: {s.occupied_area:,.0f} m2 (1 m cells), density {s.density:.2f} pt/m2",
    ]
    for code, count in s.classes.items():
        lines.append(f"class {code} ({CLASS_TR.get(code, '-')}): {count:,}")
    if s.attributes:
        lines.append("attributes: " + ", ".join(s.attributes))
    return lines


def deviation_lines(d: pc.Deviation) -> list[str]:
    lines = [
        f"compared points: {d.inside:,} (outside the surface: {d.outside:,})",
        f"dz mean {d.mean:+.3f} m, std {d.std:.3f}, RMS {d.rms:.3f}, "
        f"min {d.minimum:+.3f}, max {d.maximum:+.3f}",
        f"dz 5% {d.p05:+.3f}, median {d.p50:+.3f}, 95% {d.p95:+.3f} m",
        f"within +-{d.tolerance:g} m: {100 * d.within:.1f}%",
    ]
    lines += [f"  {r.label} m: {r.count:,} ({100 * r.share:.1f}%)" for r in d.classes]
    if d.grid is not None:
        lines.append(
            f"grid {d.grid.cell:g} m: above the surface {d.above_volume:,.1f} m3 on "
            f"{d.above_area:,.0f} m2, below {d.below_volume:,.1f} m3 on {d.below_area:,.0f} m2"
        )
    return lines


def _import(args: argparse.Namespace, out: TextIO) -> int:
    path = Path(args.file)
    cloud, info = pc.read_cloud(path, thin_cell=args.thin, thin_mode=args.thin_mode)
    name = args.name or path.stem
    with Project.open(Path(args.project)) as project:
        pc.save_cloud(project, name, cloud, note=path.name)
    if info is not None:
        out.write(
            f"{path.name}: LAS {info.version}, point format {info.point_format}, "
            f"{info.points_in_file:,} points in the file"
            + (f", CRS {info.crs}" if info.crs else "")
            + "\n"
        )
    out.write(f"stored point cloud {name!r}: {len(cloud):,} points\n")
    return 0


def cloud_command(args: argparse.Namespace, out: TextIO) -> int:  # noqa: PLR0911, PLR0912, PLR0915
    action = args.cloud_command
    if action == "import":
        return _import(args, out)
    with Project.open(Path(args.project)) as project:
        if action == "list":
            sizes = pc.cloud_sizes(project)
            if args.json:
                out.write(json.dumps(sizes) + "\n")
            else:
                for n, k in sizes.items():
                    out.write(f"{n}: {k:,} points\n")
            return 0
        cloud = pc.load_cloud(project, args.cloud)
        if action == "export":
            pc.write_cloud(Path(args.file), cloud, scale=args.scale)
            out.write(f"wrote {len(cloud):,} points to {args.file}\n")
            return 0
        if action == "info":
            s = pc.summary(cloud)
            if args.json:
                out.write(json.dumps(s.__dict__, default=list) + "\n")
            else:
                out.write("\n".join(_summary_lines(s)) + "\n")
            return 0
        if action == "crop":
            rings = _rings(project, args.boundary) if args.boundary else []
            res = pc.crop(cloud, rings, zmin=args.zmin, zmax=args.zmax, outside=args.outside)
            pc.save_cloud(project, args.save, res)
            out.write(f"kept {len(res):,} of {len(cloud):,} points as {args.save!r}\n")
            return 0
        if action == "clean":
            bad = pc.outliers(cloud, args.neighbours, args.std)
            pc.save_cloud(project, args.save, cloud.subset(~bad))
            kept = len(cloud) - int(bad.sum())
            out.write(f"removed {int(bad.sum()):,} outliers; {args.save!r} has {kept:,} points\n")
            return 0
        if action == "thin":
            res = pc.thin(cloud, args.cell, args.mode, three_d=args.voxel)
            pc.save_cloud(project, args.save, res)
            out.write(f"thinned {len(cloud):,} -> {len(res):,} points as {args.save!r}\n")
            return 0
        if action == "ground":
            params = pc.GroundParameters(
                args.cell, args.slope, args.window, args.threshold, args.scalar
            )
            r = pc.classify_ground(cloud, params)
            res = pc.set_ground(cloud, r.ground)
            if args.ground_only:
                res = res.subset(r.ground)
            pc.save_cloud(project, args.save, res)
            out.write(
                f"ground {r.ground_count:,} of {len(cloud):,} points "
                f"({100 * r.ground_count / len(cloud):.1f}%); object cells {r.object_cells:,}; "
                f"saved {args.save!r}\n"
            )
            return 0
        if action == "surface":
            surf = pc.cloud_surface(
                cloud,
                args.cell,
                mode=args.mode,
                ground_only=not args.all_points,
                max_edge=args.max_edge,
            )
            surfaces.save_surface(project, args.save, surf)
            out.write(
                f"surface {args.save!r}: {len(surf.points):,} points, "
                f"{len(surf.triangles()):,} triangles\n"
            )
            return 0
        if action == "compare":
            surf = surfaces.load_surface(project, args.surface)
            d = pc.deviation(
                cloud, surf, tolerance=args.tolerance, limits=args.limits, cell=args.cell
            )
            if args.asc:
                if d.grid is None:
                    raise pc.PointCloudError("--asc needs --cell")
                d.grid.write_asc(Path(args.asc))
            if args.csv:
                pc.write_xyz(Path(args.csv), pc.PointCloud(cloud.xyz, {"dz": d.dz}))
            if args.save:
                pc.save_cloud(project, args.save, cloud.with_attribute("dz", d.dz))
            if args.json:
                data = {k: v for k, v in d.__dict__.items() if k not in ("dz", "grid", "classes")}
                data["classes"] = [r.__dict__ for r in d.classes]
                out.write(json.dumps(data) + "\n")
            else:
                out.write("\n".join(deviation_lines(d)) + "\n")
            return 0
    raise pc.PointCloudError(f"unknown action {action!r}")


HANDLERS = {"cloud": cloud_command}
