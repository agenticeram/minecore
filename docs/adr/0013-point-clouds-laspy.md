# ADR-0013: Point clouds with laspy and lazrs

- Status: accepted 2026-12-03
- Deciders: architect (owner standing direction: add catalogue capabilities,
  open formats only, permissive libraries)

## Context

Mine surveys now arrive as drone and laser-scanner point clouds (LAS/LAZ,
millions of points). Catalogue OC11 (point cloud import and processing) and
OC14 (cloud against surface / design conformance) and the open-format item
E-CD-06 need LAS and LAZ. LAS is an open ASPRS specification; LAZ is an open
compression format whose reference library (LASzip) is LGPL.

## Decision

1. `laspy` (BSD-2-Clause) reads and writes LAS 1.0-1.4; `lazrs` (MIT, Rust
   port of LAZ, wheels for Windows x64) is its LAZ backend. LASzip (LGPL) is
   not used. Both are loaded on first use, only from `minecore.pointcloud`.
2. A cloud is stored in the project as one Parquet table (object kind
   `point_cloud`): x, y, z as float64 in project coordinates plus the LAS
   point fields and computed attributes (`dz`). No SQL migration is needed
   (object kinds are free text, ADR-0004).
3. Processing is MineCore code (numpy/scipy): grid and voxel thinning,
   statistical outliers, the Simple Morphological Filter for ground
   (Pingel et al. 2013) with square windows, TIN surfaces through the
   existing `Surface`, vertical deviation from a surface with a mean-dz grid.
4. Every filter limit is a user input; the documented starting values are
   the published SMRF values and are shown in the dialog and CLI help.

## Consequences

- The whole cloud is held in memory. `read_las(thin_cell=...)` reads in
  chunks and thins exactly (lowest, highest, centre), so very large files
  can be brought in at survey resolution. Out-of-core processing is not done.
- The 3D view draws at most one million points (an even random sample).
