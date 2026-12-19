# Known limitations

What MineCore cannot do yet, and what each gap depends on. Updated every session.

| Area | Limitation | Depends on |
| --- | --- | --- |
| Project package | Bulk-file writer and garbage collection of unreferenced files arrive with the first bulk data (M2); no single-file archive/export. | M2 |
| Coordinates | Working CRS cannot change once a project holds objects (no reprojection); one local grid per project; feet-based working CRSs refused; vertical datum transformations need geoid grids that are not installed, so they are refused; Turkish official ED50↔ITRF96 practice not yet reviewed. | T-010, later M1/M11 |
| Units | No affine units (degrees Celsius), no currency dimension, no years (ambiguous). | ADR when economics or thermal data arrive |
| Licences (Python) | Python runtime dependencies are tracked by hand in `docs/DEPENDENCIES.md`; only Rust is checked automatically (`cargo-deny`). | Packaging work (M12) or more Python dependencies |
| i18n | CLI messages are English only. Turkish/English UI strings arrive with the workbench. | Workbench milestone |
| Packaging | No Windows installer or signed build yet. | M12 |
| Automation | External commands can change a project open in the workbench only in "PAYLAS" mode; the window reloads by polling the project file every 1.5 s. The workbench's own dialogs cannot be filled from outside (each tool has its own CLI command instead). Not every command has `--json` output yet. | Owner feedback |

## Drillhole data (M2, ADR-0008)

- Bulk files stay on disk while any operation in the history can restore them.
  Trimming history to reclaim space is not implemented yet.
- QA/QC thresholds (T-014) are not sourced yet; MineCore ships no QA/QC defaults.

## Block model, variograms and estimation (M4–M6 alpha)

- Regular block models, optionally rotated about the vertical (ADR-0009:
  azimuth of the rows). No dip/plunge rotation and no sub-cells yet; sub-blocked
  imports are merged into parent cells.
- Variogram GUI fits the first structure automatically; a second structure
  is entered by hand (no joint automatic fit of nested structures).
- Validation: swath plots and leave-one-hole-out cross-validation exist
  (isotropic search in the dialog); no change-of-support checks yet. Swath
  sample means are not declustered.
- Multi-pass search (up to 3 passes in the GUI, `--pass` in the CLI): passes
  2 and 3 only scale the first ellipsoid uniformly by a factor and set their own
  minimum sample count. No per-pass orientation change and no per-pass
  maximum-samples-per-hole change.
- Simple kriging uses one global known mean (default: sample mean of the
  top-cut samples). No local-mean or spatially varying mean kriging.
- No kriging neighbourhood analysis (KNA) tool yet.
- Negative kriging weights are not trimmed.
- Estimation kernels run in Rust (`mc-core::kriging`) on all cores; neighbour
  search is a SciPy KD-tree. Measured on 4 cores (3000 samples, 16 per block,
  2x2x2 discretisation, release build): IDW about 230k blocks/s, ordinary
  kriging about 143k blocks/s.
- CLI covers the chain (`drillholes`, `surface`, `bm`, `pit` commands); the
  CLI variogram is omnidirectional and isotropic only; `bm swath` exists,
  cross-validation is GUI and Python API only.
- Grade-tonnage is a report, not a resource classification (rule 8).

## Block model import

- CSV/text with centroid columns (and optional per-row sizes for sub-blocked
  models). Sub-blocks are merged into parent cells by volume-weighted mean;
  categorical text columns are skipped (convert codes to numbers first).
  A rotated model is read when its azimuth is given (text exports do not carry
  it); native Datamine/Surpac/Vulcan formats are not read.

## Sample statistics

- Histogram, log-probability plot and top-cut effect on unweighted samples
  (use equal-length composites). Cell declustering (GSLIB DECLUS method)
  reports the declustered mean; its weights are not yet used by the
  grade-tonnage or estimation steps.

## Confidence categories

- `blockmodel.classify` assigns categories from user thresholds on mean
  sample distance, sample count and kriging variance / total sill. It is a
  screening aid, not a JORC/NI 43-101/PERC classification (rule 8). Criteria
  can also require a maximum search pass and a minimum slope of regression.
  No drill-spacing or smoothing of isolated blocks yet.
- Grade-tonnage reports can be restricted to an attribute range (domain,
  category, pit shell).

## Open-pit optimisation (M7 alpha)

- Ultimate pit by maximum closure (Dinic max-flow in `mc-core::pitopt`, same
  optimum as Lerchs-Grossmann); verified against exhaustive search. Measured:
  256k blocks, 6.8 M arcs, 3 shells in 19 s (release build). Each shell is a
  separate solve; no warm start or pseudoflow yet.
- Topography: a `kaya` (rock = 1, air = 0) attribute from a DTM removes air
  blocks from tonnage and cost; without it the model top is the surface.
  Partial blocks are not prorated (centroid test). Unestimated rock blocks are
  valued as waste. Mining cost depth increment counts benches from the model
  top, not from the surface.
- Several metals: a main grade plus co-products (`--coproduct
  ATTR:PRICE:UNIT:REC[:PAYABLE[:SELLING[:R2/R3]]]`, GUI "Yan ürünler"), each
  with its own price, recovery, payable fraction, selling cost and recovery
  per process route; or an NSR value per tonne. Concentrate terms
  (`--concentrate-grade`, `--treatment-charge`, `--penalty
  ATTR:REC:LIMIT:STEP:RATE`, GUI "Konsantre tenörü / TC", "Cezalı öğeler"):
  concentrate tonnes from the recovered main metal and a fixed concentrate
  grade, a treatment charge per concentrate tonne and stepwise linear
  penalties on element grades in the concentrate; main route only, no
  moisture, no minimum deductions, no fractional-step rounding, no price
  escalation per metal. Cost adjustment factors (`--mining-factor`,
  `--processing-factor`, GUI "maliyet çarpanı"): block attributes that
  multiply the mining and processing cost (MCAF/PCAF); the Lane cut-off tool
  does not use them. The schedule's metal columns report the main metal
  only; co-product revenue is in the period revenue.
- Process routes (`--route NAME:RECOVERY:COST`, GUI "Ek işleme yolları"):
  each block goes to the route with the best margin at the shell's revenue
  factor (`pit_route` stores the choice at factor 1). Routes differ only in
  recovery and processing cost per tonne; mining recovery and dilution are
  common. Not in NSR mode. The constrained scheduler gives each route its own
  capacity (`--route-capacity`, GUI "Ek yol kapasiteleri"; unlimited when not
  given) and stockpile; the route of a block is fixed by the optimisation and
  is not re-chosen when a route is full. Lane cut-off uses the main route only.
  Mining recovery and dilution are global factors applied to ore blocks
  (dilution at zero grade); no edge-dilution or regularisation model.
- Pushbacks group whole shells by ore tonnage, or by NPV
  (`pitopt.phases.best_pushbacks`, CLI `--best-pushbacks`, GUI "Pushback'leri
  NPV'ye göre seç"): each grouping of consecutive shells that gives every
  pushback the ore target is valued by its greedy constrained schedule NPV.
  All groupings are tried when they number at most 300 (exact for that
  schedule); otherwise a local search (move, merge, split one boundary)
  starts from the ore-target grouping and never returns a worse one, but
  may stop at a local optimum. Whole shells only (no split shells), the MILP
  schedule is not used in the search, and the minimum width is applied after
  the choice, so the NPV after width repair can differ. Minimum mining width
  (`pitopt.width`) reworks pushbacks so each bench increment is at least the
  given width (morphological opening; thin parts join the previous pushback,
  slope precedence is restored by propagation). The final pit itself is not
  changed, so a pit bottom narrower than the width stays narrow (the number of
  remaining narrow blocks is reported). Thin pushbacks are absorbed rather than
  widened. Measured: 123k blocks, 3.2 M arcs, 3.4 s. Ramp access is not
  enforced.
- Schedule (`pitopt.scheduling`): greedy, rule-based sequence with mining and
  plant capacity, bench lag, sinking rate and stockpiles; no cut-off
  optimisation, no equipment or haulage model. Periods can have their own
  lengths (`--period-years`, GUI "Dönem uzunlukları", e.g. quarters then
  years) and capacities per year (`--mining-rates`, `--plant-rates`); the
  sinking rate stays benches per period whatever its length, and depreciation
  is straight line in years. The greedy rules keep blending targets by
  capping each source's feed (three passes); they never re-sequence mining to
  reach a target, so the plant can run short where the MILP would not.
- MILP schedule (`pitopt.milp`, CLI `--schedule milp`, GUI "NPV
  optimizasyonu"): maximises the NPV under the same rules with HiGHS
  (scipy). Mining units stay increments (pushback x bench), so it is not a
  block-level or OES optimisation; the pushbacks are fixed inputs; the
  horizon is the greedy length plus two periods; the stockpile is selective
  per increment, route and grade bin (no blending inside a source). Blending
  targets (`--blend ATTR:MIN:MAX[:ROUTE]`, GUI "Harmanlama hedefleri") bound
  the feed mean of the main grade or of any block attribute per period and
  route; an attribute other than the grade is the in-situ value weighted by
  feed tonnes (no dilution applied to it) and unestimated blocks count as
  zero. With targets the greedy NPV is only a reference (the greedy schedule
  holds ore back instead of re-sequencing); when no feasible schedule is found in the time limit the
  run stops with a message. Smoke-tested only. Time
  limit (default 60 s) and MIP gap (0.5 %) apply; when the solver stops
  without beating the greedy schedule, the greedy one is kept and the
  reason is reported. Measured on the sample data (2 pushbacks, 23 years):
  about 40 s. The sensitivity analysis uses the greedy schedule.
- Stockpiles: one per route and grade bin (`--grade-bins`, GUI "Stok tenör
  sınıfları"), fed highest bin first, fresh before stock within a bin;
  capacity per route (`--stockpile-capacity`) with the overflow sent to waste,
  and a rehandling cost per tonne reclaimed. Bins use the main feed grade (or
  the NSR), not the co-product grades. No stockpile losses, oxidation or grade
  degradation, no reclaim rate limit, no change of bin boundaries over time;
  a full stockpile does not slow the mine (the overflow is lost ore, reported
  per period).

## Project cash flow

- `pitopt.cashflow` adds capital by period (period 0 = construction), fixed
  costs, closure cost, income tax with straight-line depreciation and
  unlimited loss carry-forward to the constrained schedule; NPV (end or
  mid-period discounting), IRR (bisection) and payback. Payables and royalty
  are part of the block value. Not modelled: working capital, inflation and
  escalation, financing, salvage value, tax refunds of losses, depreciation
  pools other than straight line, sustaining capital per tonne.
- The simple fixed-rate schedule (without a plant capacity) has no cash-flow
  breakdown; the project cash flow needs the constrained schedule.

## Sensitivity analysis

- `pitopt.sensitivity` (CLI `pit optimise --sensitivity`, GUI "Duyarlılık"
  tab) changes one input at a time by relative amounts and reruns block
  values, schedule and project cash flow, on the fixed pit design or with the
  pit re-optimised. Not available: two-way tables, correlated or
  probabilistic (Monte Carlo) cases, break-even search, per-metal prices,
  selling cost or fixed cost as inputs. Price scales every metal price (or the
  NSR) with selling costs unchanged; recovery is capped at 100 %. Scenarios
  are not stored in the project; each run is recomputed.

## Inventory by category

- `pitopt.reserves` (GUI "Envanter (kategori)"): plant feed, grade, metal and
  waste per pushback and confidence category of the scheduled pit. Categories
  are statistical confidence classes, not a JORC/NI 43-101 reserve
  statement. No economic re-test per category (Inferred material is not
  excluded from the pit or schedule). Smoke-tested only.

## Truck and loader fleet

- `pitopt.fleet` (GUI "Ekipman"): average-cycle fleet sizing per schedule
  period. The lift is the tonnage-weighted depth of the increments that start
  in the period, below the model top (pit exit at the model top); one
  destination per period; no queueing, match factor, rimpull/retarder curves
  or fuel model; the cost is reported, not added to the schedule cash flow.
  Smoke-tested only.

## Drill and blast

- `drillblast` (GUI "Delme-patlatma tasarımı"): rule-of-thumb bench blast
  (burden from the diameter, spacing/subdrill/stemming ratios), fully coupled
  bulk explosive, flat collar elevation, holes on a regular staggered/square
  grid clipped to a closed outline. No fragmentation (Kuz-Ram), vibration,
  air-blast or flyrock prediction, no timing design, no decking, no free-face
  or crest-burden checks. Smoke-tested only.

## Waste dumps

- `pitopt.dump` (GUI "Döküm sahası tasarımı"): stair surface from the toe
  on the footprint edge (ground at the nearest edge point), capped at a
  maximum height above the lowest toe. One footprint per run (the first
  closed string); no ramps, no stability or foundation checks, no dump
  scheduling or haul-distance link; footprint edges are rasterised.
  Smoke-tested only.

## Pit scenarios

- `pitopt.scenarios` (GUI "Senaryolar", CLI `pit optimise --save-scenario`,
  `pit scenarios`): a scenario keeps the form inputs and headline numbers in
  the project settings. Results are a snapshot: they are not recomputed when
  the model changes, and reloading inputs does not rerun the study. No
  block-level results (shells, schedules) are kept per scenario; comparison
  covers headline metrics only. Lightly tested (save, list, load, delete).

## Cut-off grade optimisation (Lane)

- `pitopt.cutoff`: Lane's method with mine, mill and market capacities, fixed
  cost and opportunity cost d·V, iterated to convergence. The best cut-off
  per year is searched over every block grade (exact for the discrete
  grade-tonnage curve) plus the balancing points between two capacities.
  Lane's iteration finds a fixed point, which is not guaranteed to be the
  best cut-off path: when one cut-off kept every year has a higher NPV, that
  schedule is returned instead (`policy = "constant"`, reported), and when
  the passes cycle without converging the best pass is kept.
- Lane's depletion assumption: the remaining reserve keeps the pit's grade
  distribution every year (no link to the pushback/bench sequence). Mining
  recovery, dilution and bench-dependent costs are not applied; stockpiles
  are not modelled. Co-products enter as an exact main-metal equivalent
  grade, so the reported cut-off and metal are equivalent units.

## Pit design outputs

- `pitopt.design`: bench crest/toe loops of the block pit (block edges, no
  smoothing), a closed pit solid (marching cubes of the mined indicator, so
  corners are chamfered; volume slightly below the block volume), and the
  mined-out surface at block-column centres (staircase interpolated linearly).
- Bench design (`pitopt.benchdesign`): face angle, bench height and berm
  around the optimised pit by a distance-transform envelope on a raster
  (rounded corners, raster resolution half a block by default). Toe/crest
  strings are contours of that surface. No string editing.
- Geotechnical sectors in bench design (`--sector AZ:FACE:BERM`, GUI field
  "Geoteknik sektörler"): the sector is chosen by the azimuth from each
  cell's nearest floor cell (the wall's outward normal), so sector changes
  are abrupt steps, not blended transitions (the pit optimiser's slope
  sectors interpolate between azimuths; the two can differ slightly near
  boundaries). One bench height for all sectors; no sectors by rock type or
  depth; the ramp is placed using the per-sector overall slope and cut with
  the flattest sector.
- Ramp: one haul road per pit, traced bottom-up around the pit centroid and
  cut into the wall (benches above are set back): a spiral at constant
  gradient, or a switchback road on one wall arc with flat turning pads. The
  switchback turn is a hairpin of raster steps, not a designed curve.
  Separate pits (separate openings at the original surface) each get their
  own road, traced as if the other pits were absent; exits are given per pit
  in order of excavated volume, and a pit whose road cannot be traced is
  reported without one. Roads of different pits are not checked against
  each other. A single opening with several bottoms (pits merged above some
  level) gets a main road from its deepest bottom and a connector road from
  each other bottom up to the saddle where its basin joins the main pit (the
  connector is not joined to the main road). Road edges and the safety bund
  toe (`--bund`) are output as strings only (no bund solid, no road batters);
  the road is not checked against a minimum curve radius. Because the optimiser treats the block model edge as
  unconstrained, a design can need ground outside the model; the volume
  outside is reported (create the model with padding).
- DXF export writes R12 ASCII `POLYLINE` (3D) and `3DFACE` entities only, no
  header/table sections, no blocks or text.

## Section plots

- `plots.section_plot` (CLI `plot`, GUI "Kesiti yazdır"): block slice,
  drillhole traces and samples in the slab, surface and solid cuts, on A3.
  No title block/legend template, no scale bar or grid annotations beyond the
  axes, no strings, no plan contours of surfaces, no multi-section sheets.
  Use drawing sheets (below) for printed plans and sections.

## 3D view tools (E-CD-04, 2026-11-29)

- Clipping box (`minecore.viewtools`, CLI `view box-report`): one box at a
  time, turned in plan only (no dip/plunge); the box faces are not capped, so
  a clipped solid shows open edges in the view (its volume inside the box is
  computed exactly by a boolean). Blocks are kept or dropped whole by their
  centroid; partial block volumes are not reported. Mouse handles work only
  for an unrotated box (azimuth 0); a rotated box is set by numbers.
- Identify: a double-click picks the depth-buffer point under the cursor and
  lists objects within the search distance; there is no rubber-band or
  multi-object selection set, and selected objects cannot yet be edited from
  the panel (only hidden). Hidden objects are a view setting, not saved in
  the project.
- Labels: no collision avoidance; many labels slow the view, so block labels
  stop at a user limit.

## Drawing sheets (E-CD-05, 2026-11-29)

- `minecore.sheets` (CLI `sheet plan|sections`, GUI Görünüm > Plan ve kesit
  paftası, command word PAFTA): ISO A4-A0 pages at a true scale with title
  block, coordinate grid (lines or crosses), scale bar, north arrow, legend,
  colour classes, key plan, section index and section series (one scale for
  all pages, multi-page PDF or one PNG/SVG per page).
- Not yet: several viewports on one page (plan and section side by side),
  user title-block templates or logos, rotated (non north-up) plans, a plan
  view looking along a rotated block model's axes, hatching/fill patterns,
  label collision avoidance (hole and contour labels can overlap), DXF/DWG
  paper-space output, block model values as text on the sheet, sections that
  bend at vertices (a section is one straight line), plans of solids without
  a level show silhouette edges (edges between up- and down-facing
  triangles), not an exact projected outline.
- Strings, hole traces and samples are clipped exactly to the slab and
  projected onto the plane; strings crossing a section are marked with x.

## Surfaces

- 2.5D DTMs only (one z per x, y): Delaunay in plan, linear interpolation;
  outside the hull the nearest point's elevation is used (counted, reported).
- DTM import from x, y, z text files only; no DXF/string files, no breaklines.
- Surface tools (OC10, E-CD-02 part; `minecore.surfacetools`, CLI `surface
  contours|slope|profile|intersect|offset`, GUI Yüzey > Kontur / Eğim ve bakı /
  Profil / Yüzey kesişim): contours, slope/aspect, profiles and intersection
  lines are exact on the triangles. Not yet: contour smoothing (contours
  follow the TIN facets), label placement that avoids overlaps (labels are
  spaced along index contours only, DXF TEXT), coloured slope display
  in the 3D view (slope comes as tables, CSV and ESRI ASCII rasters). A level
  exactly equal to the highest vertex is traced along that vertex/edge; the
  lowest level is not (a vertex on a level counts as above it).
  Intersection of two 400k / 100k triangle surfaces takes about 6 s.
- Surface editing (E-CD-02, `minecore.surfaceedit`, CLI `surface
  merge|normal-offset|smooth|decimate|from-grid|to-grid`, GUI Yüzey > Yüzey
  birleştir / yama, command YBIRLESTIR, 2026-11-28):
  - Merge/patch is exact on the triangles up to the vertex merge tolerance
    (random-TIN test: < 1e-6 m at 1e-5 m tolerance). Where one surface ends
    above the other (a step at its edge) a TIN cannot hold a vertical wall:
    the step is bridged by the triangles just outside that edge. Breakline
    pieces shorter than 4 x tolerance that meet at very small angles are left
    unconstrained (count in `SurfaceReport.short_pieces_left`). Two 20k-point
    surfaces merge in about 12 s; the constrained triangulation is a
    conforming Delaunay in Python (no CDT library), so very large surfaces
    are slow.
  - Normal offset moves each vertex to the least-squares point of its moved
    face planes (exact for planes, ridges, troughs, symmetric apexes); at
    irregular vertices the offset is approximate (capped at 3 x distance by
    default). Concave areas tighter than the distance fold and are refused
    rather than trimmed (no self-intersection removal yet).
  - Smoothing changes elevations only (local least-squares plane, planes stay
    exact); no breakline-aware smoothing, no plan smoothing.
  - Decimation guarantees the tolerance at the original vertices; between
    them (where an original and a new edge cross) the deviation is not
    checked. Boundary vertices are all kept (no boundary simplification).
  - Grids: ESRI ASCII only (no GeoTIFF yet). No-data cells become holes via a
    longest-edge limit of one cell diagonal.

## Solids

- Import OBJ, STL (ASCII/binary) and ASCII DXF 3DFACE; no DXF POLYFACE/MESH,
  no binary DXF, no Datamine/Surpac native formats (undocumented, rule 7).
- Section linking (`strings.link_sections`): closed outlines on successive
  sections are stitched by normalised arc length and capped by ear clipping.
  One outline per section (no branching/bifurcation, no tag strings), outlines
  must not self-intersect; very different shapes on adjacent sections can give
  twisted bands. No solid editing or boolean operations.
- Strings import: ASCII DXF LWPOLYLINE (with elevation) and POLYLINE/VERTEX;
  no bulges (arcs) or splines.
- Block flags use the centroid; partial-block volume fractions (`_pct`) are
  estimated by n³ sub-cell sampling of blocks near the surface (error about
  one sub-cell layer), not by exact polyhedron clipping. Domain estimation
  still selects blocks by centroid.
- Grade shells: marching cubes over block centres (VTK), not an implicit model.

## Implicit domain modelling (M10 start)

- `geology.implicit`: one domain at a time from interval classification
  (numeric threshold or category codes). Contacts are placed only where an
  inside and an outside interval touch. Midpoints carry the distance to the
  nearest drilled contact (capped), which overestimates the distance to the
  true surface between holes, so domains tend to be slightly conservative
  with wide drill spacing (synthetic sphere: -7 % volume at 15 m spacing).
- Global polyharmonic RBF (dense solve); above 4,000 points a regular subset
  of interval points is used (all contacts kept). No structural trends,
  faults, younging, vein/hanging-wall-footwall modelling, interval selection
  (short internal waste is not merged) or editing of the surface. The surface
  resolution is the block size of the chosen model.

## Underground (M9 start)

- `underground.stopes`: floating stope envelope (fixed stope size in whole
  blocks, tonnage-weighted mean grade >= cut-off) and a greedy,
  non-overlapping stope selection by metal. Not a Mineable Shape Optimiser:
  no variable stope shapes, dip/strike following, pillars, dilution skins,
  development or scheduling. Stopes are aligned with the block grid.
- `underground.economics` (GUI "Panoları değerle, çizelgele"): stope value
  with global dilution (zero grade) and mining recovery, a fixed development
  cost per stope, and a rule-based schedule: level by level (bottom-up or
  top-down), richest stope first, at one tonnage capacity. No development
  lead times, no stope-to-stope dependencies or pillars, no fill, no
  ramp-up, not optimised; negative stopes are skipped. Smoke-tested only.
- `underground.development`: concept access layout only: one straight portal
  leg plus a circular spiral decline at constant gradient beside the orebody
  (standoff checked in plan against ore block centroids), and one straight
  horizontal crosscut per level to the nearest ore block. One straight ore
  drive per level along the principal plan axis of that level's ore blocks,
  through the crosscut end (no footwall offset, no drawpoints, no curved
  drives for folded ore). No ventilation raises, sumps, passing bays, switchbacks, geotechnical or
  clash checks against other excavations.
- `underground.devschedule` (CLI `decline --schedule`, GUI "Hazırlık
  çizelgesi"): rule-based development timing: one decline heading at a fixed
  rate, level crews developing levels in the order the decline reaches them,
  a fixed stoping lead time, cost per metre. Stope schedules can wait for
  their level's ready year (nearest level to the stope floor) and carry the
  yearly development cost; in the GUI the two windows are linked by copying
  the ready-year and cost text. No raises, no ramp-up, no optimisation.
  Smoke-tested only.

## Design reserves and surface volumes

- `reserves` (GUI "Tasarım rezervi", CLI `pit reserves`, `surface volume`):
  bench inventory between an upper and a lower surface, partial blocks
  prorated by the height cut on the block's vertical centre line (not by
  the true volume under a sloping surface); ore is a single grade cut-off
  (no NSR or route choice); split by one attribute. Cut/fill on a raster
  where both surfaces exist (cell centre test). Not a reserve statement
  (rule 8).

## String editor and toe-string pit design

- String editor (GUI "Çizgi düzenleyici"): plan view only (no section or 3D
  editing), points get z from a constant or a draped surface; undo within
  the session only. Snapping (vertex, or vertex/segment) works on the edited
  strings and the background set only, not on surfaces or solids; typed X/Y
  and bearing/distance/gradient entry; two-point measure.
- String toolbox (`minecore.stringops`, CLI `string ...`, editor "İşlem";
  E-CD-01, P1): reverse, split, join, close/open, measure, Douglas-Peucker
  simplify, resample, Chaikin smooth, plan intersections, trim/extend to a
  boundary, plan offset with mitre or round joins and a vertical shift,
  fillet and chamfer of every corner (radius reduced to half the shorter
  neighbouring segment where it does not fit), plan polygon booleans.
  Not yet: per-corner fillet selection, attribute fields beyond the layer
  name, 3D (section) editing.
- Polygon booleans (`stringops.boolean`, CLI `string boolean`, editor
  operations against the background set): plan only, even-odd rule inside
  each set, holes returned as clockwise strings (there is no polygon-with-
  holes type). Regions that touch at a single point may come out as one
  figure-eight string. z on the result comes from the source boundaries;
  where two boundaries coincide one of them is used. Checked against an
  independent point-in-polygon test on 8,000 random star and rectangle
  cases.
- Offset: plan only (the vertical shift is constant along the string, so a
  string with varying z is moved up or down rigidly). Closed strings use the
  positive winding fill of the raw offset (holes that an outward offset
  encloses are dropped). Open strings keep the parts at the full distance
  from the source; a string that folds back on itself may give several
  pieces or none. Round joins are circumscribed polylines (10 degree steps
  by default), so their corners lie up to 0.4 % beyond the distance.
  Checked on 6,000 random star polygons and open walks; a 4,000-point
  string takes under a second.
- Toe design (`pit design-toes`, GUI "Taban çizgisinden pit tasarımı"):
  benches are expanded on a raster with the same distance-transform
  envelope as the optimised-pit bench design (rounded corners, raster
  resolution); a toe's floor is the mean z of its points; the ramp starts
  at the deepest floor. No interactive bench-by-bench editing of crests.
  Smoke-tested only.

## Grade control

- `gradecontrol` (GUI "Tenör kontrolü", CLI `gc`): blasthole grades from a
  CSV interpolated by inverse distance in plan (no kriging, no conditional
  simulation, no economic dig-line optimisation by profit), classes from
  grade cut-offs, majority-filter smoothing to a minimum mining width,
  raster dig lines (staircase edges at the cell size, no simplification).
  One blast outline per run; no blast movement correction; no monthly
  shot sequencing (short-term scheduling is not implemented yet).

## Dump sequencing and haul distance

- `pitopt.fleet.dump_schedule` (GUI "Ekipman" → "Döküm sahaları"): waste
  fills the dumps nearest first up to their capacity; haul distances are
  given per dump (no road network or shortest-path routing, no lift-by-lift
  dump elevation, no rehandle). Waste beyond the total capacity is reported
  and costed at the farthest dump. Smoke-tested only.

## Solid tools

- `solidtools` (GUI Yüzey menu "Katı doğrula...", "Katı Boolean...", "Katıyı
  yüzeyle kes...", "Katıyı düzlemle kes..."; CLI `solid verify|boolean|join|
  cut|plane-cut|properties`): booleans and cuts are exact on the triangles
  (Manifold kernel, ADR-0012). Inputs must be closed and consistently
  oriented; problems are reported, repair merges vertices, drops bad
  triangles and orients shells (holes are not filled; no self-intersection
  test or removal: a self-intersecting input gives an undefined result).
  The tolerance can merge features finer than it (volume change at most
  tolerance x area); use 0 for no simplification. Shells thinner on average
  than the tolerance (touching solids) are dropped from results. Surface
  cuts keep only the part inside the surface footprint (the rest is
  reported as "outside"); a surface outline with pinched corners (two
  triangles meeting at one point) may be refused by the kernel. No solid
  slicing into many parallel sections in one step yet, no solid from
  surfaces "between two surfaces" tool yet.

## Haul roads

- `haulroads` (CLI `haul`, GUI "Taşıma yolu mesafesi"): shortest route along
  road strings (Dijkstra on string vertices). Roads join only where vertices
  lie within the snap tolerance; crossings without a shared vertex are not
  junctions. Ramp/flat split by a single grade threshold; no rolling
  resistance, rimpull curves or speed limits per road. The fleet page
  ("Mesafeleri yol ağından al") fills the plant distance and the haul of the
  dumps already listed from routes out of one pit exit point; the in-pit leg
  and the ramp stay modelled from the bench lift. Smoke-tested only.

## Data exchange (OMF)

- `io.omf_io` (CLI `omf export|import`, GUI File menu): OMF v1 through the
  MIT `omf` package. Block models on regular grids only (rotation about z;
  dipping or sub-blocked models and non-uniform tensors are skipped), numeric
  cell attributes only; surfaces export their plan triangulation and import
  as points (re-triangulated in plan); closed or tagged triangle surfaces
  import as solids; drillholes export as desurveyed traces only (no interval
  data). Cell order assumed i fastest (OMF convention); round trip tested
  in MineCore only, not yet against Leapfrog/Deswik files.

## Survey surfaces and volumes (catalogue OC06, OC07)

- Breaklines are honoured by a conforming Delaunay triangulation (segments
  are split at midpoints until every piece is a triangle edge; the new
  vertices are stored with the surface). It needs no new dependency, but a
  very dense breakline set can add many vertices. Spot points within the
  merge tolerance of a breakline are dropped (the breakline wins); breakline
  crossings with different elevations are refused with their location.
- Not yet: surface union (lowest or highest of two surfaces, "latest pit
  surface" = min(topography, survey)), catalogue OC06 step 6. Clipping a
  surface that already has a boundary is refused (rebuild it with the
  combined boundary).
- DXF reading: ASCII only (binary DXF refused); POINT, LINE, POLYLINE (2-D,
  3-D, polyface), LWPOLYLINE and 3DFACE. Arcs, splines, polygon meshes and
  block inserts are skipped and counted. The GUI asks only for the boundary
  layer and the longest-edge limit; every other layer feeds points and
  breaklines (the CLI chooses layers per role).
- Section method: straight sections perpendicular to the axis segment at
  each station; on a curved axis, sections near a bend can overlap or leave
  wedges (no curvature correction). The mid-section area for the
  prismoidal rule is measured on a real section at mid-interval. Sections
  run in the CLI only (no GUI yet) and ignore `--limit`.
- Tonnes use one density given by the user; density from a block model is
  not yet used. The thickness map is a CSV grid (`--grid-csv`); no colour
  map or contour plot yet.

## Stockpile volume and month-end survey (catalogue OC08, OC09)

- Stockpile outline: drawn by the user (closed string). The automatic
  outline proposal from slope and height difference (OC08 step 1) is not
  done; nor is the orthophoto view with outlines (needs OC13).
- Plane and boundary bases take outline elevations from a 3D outline, else
  from the pile surface; a string set whose z values are all zero is
  treated as a 2D outline. The plane fit RMS is reported, no threshold is
  applied (the user judges it).
- Pile density is one value per survey with its measured date and source;
  there is no shared material table yet (UF17 stockpile model link is open).
  Stored surveys are project objects (`stockpile_survey`); the change is
  against the latest earlier survey date of the same pile name.
- Month-end block intersection samples `samples x samples` vertical lines
  per block; exact for level cuts, converging for sloping surfaces. Only the
  parent block grid is used (no sub-blocks). Material is from user grade
  limits (one grade attribute) or a category attribute; multi-element rules
  need a calculator attribute first.
- Truck count comparison takes one load count and one t/load for the
  period (UF15 truck records are not linked yet). Dump fill is reported as
  the exact fill volume only, not split by dump.
- No coloured map of mined blocks by material yet (OC09 step 6); the table
  goes to CSV (`minecore survey month-end --csv`). Survey reports with an
  audit trail (OC20) are next.

## Point clouds (OC11, OC14; ADR-0013)

- Clouds are processed in memory. Large LAS/LAZ files can be thinned while
  reading (exact for lowest, highest, centre); median thinning and all other
  tools need the cloud in memory. No out-of-core tiles.
- E57 (laser scanners) and PLY are not read yet; text input reads x, y, z
  and the LAS-like columns intensity, classification, red, green, blue.
- The ground filter (SMRF) uses square windows, not disks, and has no low
  outlier step of its own: run the outlier filter first. On pit walls the
  slope parameter must be raised (0.5-0.7 kept 10 m benches with 70 degree
  faces in the synthetic test). Only ground / non-ground is classified (no
  vegetation, building or vehicle classes).
- Deviation is vertical (z of the point minus z of the surface), not along
  the surface normal; walls and overhangs (underground scans) need normal
  distances (OC16). Volumes from the deviation grid use the mean dz of the
  points in each cell times the full cell area.
- Discontinuity extraction (OC15 rest) and orthophotos (OC13) are not done;
  bench crest/toe lines and check point accuracy (OC12) are (below). The 3D view draws at
  most one million points and cannot pick a single point.
- Catalogue validation numbers for OC11/OC14 (owner's file
  `09_olcme_cbs.txt`) could not be read this session; tests use synthetic
  data with known answers.

## GIS layers and licence boundaries (catalogue OC17, OC18)

- GIS import stores lines and polygon rings as string sets; point features
  are counted and skipped (no point-set object yet). Attributes other than
  the one copied to the string layer are not kept in the project.
- Not read: MultiPatch shapefiles, GeoPackage curve/surface/TIN geometries
  and extended types, KML ground overlays and network links, KMZ (zip).
  Raster layers (GeoTIFF) and DWG are not supported.
- Elevations pass through every transformation unchanged (no geoid model);
  KML altitudes are written as given with altitudeMode absolute.
- ED50 <-> ITRF96 uses the PROJ/EPSG operation for the area (published
  accuracy about 2 m). The official parameters used by the licensing
  authority were not reviewed; a user can type a PROJ string with its own
  `+towgs84` 7 parameters as the licence CRS.
- The licence check treats the licence as a vertical prism. The largest
  distance outside is taken at vertices and points every `step` m (exact
  for the clearance inside and for lengths, areas and solid volumes); blocks
  are judged by their centroid.

## Survey computations (catalogue OC02, OC03)

- Network adjustment is 2D only: no levelling or trigonometric heights, no
  3D networks, no free (minimally constrained) networks; control points are
  held fixed, not weighted.
- Observations must be horizontal grid distances and directions: slope
  reduction, atmospheric correction and the projection scale factor are
  applied by the user before input.
- Raw total station observations (angles, slope distances) are not read
  into the network adjustment; the observation file is MineCore's own text.

## Field survey data and stake-out (catalogue OC04, OC05)

- Point formats: delimited text and Leica GSI-8/16 point records (words 11,
  71, 81, 82, 83) only. GSI feet units, GSI raw observations (21/22/31),
  Trimble JobXML/DC, Topcon and NETCAD NCN files are not read.
- Code lists are MineCore's own `code;layer;kind;surface` text; vendor
  feature-code libraries (FXL etc.) are not imported. No curve / arc codes,
  no rectangle-from-two-points, no offsets in the field code.
- Stake-out output is a point list (CSV/DXF) to load into the instrument;
  no direct upload to controllers. Stake-out of surfaces on a grid and
  road-style cross-section stake-out are not built.

## Underground scan conformance (catalogue OC16)

- Drive sections are vertical (perpendicular to the plan direction); on
  steep ramps the area is the vertical-section area, not the area normal to
  the slope (factor cos(gradient), 1 % at 1:7).
- The scanned outline is a median radius per angle bin from the profile
  centroid: undercuts that fold back (not star-shaped) and junctions are
  not represented; empty bins are interpolated (see coverage).
- Stope ELOS by wall uses grid sampling of the overbreak (cell size is a
  user input); the total overbreak is exact. No CMS raw formats are read:
  the scan void must be a closed solid (OBJ/STL/DXF 3DFACE).
- No tonnes/grade dilution from the block model yet; tonnes use one density.

## Bench crest/toe lines and bench geometry (catalogue OC15)

- Crest/toe lines are traced on a grid: their plan position is good to
  about half a cell. The measured angles, heights and berms come from
  profiles on the TIN (sample step 0.1 m by default), not from the lines.
- Discontinuity (joint plane) extraction from point clouds, part of OC15,
  is not built yet.
- Ramps and other sloping surfaces steeper than the face limit are traced
  as faces; berms narrower than the profile step are not seen.

## Survey logbook and monthly report (catalogue OC20)

- The PDF report is plain text pages (monospace tables), not a designed
  template; no company logo, no plots. Month-end excavation results are
  not stored in the project, so they enter the report as CSV tables.
- Logbook entries cannot be edited or deleted from the CLI/GUI yet.

## Bench crest and toe lines (catalogue OC15 part)
- One face angle for the whole surface: a triangle is face or bench by its
  own slope only. Noisy scans give short pieces and ragged lines; clean the
  cloud first (outliers, thinning) and use the minimum length. Rounded crests
  put the line where the slope first reaches the face angle.
- Lines follow surface triangle edges (zig-zag on a coarse TIN); the
  Douglas-Peucker tolerance thins them but does not smooth them.
- The design check gives unsigned plan distances (no sign for "behind" or
  "in front of" the design line), and each extracted line is compared with
  the nearest design line of its kind, not with a matched bench.
- Discontinuity (joint set) extraction from scans is not done.
- Catalogue validation numbers (`09_olcme_cbs.txt`) were not available;
  tests use a straight benched wall and a conical pit with exact lines.

## Blast prediction (catalogue DP06-DP09)

- Fragmentation is Kuz-Ram with the Cunningham (1987) uniformity index; no
  timing (Kuz-Ram 2005 delay term), no xmax from joint spacing, no
  calibration to measured fragmentation (image analysis) yet.
- Vibration site law is one line for all records: no frequency analysis,
  no per-direction laws, no USBM/DIN frequency-dependent limit curves.
- Flyrock is the empirical Richards and Moore model; the site constant k
  must come from site observation.
- Not linked to the drill-and-blast design dialog yet: values are typed.

## Discontinuities and kinematics (catalogue JT01-JT05)

- Kinematics are the Markland tests with lateral limits (counts and %),
  not factors of safety; no Hocking refinement for wedges sliding on one
  plane, no direct toppling. Limit-equilibrium analyses (JT19-JT21) are
  separate catalogue items.
- Sets come from k-means with a user set count; no automatic choice of
  the number of sets, no Bingham statistics.
- Alpha/beta uses a top-of-core reference; bottom-of-core users add 180.
## Pillar design (catalogue JT37)
- Tributary area load only: no abutment/span effects (pressure arch),
  no numerical stress; uniform pillars. Strength coefficients are user
  inputs and only as good as their calibration to the site; no
  probabilistic FS.

## Block toppling (catalogue JT21)
- Simplified Goodman-Bray geometry: rectangular blocks on one planar base
  (the original stepped base and its a1/a2/b constants are not used),
  block height at the centreline, side contact at the top of the lower
  neighbour. No flexural toppling, no water or anchor forces per block,
  no rounded-edge correction. Results differ from the textbook worked
  example by the geometry simplification.

## Inclinometer (catalogue JT46)
- Traversing probe only, bottom of casing assumed fixed (no top-fixed
  reduction from a surveyed collar); no bias-shift or rotation
  corrections, no spiral survey; vendor files must be converted to the
  CSV first (no proprietary format readers).

## Slope geometry and Q support (catalogue JT23/JT39)
- Slope geometry is a single section of identical benches; varying bench
  heights, stacked sectors and backbreak/achievable face angle are not
  modelled here (pit design itself uses `pitopt.benchdesign`).
- Q support gives the formulas only; the Grimstad-Barton chart support
  category (bolt spacing, shotcrete thickness) is not digitised.

## Slope monitoring (catalogue JT42-JT44)
- Reads prepared coordinate CSVs only; no live link to total stations,
  GNSS receivers or radar (JT41, JT45), no atmospheric/ATR corrections.
- Velocity is the vector change over the window; no filtering of noisy
  readings besides the window. Inverse velocity is a linear Fukuzono fit
  from a user onset: a trend extrapolation, not a failure guarantee.
- TARP gives the level name only; actions and notifications are not sent.

## Plane failure (catalogue JT19)
- Hoek-Bray 2-D block only: tension crack in a horizontal upper surface
  behind the crest; no crack in the face, no inclined upper slope, no
  curved or stepped planes. Water is the triangular crack/uplift case.
- Linear Mohr-Coulomb on the plane (no Barton-Bandis); deterministic FS
  only (probabilistic FS is JT16). Bolt force is per metre of slope run.

## Rock mass classification (catalogue JT07/JT08/JT10)
- RMR89 ratings use the interpolated charts for UCS, RQD and spacing and
  the table classes for condition and groundwater; no RMR14, no MRMR.
  The orientation adjustment is typed by the user, not derived.
- GSI from RMR89'/Q' is an empirical estimate; no chart picker for GSI.
- SMR covers planar and toppling (Romana 1985/Tomás 2007 F1-F3 forms);
  wedge SMR and continuous SMR are not included.
- Hoek-Brown values (sigma_ci, mi, D) are user inputs; the Mohr-Coulomb
  fit uses the Hoek 2002 closed form, not a fit to a user stress range.
  These are engineering estimates, not a design sign-off.

## Check point accuracy (catalogue OC12)
- Only the accuracy report: MineCore does not do the photogrammetric
  adjustment (bundle block, GCP weighting); the product comes from the
  drone software. Points are matched by name; there is no automatic GCP
  target detection on images.
- Surface mode is vertical only (DSM elevation at the point minus its
  surveyed height); horizontal accuracy needs points picked on the product.
- NSSDA 95 % values assume normally distributed errors without bias; a
  large mean (systematic error) is reported but not removed. The 3 x RMSE
  blunder test cannot flag anything with fewer than 10 points (one error
  can be at most sqrt(n) x RMSE).
- No vegetated / non-vegetated split (ASPRS VVA); limits are the user's.

## Assay QA/QC: CRM and blanks (catalogue JK10, JK11)
- Works on a CSV in laboratory order; it is not yet linked to the project
  drillhole database (assays are not flagged in the project).
- `<x` (below detection) is read as x; negative lab codes are taken as is.
- Westgard rules run per standard over the whole file, not reset per batch.
- Drift is a linear slope over row number, not over analysis date.
- No PDF QC report.

## Duplicates and umpire lab (catalogue JK12, JK13)
- Pairs come from one CSV (one row per pair); pairing originals with
  duplicates by sample id inside the drillhole database is not done.
- Thompson-Howarth drops the incomplete last group and assumes normal,
  pair-independent errors; a negative sigma0 is reported as fitted.
- RMA standard errors assume bivariate normality; no robust or weighted
  regression and no bootstrap intervals.
- Umpire significance uses the paired t test only (no sign/Wilcoxon test).

## Bulk density (catalogue JK14)
- Measurements come from one CSV with x,y,z for spatial use; density
  intervals are not yet read from the drillhole database or desurveyed.
- Gamma-gamma logs are only taken as an already calibrated `density`
  column (method direct); no log calibration against core.
- Inverse distance assignment uses isotropic search, no octants, no
  kriging of density and no density-weighted grade estimation.
- Regression is ordinary least squares on block grade estimates; the
  regression bias from smoothed estimates is not corrected.

## Contact analysis and top cut (catalogue JK17/JK18)
- Contact distances are downhole along the hole, not true 3D distance to a
  modelled contact surface; oblique intersections overstate distances.
- Contacts with A above B and B above A are pooled; no separate profile per
  direction yet.
- The hard/soft indication is a statistical aid (Welch test + transition
  distance with user alpha and tolerance), not a geological decision.
- Top cut: no metal-at-risk simulation (Parker) and no distance-limited
  high-yield restriction in estimation; the log-probability break is one
  two-line fit on the upper half of the data, a candidate only.
- `topcut --apply` caps every row of the file, also with `--only`.
- Negative values used as below-detection codes are read as numbers.

## Exploratory statistics (catalogue JK15)
- Box plots and statistics read one CSV; the domain must be a column of
  that file (no join with a separate lithology log here, unlike `contact`).
- Kruskal-Wallis is unweighted (each sample counts once, whatever its
  length).
- No linked selection between a plot and the 3D view, and no polygonal or
  nearest-neighbour declustering yet (cell declustering exists).

## Exploration geochemistry (catalogue JK16)
- Values below detection are replaced by a user fraction of the detection
  limit; no robust ROS or EM imputation for censored data.
- Anomaly thresholds are univariate and global: no regression on
  catchment or lithology (no residual anomalies), no spatial context.

## Kriging neighbourhood analysis (catalogue JK30)
- Test blocks are typed or read from a CSV; there is no automatic choice of
  well- and poorly-informed blocks and no picking in the 3D view.
- One search ellipsoid shape scaled by factors; separate ellipsoid shapes,
  octant search and per-pass neighbourhoods are not compared.
- Weights are reported in a CSV, not yet drawn in the 3D view.
- The catalogue's own validation numbers for JK30 were not available to the
  cloud session; tests use analytic cases and agreement with the engine.

## Domain modelling by clustering (catalogue JK26)
- Clusters use geochemistry only; sample position (spatial contiguity) is
  not a variable, so clusters can be spatially scattered.
- k-means assumes round clusters of similar spread in the chosen basis.
- Silhouette over k is computed on at most 5000 samples (seeded subset).

## Variogram tools (catalogue JK28, partial)
- Not yet: interactive model fitting with live curves on the measures;
  the LMC fits only the sills (structure types and ranges are inputs).
- Cross variograms and the LMC use isotopic samples only (every variable
  present); heterotopic data and pseudo-cross variograms are not handled.
- The LMC is fitted to one experimental direction at a time; for an
  anisotropic model the ranges come from the user's ellipsoid.
- Cokriging with the fitted LMC is not implemented yet (catalogue JK29).
- Pair sets above `max_pairs` (default 5 million) are a seeded random
  subset, so very large files give slightly sampling-dependent values.
- The variogram map bins offsets to the nearest cell; there is no angular
  tolerance inside a cell.

## Kriging search (catalogue JK29, partial)
- Sector and per-hole limits examine at most 4096 nearest candidates per
  target; with denser data inside the ellipsoid a far sector can be missed.
- Sectors are the signs along the ellipsoid axes; quadrants ignore the
  minor axis. The minimum-sector rule counts sectors of the samples kept.
- The local mean for simple kriging is read from the block holding each
  sample; samples outside the model are left out.
- Not yet: cokriging with the fitted LMC, parent cell / sub-block
  estimation, 3D display of the weights of one block (KNA writes them).
