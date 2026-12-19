# Session handoff

Updated: 2026-12-15 (architect: JK30 KNA thread; daily PR run, JK16 in three PRs).
Resume file for a fresh session: `docs/RESUME_PROMPT.md`.

## Owner direction (binding)
- Windows 11 only. Wants a usable program fast, accepts some bugs, tests the GUI
  himself. Reply in Turkish, short, plain. He is not a GitHub user.
- Commit, push, open the PR and merge without asking when CI is green
  (owner, 2026-11-28; replaces the 2026-11-18 ask-first rule).
- Overnight 2026-10-25: work without asking until 09:55 TR (06:55 UTC), or 11:55
  TR if he does not answer; skip blockers and report them.
- Target depth: Datamine (Studio RM + NPVS + OP) as one integrated program.
- Open-source libraries welcome if permissive (MIT/BSD/Apache); no GPL.

## State
- 2026-12-19 (latest): kriging search, catalogue JK29 (partial), three
  PRs from the daily run. mc-core `Selection` sector search: quadrants or
  octants of the search ellipsoid, max samples per sector, min occupied
  sectors (Python `Search(sectors=, max_per_sector=, min_sectors=)`); the
  candidate pool grows (to 4096) when sector or hole limits skip samples.
  Simple kriging with a locally varying mean (`estimate(local_mean=)`,
  `estimate_blocks(local_mean="attr")`). Search passes with their own
  ellipsoid, orientation and sample counts. CLI `bm estimate --sectors
  --per-sector --min-sectors --local-mean --pass-ellipsoid`; estimate
  dialog fields. Still open in JK29: cokriging with the LMC, parent cell
  and sub-block estimation, 3D weight display; JK25 LVA.
- 2026-12-18: more JK28 variography, three PRs from the daily
  run. `estimation.indicator_vg`: indicator variograms at grade or
  quantile cutoffs with p(1-p) sills and standardised curves (CLI
  `variogram-indicator`). `estimation.crossvg`: matrix of direct and
  cross variograms for isotopic samples with codispersion (CLI
  `variogram-cross`). `estimation.lmc`: linear model of coregionalisation
  fitted by Goulard-Voltz with PSD projection, user structure types and
  (anisotropic) ranges, JSON plus one direct model per variable for
  kriging/KNA (CLI `variogram-lmc`). `vgmeasures.lag_pairs` is the shared
  pair selection. Menu Kestirim (three entries), command words
  INDVARYOGRAM, CAPRAZVARY, LMC. Still open in JK28: interactive
  model fitting with live curves; cokriging itself is JK29.
- 2026-12-17: variogram tools, catalogue JK28 (partial), three
  PRs from the daily run. `estimation.nscore`: normal score transform
  (weighted Hazen, tie averaging) with table and back-transform with
  linear tails (CLI `nscore`, `backtr`). `estimation.vgmeasures`:
  directional semivariogram, correlogram, pairwise relative and madogram
  with azimuth/dip/tolerance/bandwidth and down-hole option (CLI
  `variogram`). `estimation.vgmap`: variogram map in a horizontal or
  vertical plane with slab thickness, direction scan for greatest and
  least continuity (CLI `variogram-map`). Menu Kestirim > "Normal skor
  ...", "Variogram ölçüleri...", "Variogram haritası..."; command words
  NORMALSKOR, VARYOLCU, VARYHARITA. Still open in JK28: interactive
  model fitting on these measures, cross variograms/LMC, indicator
  variograms. Next: rest of JK28, JK29, JK25 LVA.
- 2026-12-16: domain modelling by clustering, catalogue JK26,
  three PRs from the daily run. `minecore.cluster`: clr/log/standardised
  log basis from `minecore.geochem`; k-means++ (user seed and restarts,
  clusters numbered by size) with inertia and silhouette over a k range;
  full-covariance Gaussian mixture by EM from k-means (clr fitted in ilr
  coordinates), BIC scan, posterior probabilities; comparison with the
  lithology (same file, key join, or lithology log at the sample
  mid-depth): contingency table, majority lithology, ARI, Cramer's V.
  CLI `geochem-cluster [--method gmm]`, `cluster-compare`; menu Sondaj >
  "Jeokimya: ..." (two entries), command words KUMELEME,
  KUMEKARSILASTIR. Sample data: the high-grade cluster maps 100 % to QV.
  Next: JK28/JK29 variogram and kriging gaps, JK25 LVA.
- 2026-12-15: kriging neighbourhood analysis, catalogue JK30
  (`minecore.estimation.kna`): for test blocks (typed or CSV) every
  combination of max samples x search factor x block size is kriged (OK or
  SK) with a numpy solver independent of the Rust engine (test: identical
  estimate, KV, KE, SoR). Reports KE, SoR, KV, Lagrange mu, negative
  weights (count, sum, share), SK mean weight; optional user KE/SoR targets
  flag scenarios. CLI `kna` (CSV or .mcproj + saved variogram), menu Blok
  Modeli > "Kriging komşuluk analizi (KNA)..." (`gui/kna.py`), command word
  KNA. Next in the area: JK28/JK29 variogram and kriging gaps.
- 2026-12-15: exploration geochemistry, catalogue JK16, three
  PRs from the daily run. `minecore.geochem`: multi-element CSV, `<DL`
  and optional `-DL` codes replaced by a user DL fraction; per-element
  thresholds on logs (mean + k SD, Tukey Q3 + k IQR, median + k MAD,
  percentiles; every k a user input) with a flag file; clr/alr
  log-ratios with the Aitchison variation matrix; PCA by SVD on clr
  (default), log or standardised log, scores/loadings CSV, biplot and
  scree. CLI `geochem-threshold`, `geochem-logratio`, `geochem-pca`; menu
  Sondaj > "Jeokimya: ..." (`gui/geochem.py`), command words ANOMALI,
  LOGORAN, PCA. Next: JK26 clustering (k-means/GMM on clr scores, compare
  with the lithology log), then JK28/JK29 variogram and kriging gaps.
- 2026-12-14: exploratory statistics, catalogue JK15, as three
  PRs from the daily scheduled run (2-4 genuine PRs per day, owner's
  request). `minecore.explore`: weighted Hazen quantiles; box plots by
  domain (user whisker factor, log box, user CV limit flag,
  Kruskal-Wallis); Pearson (weighted, pairwise) and Spearman matrices
  with OLS (slope SE) and RMA regression; QQ/PP of two domains or two
  files with weighted KS distance. CLI `stats-domain`, `stats-correl`,
  `stats-qq`; menu Blok Modeli > "Keşifsel istatistik: ..." (three
  entries, `gui/explore.py`), command words KUTUGRAFIK, KORELASYON,
  QQGRAFIK. Still missing in JK15: linked plot/3D selection, polygonal
  declustering. Next: JK16 geochemistry (log-ratio, PCA, anomaly
  thresholds), then JK28/JK29 variogram and kriging gaps.
- 2026-12-12: contact analysis and top cut, catalogue JK17/JK18
  (`minecore.contact`: interval CSV hole/from/to/grade, domain from a column
  or a separate lithology log by midpoint, Turkish headers found by the
  importer aliases; bad, zero-length and overlapping rows skipped and
  counted; runs per hole broken by a user max gap; signed downhole distance
  to each A|B contact, bins of user width to a user max distance,
  length-weighted means; near-contact Welch test, far field = outer half of
  the sampled distance, transition distance (user tolerance and z from
  alpha, towards the other domain); indication hard / soft (sharing
  distance) / no boundary. `minecore.topcut`: Parrish deciles and top
  percentiles by length, user thresholds t1-t3, cumulative CV, two-line
  log-probability break, cap table, `<grade>_cap` CSV in the source
  delimiter). CLI `contact`, `topcut`; menu Blok Modeli > "Üst kesme
  seçimi..." and "Kontak analizi..." (`gui/gradeanalysis.py`), command
  words USTKESME, KONTAK. Next in the area: JK15 statistics (box plots by
  domain, scatter/correlation, QQ/PP), JK16 geochemistry.
- 2026-12-11: bulk density, catalogue JK14 (`minecore.density`:
  CSV per piece; Archimedes, paraffin wax (user wax density), caliper or
  direct; oven dry mass gives moisture and dry density; user plausible
  range; per-domain length-weighted mean/SD/CV/percentiles; multiple linear
  regression on grade columns with SE/R2/RMSE; block assignment in order
  IDW (same domain, user radius/min/max/power) -> regression on block
  grades (clipped to measured range) -> domain mean -> user default, with
  `<name>_src` 1-4). CLI `density`, `density-assign`; menu Sondaj >
  "Yoğunluk: ölçüm, istatistik, blok modele atama..." (`gui/density.py`),
  command word YOGUNLUK. Next in the area: JK15 statistics, JK17 contact
  analysis, JK18 top cut.
- 2026-12-11: duplicates and umpire lab, catalogue JK12/JK13
  (`minecore.qaqc_pairs`: one CSV row per pair, user columns A/B and an
  optional group column (duplicate type); pairs under a user minimum mean
  skipped; HARD/HRD, share within a user HARD limit vs a user pass share,
  RMS CV, Thompson-Howarth sigma0 + k c with precision at user grades, RMA
  with SE and t intervals; umpire: paired t interval and p, relative bias,
  slope-not-1 / intercept-not-0 flags, QQ plot). CLI `qaqc-dup`,
  `qaqc-umpire`; menu Sondaj > "QA/QC: duplikat kesinliği..." and "QA/QC:
  hakem laboratuvar yanlılığı..." (`gui/qaqcpairs.py`), command words
  DUPLIKAT, HAKEMLAB. Next in the area: JK14 density, JK15 statistics.
- 2026-12-09: assay QA/QC, catalogue JK10/JK11 (`minecore.qaqc`:
  one CSV in lab order with sample,type,batch,standard,<grade>; CRM library
  CSV standard,expected,sd; z scores, user-chosen Westgard rules 1-2s
  warning, 1-3s, 2-2s, R-4s, 4-1s, Nx; bias %, SD ratio, drift per 100
  rows, failed batches; blanks over a user threshold (absolute or DL x
  factor) with the preceding routine sample and carry-over correlation;
  CSV flags and PNG control charts). CLI `qaqc`, menu Sondaj > "QA/QC:
  standart (CRM) ve kör numune kontrolü...", command word QAQC. Next in
  the same area: JK12 duplicates (HARD/HRD, Thompson-Howarth), JK13
  umpire lab.
- 2026-12-08: pillar design, catalogue JT37
  (`minecore.geotech.pillars`: tributary area load for square, rectangular
  and rib pillars, effective width 4A/C, strength by user-coefficient power
  law, linear (Obert-Duvall/Bieniawski form) or Lunder-Pakalnis; FS and
  the pillar width for a target FS). CLI `geotech pillar`, tab in the rock
  mass dialog, menu "Yeraltı: topuk tasarımı...", command word TOPUK.
- 2026-12-08: block toppling, catalogue JT21
  (`minecore.geotech.toppling`: Goodman-Bray recursion from the top block,
  toppling/sliding/stable per block, toe force P0, FS on tan phi by
  bisection; simplified geometry: planar common base, block height at the
  centreline, contacts at the lower neighbour's top). CLI `geotech
  toppling`, tab in the rock mass dialog, menu "Şev duraylılığı: blok
  devrilmesi...", command word DEVRILME. Tests: single-block toppling and
  sliding criteria, force and moment balance of every block, FS zeroes P0.
- 2026-12-08: inclinometer, catalogue JT46
  (`minecore.geotech.inclinometer`: CSV date,depth,a0,a180,b0,b180; dev =
  L (R0 - R180) / 2K, cumulative from the fixed bottom, minus baseline;
  resultant and azimuth from the A0 groove azimuth; checksum spread; shear
  zones over a user threshold; CSV and PNG profiles). CLI `inclinometer`,
  GUI Açık Ocak > "İnklinometre..." (`gui/inclinometer.py`), command word
  INKLINOMETRE. Test: synthetic 6/8 mm shear at 10 m recovered exactly.
- 2026-12-08: slope geometry and Q support, catalogue JT23/JT39
  (`minecore.geotech.slopegeom`: inter-ramp and overall angle with ramps,
  berm or face angle for a target IRA, toe/crest profile CSV, modified
  Ritchie berm as reference; `minecore.geotech.qsupport`: De, maximum
  unsupported span, bolt lengths, roof/wall support pressure, ESR a user
  input). CLI `geotech slope-geometry|q-support`, GUI tabs in the rock mass
  dialog, menu "Basamak, berm ve genel şev açısı; Q tahkimat...", command
  words SEVGEOMETRI and QTAHKIMAT.
- 2026-12-08: slope monitoring, catalogue JT42-JT44
  (`minecore.geotech.monitoring`: CSV point,time,east,north,elevation;
  displacement since first or baseline reading, velocity over a user
  window, Fukuzono inverse velocity fit from a user onset with failure
  time and R2, user TARP levels; CSV table and PNG charts). CLI
  `slope-monitor`, GUI Açık Ocak > "Şev izleme..." (`gui/slopemonitor.py`),
  command word SEVIZLEME. Test: synthetic constant velocity and a
  Fukuzono series with known failure time.
- 2026-12-08: plane failure, catalogue JT19
  (`minecore.geotech.planar`: Hoek-Bray block with tension crack in the
  upper surface, crack water U/V, horizontal seismic coefficient, bolt at a
  plunge, critical crack depth, bolt force for a target FS, FS vs water
  fill). CLI `geotech planar`, GUI Açık Ocak > "Şev duraylılığı: düzlemsel
  kayma..." (`gui/planar.py`), command word DUZLEMSELKAYMA. Test: FS
  equals an independent vector force sum with polygon area.
- 2026-12-08: rock mass classification, catalogue JT07/JT08/JT10
  (`minecore.geotech.rockmass`: RMR89 ratings, Barton Q, GSI from RMR89'/Q'/
  Jcond, Romana SMR with F1-F4, Hoek-Brown 2002 with mb/s/a, global
  strength, Mohr-Coulomb fit over sigma3max (user value or slope/tunnel
  formula) and Hoek-Diederichs Erm). CLI `geotech rmr|q|smr|hoek-brown`,
  GUI Açık Ocak > "Kaya kütlesi..." (`gui/rockmass.py`), command word
  KAYAKUTLE. Tests: hand-computed RMR/Q/SMR and an independent least-squares
  check of c'/phi'.
- 2026-12-08: geotechnics start, catalogue JT01-JT05
  (`minecore.geotech.discontinuities`, CLI `geotech stereonet|sets|
  kinematic`, GUI Açık Ocak > "Süreksizlikler..." (`gui/geotech.py`),
  command word STEREONET). Input dip/dipdir, RHR strike/dip, oriented-core
  alpha/beta (top-of-core reference, clockwise looking down hole; checked:
  angle to the core axis equals alpha for random cases). Lower-hemisphere
  equal-area/equal-angle nets, 1 % counting-circle density, axial
  spherical k-means sets with Fisher K and 95 % cone, Terzaghi weights
  with a user cap, Markland planar/wedge/flexural-toppling tests with user
  friction and lateral limit.
- 2026-12-08 (latest): blast prediction, catalogue DP06-DP09
  (`minecore.blastperf`, CLI `blast-predict frag|vibration|vibration-fit|
  airblast|flyrock`, GUI Açık Ocak > "Patlatma tahmini..."
  (`gui/blastpredict.py`), command word PATLATMATAHMIN). Kuz-Ram X50 and
  Cunningham uniformity, Rosin-Rammler and Swebrec (b from n so the slopes
  match at X50); PPV = K SD^-alpha with square/cube-root scaling, site law
  fitted to monitoring records with a one-sided Student-t upper line, max
  charge per delay for a PPV limit; airblast Pa and dB(L); Richards and
  Moore flyrock (face burst, cratering, rifling) times a user safety
  factor. All constants and limits are user inputs. Another thread merged
  `benchlines.py` (crest/toe vs design lines, PR #91); `survey benches`
  (this thread) measures face angle/height/berm by profiles: both kept.
- 2026-12-08 (latest): survey logbook and monthly report, catalogue OC20
  (`minecore.survey.logbook`). Logbook entries are project objects
  (`survey_log`): date, kind, surveyor, instrument, CRS, files, note and an
  optional control check (measured vs known control points; dY, dX, dZ,
  plan residual against user tolerances; unmatched names listed). Monthly
  report: entries, control checks, stockpile surveys of the month with the
  change since the previous survey, extra CSV tables; text and A4 PDF
  (matplotlib text pages, signature lines). CLI `survey log|log-list|
  report`; GUI Açık Ocak > "Ölçme kayıt defteri..." and "Aylık ölçme
  raporu" (`gui/surveylog.py`), command words OLCUMKAYIT, OLCUMRAPOR.
  `survey_command` now dispatches project subcommands through a dict.
- 2026-12-08 (latest): bench crest/toe lines and as-built bench geometry,
  catalogue OC15 (`minecore.survey.benches`). Surface gridded at a user
  cell; cells steeper than the user's face limit are face (small patches
  dropped); the face outline is traced (contour of the indicator at 0.5)
  and each vertex classed crest/toe by the ground beside it. Profiles down
  the steepest descent every N m along crests, sampled on the TIN: face
  height, face angle, berm width; checked against user design values and
  tolerances (all five required together). CLI `survey benches`; GUI Açık
  Ocak > "Basamak tepe/topuk çizgileri..." (`gui/benchcheck.py`), command
  word BASAMAKKONTROL. Tests `tests/python/survey/test_benches.py`
  (staircase 70 deg / 10 m / 8 m berm recovered, design pass/fail).
- 2026-12-08 (latest): underground scan conformance, catalogue OC16
  (`minecore.survey.excavation`). Drives: floor centreline string + design
  profile (arched: width, wall, rise; or a custom u,v file); vertical
  sections every N m, scan points within a slice projected, radius per
  angle bin around the profile centroid (median of points within the user
  search distance), exact ray-cast design radius; over/underbreak and
  actual area per section, max radial over/underbreak, coverage; floor left
  out unless asked (taken as designed); volumes by average end area.
  Non-star-shaped profiles are refused. Stopes: design vs CMS solid by
  exact booleans: overbreak, underbreak, unplanned dilution %, ore loss %,
  ELOS (Clark and Pakalnis) total and by wall (hangingwall/footwall from
  the user's dip direction, back, floor, ends; overbreak sampled on a grid
  and given to the nearest design face). CLI `survey drive-scan|stope-scan`;
  GUI Açık Ocak > "Yeraltı tarama..." (`gui/scanconform.py`), command
  words GALERITARAMA, PANOTARAMA. Tests `tests/python/survey/
  test_excavation.py` (arch area vs circular segment, box drive, circular
  ring pi(R^2-r^2), stope box 5 % dilution / 3 % loss / ELOS 0.5 m on HW).
- 2026-12-08 (accuracy): check point accuracy, catalogue OC12
  (`minecore.survey.accuracy`). Surveyed check points against the same
  points measured on a drone/lidar product (by name: dY, dX, dZ) or against
  a DSM surface (dZ only, points off the surface listed). Mean, std (n-1),
  RMSE per axis, RMSE_r, RMSE_3D, NSSDA 95 % (1.7308 RMSE_r, or 2.4477 mean
  RMSE when x/y differ with ratio >= 0.6; 1.96 RMSE_z), 3 x RMSE blunders,
  user RMSE limits pass/fail. CLI `survey accuracy`; GUI Açık Ocak >
  "Ölçme: kontrol noktası doğruluğu..." (`gui/accuracy.py`), command word
  DOGRULUK. Tests `tests/python/survey/test_accuracy.py` (hand-computed
  RMSE/NSSDA, unequal-axis rule, blunder among 20 points, tilted plane DSM)
  and `gui/test_accuracy_dialog.py`.
- 2026-12-08 (bench lines): bench crest and toe extraction, catalogue OC15
  part (`minecore.benchlines`). Triangles at or above the user's face angle
  are face, the rest bench; edges between a face and a bench triangle are
  crest (bench above) or toe (bench below), chained with the bench on the
  left; closed loops around a pit. Minimum plan length and optional
  Douglas-Peucker thinning. Design check: plan distance of samples every N m
  to the nearest design line of the same kind (layers named by the user),
  mean, max and share within tolerance. CLI `surface crest-toe`; GUI Açık
  Ocak > "Ölçme: basamak üst/alt kenarı..." (`gui/benchlines.py`), command
  word BASAMAKKENAR. Tests `tests/python/test_benchlines.py` (straight wall
  and conical pit with exact lines, UTM offsets, 0.5 m design offset) and
  `gui/test_benchlines_dialog.py`. Discontinuity extraction not done.
- 2026-12-08 (latest): field survey data and stake-out, catalogue OC04 +
  OC05 (`minecore.survey.fieldcodes`). Reads delimited point files (user
  column order) and Leica GSI-8/16 (words 11, 71, 81-83; metric units only).
  A user code list (`code;layer;kind;surface`) draws strings automatically:
  `CODE` or `CODE.n` (string number) plus control words for start / end /
  close (user settings, default B/S/K), several codes per point with `/`;
  unknown codes are counted and reported. Spot heights and breakline codes
  build a surface (`surfaces.build_surface`). Stake-out points every N m and
  at vertices with parallel offsets, z from a design surface or the string;
  stake-out check: chainage, signed offset, dz against user plan/height
  tolerances. CLI `survey field|stakeout|stake-check`; GUI Açık Ocak >
  "Ölçme: kodlu saha verisi..." and "Ölçme: aplikasyon..."
  (`gui/fieldsurvey.py`), command words SAHAVERI, APLIKASYON. Tests
  `tests/python/survey/test_fieldcodes.py`, `gui/test_fieldsurvey_dialog.py`.
- 2026-12-08 (later): survey computations, catalogue OC02 + OC03 / E-OL-03
  (`minecore.survey.network`). Y east, X north, bearings clockwise from
  north; angles in gon (sigma cc) or degrees (sigma arc seconds). COGO:
  bearing/distance, polar point, forward intersection, Tienstra resection
  (triangle relabelled clockwise; checked on 2000 random cases). Traverse:
  connecting or closed, clockwise angles back -> forward, angular misclosure
  spread equally, coordinate misclosure by compass (Bowditch) or transit
  rule; allowed misclosures are not built in. Network adjustment: 2D
  Gauss-Markov with direction sets (orientation unknown per station),
  distances (sigma mm + ppm), bearings; fixed control; approximations found
  automatically (oriented polar, intersection, resection) or APPROX lines;
  datum defect / singular normal matrix reported; sigma0 a posteriori,
  two-sided chi-square global test, redundancy numbers, Baarda w-test with
  a user significance level, 1-sigma and 95 % error ellipses. CLI `survey
  traverse FILE` and `survey adjust FILE` (`--csv`, `--dxf` with ellipses);
  GUI Açık Ocak > "Ölçme: poligon hesabı" and "Ölçme: en küçük kareler ağ
  dengelemesi" (`gui/surveycalc.py`), command words POLIGON, DENGELE.
  Tests `tests/python/survey/test_network.py` (exact traverse, 40 cc
  misclosure, +5 cm legs vs compass rule by hand, perpendicular distances ->
  circular 1 cm ellipse and 95 % factor, exact network recovered, 8 cm
  blunder found by the w-test) and the dialog test. Not yet: 3D/levelling
  networks, free networks (minimal constraints), slope-distance reduction
  and scale factor inside the tool, raw total station formats (OC04).
- 2026-12-08: GIS layers and licence boundaries, catalogue OC17 + OC18 /
  E-OL-08, E-CD-06 part. `minecore.io.gis` reads and writes ESRI Shapefile
  (.shp/.shx/.dbf/.prj/.cpg; PointZ, MultiPointZ, PolyLineZ, PolygonZ; also
  2D/M types on read), OGC GeoPackage 1.3 (sqlite3, GP binary header + ISO
  WKB, srs table, several layers per file), KML 2.2 and GeoJSON (RFC 7946,
  legacy `crs` member) with the standard library only. `minecore.gis`:
  import lines/polygon rings into a string set with the file's or the user's
  CRS (no CRS = error unless "as is"), export string sets (closed strings as
  polygons, islands as holes), collars, desurveyed traces, surface outlines
  in the project CRS or any CRS (KML/GeoJSON WGS 84). `minecore.licence`:
  licence from a corner list (name, Y, X or X, Y; order auto only when the
  values decide it) or a GIS polygon, in ED50 UTM / ITRF96 TM / any CRS;
  edges densified before the transformation; areas on the licence grid, in
  the project and on the ellipsoid (geodesic); corners shown in another CRS
  (ED50 <-> ITRF96, PROJ operation and published accuracy printed, 2.1 m for
  ED50 -> TUREF via ETRS89). Check (licence = vertical prism): exact plan
  length outside and minimum clearance (segment distances) for strings,
  deviated hole traces, surface outlines, solid edges; area outside for
  closed strings and surface footprints (`stringops.boolean`); volume
  outside for solids (Manifold intersection with the licence prism); block
  count/volume/tonnes outside and inside the safety band (optional selection
  attribute, density); safety distance is a user input (no default). CLI
  `gis layers|import|export`, `licence import|list|corners|check` (`--csv`,
  `--dxf` with the outside pieces); GUI Açık Ocak > "Ruhsat sınırı..." and
  "CBS katmanları..." (`gui/gis.py`), command words RUHSAT, CBS. Tests
  `tests/python/test_gis_licence.py` (round trips in all four formats,
  GeoPackage conformance, 200 ha ED50 rectangle: ellipsoid area by the UTM
  scale factor, 50 m outside length, 5000 m2 half-square, 16000 m3 cube
  slice, CLI) and `tests/python/gui/test_gis_dialog.py`. The point-cloud
  branch (OC11/OC14) was merged first, then this one. PRs are opened in the
  owner's signed-in browser because the project repository is still the
  old name (API refuses). Next: E-CD-06 rest (GeoTIFF, DWG via
  ODA is not permissive), OC13 raster layers, or OC20 survey reports.
- 2026-12-03: point clouds, catalogue OC11 + OC14, LAS/LAZ part of E-CD-06
  (`minecore.pointcloud`, ADR-0013: laspy BSD-2 + lazrs MIT, no LASzip).
  LAS 1.0-1.4 / LAZ / delimited text in; LAS 1.2 (format 1 or 3, extra
  bytes for `dz`) / LAZ / CSV out; thinning while reading in chunks (exact
  for lowest/highest/centre). Crop by closed strings (holes) and z range,
  statistical outliers (k nearest, mean + N std), grid thinning (lowest,
  highest, median, centre) and 3D voxels, Simple Morphological Filter ground
  classification (Pingel 2013, square windows; class 2), cloud to TIN
  (`Surface`, max edge), vertical deviation from a surface: mean/std/RMS/
  percentiles, share within tolerance, user classes, mean-dz grid (.asc),
  volume above/below. Stored as object kind `point_cloud` (Parquet). CLI
  `cloud import|export|list|info|crop|clean|thin|ground|surface|compare`;
  GUI Yüzey menu five entries -> tabbed "Nokta bulutu" dialog
  (`gui/pointcloud.py`), tree group "Nokta bulutları", 3D view draws clouds
  (dz blue-red, else RGB, else elevation; max 1M points; clip box and
  section respected); command words BULUTAL, BULUTTEMIZ, ZEMIN, BULUTYUZEY,
  BULUTKARS. Tests `tests/python/survey/test_pointcloud.py` (SMRF on a
  tilted plane with vehicles and trees: ground recall > 99%, objects
  rejected > 97%; 10 m benches kept with slope 0.6; LAS/LAZ round trip at
  0.5 mm; chunked = whole-file thinning; exact deviation volumes; CLI) and
  `tests/python/gui/test_pointcloud_dialog.py`. Next: E57, normal-distance
  deviation for walls (OC16), crest/toe extraction (OC15), GeoTIFF DSM and
  orthophoto (OC13), SHP/GPKG (OC17); or macros (E-CD-07).
- 2026-11-29 (later): 3D view gaps, E-CD-04 (`minecore.viewtools`, GUI
  `gui/view3d.py`). Clipping box: centre, full lengths, plan azimuth (block
  model convention); exact clipping of polylines (Liang-Barsky) and triangle
  meshes (Sutherland-Hodgman against the six faces, not capped), blocks by
  centroid. Box report: drillhole length, sample intervals with the length
  inside and length-weighted mean/min/max, blocks (count, volume, mean,
  tonnes from a density attribute or constant), surface true/plan area,
  solid volume inside (exact Manifold intersection with the box) and shell
  area, string length; DXF of the clipped geometry. Identify: every object
  within a tolerance of a 3D point, nearest first (block with all
  attributes and ijk; hole depth with the interval rows of every table at
  that depth; exact nearest point on surface/solid triangles, surface z and
  dz, inside-solid test; string segment, vertex, chainage). Labels: hole
  names, end-of-hole depth, depth ticks, interval values (decimals, minimum),
  string names and vertex elevations, surface/solid names, block values
  (limit), limited to the box and the section slab; DXF TEXT or CSV. GUI:
  clipping-box row under the section bar (fit to data, box-widget handles
  for azimuth 0, report), double-click in the 3D view = identify into the
  "Seçim" dock (hide object, show all, move box here), Görünüm > Etiketler.
  CLI `view box-report|identify|labels`; command words KUTU, KUTUSIGDIR,
  KUTURAPOR, TANIMLA, ETIKET, GOSTER. Tests `tests/python/test_viewtools.py`
  (rotated box chord 4*sqrt2, plane/tilted-plane areas, triangle closest-point
  regions, interval length-weighted mean, cube/box overlap 125 m3, CLI) and
  `tests/python/gui/test_view3d.py`. Next in P1: open formats (E-CD-06),
  macros (E-CD-07), several viewports per sheet.
- 2026-11-29: drawing sheets, E-CD-05 / catalogue TP04 (`minecore.sheets`).
  ISO A4-A0 pages, landscape or portrait, at a true scale (user's or the
  smallest standard scale that fits; one scale for all pages of a run):
  viewport mm x scale = ground window (tested on the drawn figure), grid at a
  user interval (auto >= 20 mm on paper; lines or crosses) labelled E/N or
  chainage/Z, scale bar, north arrow, legend, colour bars with user class
  limits, key plan on sections, title block (company, project, title, drawn
  / checked, sheet no, CRS text, notes, date). Views: `PlanView(z, index)`
  (slice level optional; section index lines with look arrows) and
  `SectionLine(x, y, azimuth, length)` (any azimuth; `through(a, b)`), with
  `section_series` (parallel, stepping along the look direction =
  azimuth - 90). Exact geometry: block columns crossed by the vertical plane
  (rotated models too), surface traces via `surfacetools.profile`, solid
  plane cuts, strings/holes/samples clipped exactly to the slab, string
  piercing points. Vertical exaggeration for sections. CLI `sheet
  plan|sections` (`--line SET[:N]` takes a drawn line, `--index` adds the
  plan index page); GUI Görünüm > "Plan ve kesit paftası" and a button on
  the section bar; command word PAFTA. Tests `tests/python/test_sheets.py`
  (scale on A4/A3/A1, diagonal and 30° block sections, rotated model,
  oblique box cut perimeter, slab clipping, series PDF/PNG, sample data
  holes, CLI) and `tests/python/gui/test_sheet_dialog.py`. P1 exit item "a
  bench design can be drawn by hand and plotted" now met (string editor +
  sheet). Next in P1: 3D view gaps (E-CD-04: clipping box, selection,
  labels), open formats (E-CD-06), or several viewports per sheet.
- 2026-11-28 (later): exact solid booleans, E-CD-03 (ADR-0012). Kernel:
  Manifold (`manifold3d`, Apache-2.0, double precision `Mesh64`), used only
  from `minecore.solidtools`: `boolean` (union/intersection/difference),
  `union_all`, `cut_by_plane` (both closed halves, section rings from the
  cut caps, section area; `plane_normal(dip, dip_direction)`),
  `cut_by_surface` (surface TIN extruded to closed prisms below/above, so
  the cut follows the TIN exactly; volume outside the footprint reported),
  `properties` (volume, area, centroid by divergence theorem in a local
  frame, box, signed shell volumes). Inputs are checked
  (`input_problems`: open, non-manifold, duplicate, flipped, inward) with
  an optional repair; tolerance is a user input (default 1 mm shown in CLI
  and GUI, 0 = no simplification); zero-thickness shells from touching
  solids are dropped. `repair` now merges vertices with a KD-tree within
  the tolerance and keeps cavities inward (nesting depth), was turning
  voids into filled shells. `verify`/`Solid.volume` work in a local frame
  (UTM triple products cancelled) and use integer edge keys (verify of 1M
  triangles 7 s -> 0.6 s). Voxel booleans/cuts removed. CLI `solid
  boolean|join|cut|plane-cut|properties` (`--tolerance`, `--repair`); GUI
  Yüzey menu four entries opening the tabbed "Katı model araçları"; command
  words KATIARAC, KATIBOOL, KATIYKES, KATIDKES. Tests
  `tests/python/test_solidtools.py` (cubes, coplanar/touching/flush faces,
  nested cavity, icosphere lens formula, hypothesis boxes, plane and tilted
  surface cuts, CLI) and the dialog test. Benchmark
  `tools/bench_solid_boolean.py`: two 500k-triangle spheres at mine-grid
  coordinates, each op about 2 s here (Linux container), inclusion-exclusion
  error 4e-4 m3 on 7e6 m3. P1 exit "booleans of cubes, spheres, nested
  solids; 1M-triangle boolean timed" is met. Next in P1: 3D view (E-CD-04)
  or plan sheets (E-CD-05).
- 2026-11-28: surface editing completes E-CD-02 (`minecore.surfaceedit`).
  `merge_surfaces` upper/lower envelope or patch (a over b): plan
  arrangement of both TINs (edge crossings, swap points, intersection lines,
  footprint edges) fed to `build_surface` as breaklines, only the pieces of
  the surface that forms the result (consecutive pieces joined), so the
  result is exact on every arrangement face; trimmed to the union footprint
  with rings from the kept triangles (`boundary_rings`). `normal_offset`
  (least-squares meeting point of the moved face planes, fold check),
  `smooth_surface` (z only, towards the neighbour LS plane, user change cap,
  boundary held), `decimate_surface` (greedy insertion to a vertical
  tolerance), `read_ascii_grid` / `grid_surface` (no-data = holes). CLI
  `surface merge|normal-offset|smooth|decimate|from-grid|to-grid`; GUI
  Yüzey > "Yüzey birleştir / yama ..." = new tab "Birleştir / düzenle";
  command YBIRLESTIR. `surfaces.build_surface(tolerate_small_angles=True)`
  leaves tiny unresolvable breakline pieces unconstrained instead of failing;
  `_segment_crossings` now uses a box grid (was quadratic memory with long
  hull edges: OOM at 5k points). Tests `tests/python/survey/test_surfaceedit.py`
  (pyramid pit 83.333 m3, random-TIN envelopes, plane/trough offsets, plane
  smoothing, decimation tolerance, grid round trip, CLI) and the dialog test.
  Next in P1: exact solid booleans and plane sections (E-CD-03), or plan
  sheets (E-CD-05).
- 2026-11-27: surface tools, catalogue OC10 plus part of TP02 / E-CD-02
  (`minecore.surfacetools`): exact TIN contours (chained, closed/open,
  higher ground on the left, index contours, DXF TEXT labels along index
  contours), slope and aspect per triangle with user class limits and
  8-sector aspect table, plan and true area, ESRI ASCII grid rasters of z,
  slope, aspect; profiles of several surfaces along a string (breakpoints at
  every triangle edge, CSV, PNG/PDF/SVG with user vertical exaggeration);
  intersection lines of two surfaces (pit design vs topography = daylight
  line; overlay zero line, a above b on the left); vertical offset. CLI
  `surface contours|slope|profile|intersect|offset`; GUI Yüzey menu four
  entries, one tabbed dialog `gui/surfacetools.py`; command words KONTUR,
  EGIM, PROFIL, KESISIM. `io.dxf.write_dxf` writes TEXT. Tests: pyramid
  (perimeter 8R(1-L/H), slope atan(H/R), true area), planes, random TINs
  (contour/intersection vertices on the surfaces, exact profile). The
  catalogue file `09_olcme_cbs.txt` (owner's PC) could not be read this
  session (device offline), so catalogue validation numbers for OC10 are
  still to be checked against these tests. Next in E-CD-02: upper/lower
  merge and patching, normal offset, smoothing/decimation, grid <-> TIN.
- 2026-11-26: workbench command line (owner asked for an AutoCAD-style
  command bar inside the program, not a separate exe). Bottom dock
  `gui/command_line.py`: Turkish command words open the menu tools (unique
  prefix, accent-insensitive, YARDIM lists), full CLI commands run on the
  open project with its path inserted (`cli.project_argument_position`; the
  GUI closes and reopens the project around the command for the write
  lock), history, Enter repeats. `minecore run SCRIPT` (`minecore.script`)
  runs command files (comments, `set`/`%VAR%`, `--var`, `^`, all lines
  checked first); in the GUI `%PROJE%` is the open project. Owner guide
  (Turkish) in project files `kilavuz/komut-satiri.md`.
  Then (owner: "cli da bulunsun", AI must drive the program without
  computer use): console `minecore-cli.exe` restored in the Windows build;
  `cli_tools.py` gives the menu tools that lacked a command one (`import
  drillhole-file`, `export table|block-model|solid`, `stats`, `xval`,
  `shell`, `blast`, `dump`, `selftest`, `contents`); `commands` lists all;
  `run -` reads stdin; GUI "PAYLAS" mode (read-only between actions, reload on
  change) lets external commands write while the window is open.
  `docs/AUTOMATION.md`.
- 2026-11-19: roadmap replaced by phases P1-P14 (ADR-0011, `docs/ROADMAP.md`),
  built from a competitor feature inventory (owner's `katalog/envanter/`,
  Turkish; 135 feature groups `E-XX-NN`). Shared engines first: CAD kernel
  (P1), scheduling/network/equipment engines (P5). Current phase: P1,
  starting with string editing gaps (E-CD-01).
- 2026-11-19: P1 step 1b (E-CD-01 part 2): `stringops.boolean` (union,
  intersection, difference, xor of closed-string sets), `fillet`, `chamfer`,
  CLI `string boolean` and `edit fillet|chamfer`; editor snapping, typed
  X/Y and bearing/distance/gradient entry, two-point measure, fillet/chamfer
  and booleans against the background set. Next in P1: string attributes,
  then surface tools (E-CD-02).
- 2026-11-19: P1 step 1 (E-CD-01 part 1): `minecore.stringops` string
  toolbox (reverse, split, join, measure, simplify, resample, smooth,
  intersections, trim/extend, offset with mitre/round joins and dz/slope),
  CLI `minecore string list|measure|edit|split|join|intersect`, string
  editor "İşlem" box and "Noktadan böl" mode. Tests: analytic squares,
  L-shape, dumbbell split, circles, hypothesis star polygons. Next in P1:
  polygon booleans, fillet/chamfer, snapping and coordinate entry (E-CD-01
  part 2), then surface tools (E-CD-02).
- 2026-11-18 (later): OC08 + OC09 added. `minecore.survey.stockpiles`: pile
  volume inside a toe outline above a base (previous surface, outline TIN,
  least squares plane with RMS, level), triangle or grid method, density
  with measured date/source, stored surveys (`stockpile_survey` objects)
  and change since the previous survey. `minecore.survey.month_end`: exact
  excavated/filled volume, block share by sampled vertical lines, table by
  phase/bench/material (user grade limits or category attribute), truck
  load factor check. CLI `survey stockpile|stockpile-list|month-end`; GUI
  Açık Ocak > "Ölçme: stok hacmi ve ay sonu ilerleme". Catalogue tests:
  cone 523.6 m3, flat one-block cut = block tonnes. Next per catalogue:
  OC10, OC20.
- 2026-11-18: owner's capability catalogue (on his PC, `textler/`: 00_DIZIN,
  durum.csv, 9 area files, 257 capabilities; add 1-2 at a time, catalogue
  validation numbers become tests, thresholds are user inputs, ask before
  commit/push). OC06 + OC07 added: breakline/boundary/hole/longest-edge
  surfaces and ASCII DXF reading (`surfaces.build_surface`,
  `read_dxf_surface`, `clip_surface`, `io.dxf.read_dxf`); exact
  triangle-overlay, grid and section volumes (`minecore.survey.volumes`;
  CLI `surface import|clip|volume --method triangle|grid|sections`; GUI
  volume method choice and DXF surface import). `reserves.volume_between`
  removed (replaced). Triangulation now runs in local coordinates and is
  cached. Next per catalogue: OC08, OC09 (then UF01-UF07).
- 2026-11-17: PR #59 multi-pass estimation search (`<attr>_pass`), simple
  kriging, slope of regression (`_sor`) and kriging efficiency (`_ke`) for
  OK/SK, confidence criteria on max pass and min slope; GUI, CLI
  (`bm estimate --method sk --pass F:N --mean`, `bm classify --max-pass
  --min-slope`). Analytic Rust tests plus `tests/python/estimation/test_multipass.py`.
  GUI not yet tried by the owner. Next in estimation: kriging neighbourhood
  analysis (KNA), per-pass ellipsoid orientation, local-mean SK.
- 2026-11-11 pause check: `main` = `d7e62fc` (PR #43) holds all work; CI and
  the Windows app build are green on it. Leftover `claude/project-thread-*`
  branches were squash-merged (#26, #37, #43) and hold nothing new. Open PRs
  are Dependabot version bumps only (#50-#57). `docs/RESUME_PROMPT.md` added.
- 2026-11-03: relicensed under MIT and the repository made public
  (ADR-0010); PyPI release workflow (Trusted Publishing, tag `v0.1.0`);
  contributor guide, code of conduct, security policy; CI hardening
  (read-only token, RustSec advisories, Dependabot); #43 OMF export/import
  and haul road network distances feed the fleet; Windows artifacts kept
  7 days.
- 2026-10-25 after #38: #39 fleet haulage cost in the project cash flow and
  a monthly period preset; #40 greedy schedule keeps blending targets; #41
  underground development schedule (decline/level timing, stopes wait for
  ready levels); #42 haul road network shortest routes and travel times.
- Thread "Match Datamine Studio OP and NPVS" (2026-10-25): gap list vs Studio
  OP + NPVS from public knowledge (no inspection of the installed software;
  rule 7). PR #38 closes it: MILP blending targets; variable period lengths
  and per-period capacities (discounting, fixed cost, depreciation, IRR,
  payback in years); MCAF/PCAF cost factors; concentrate TC and penalties;
  bench reserves between surfaces and cut/fill volume (`minecore.reserves`);
  plan string editor (`gui/strings_editor.py`); pit design from toe strings
  (`benchdesign.design_from_toes`, `pit design-toes`); grade control dig
  lines (`minecore.gradecontrol`, CLI `gc`); dump sequencing by haul distance
  feeding the fleet; solid verify/repair/voxel booleans/cut (voxel replaced by exact, 2026-11-28)
  (`minecore.solidtools`); connector ramps from side pit bottoms, road edge
  and safety bund strings. Owner asked (14:25 UTC) to delegate simple work
  to Haiku subagents and verify it.
- Same thread, later (2026-10-25): #34 pushbacks chosen by NPV
  (`pitopt/phases.py`); #35 one ramp per separate pit, pit bottoms counted,
  Lane never below the best constant cut-off (hypothesis counterexample
  fixed); #36 pit scenarios (save/compare/reload), underground stope
  economics + schedule + cash flow, truck/loader fleet by period, drill and
  blast design with hole layout, waste dump design, Excel fleet/scenario
  sheets; #37 mineable inventory by pushback and confidence category
  ("Envanter (kategori)" tab). From 11:16 UTC the owner asked for speed over
  tests: #36-#37 features have smoke tests only (listed in
  KNOWN_LIMITATIONS). The owner ran the Windows build of #36 and said every
  feature worked (11:53 UTC).
- Thread "Continue MineCore development" (2026-10-25): PR #27 rotated block
  models (ADR-0009); #28 switchback ramps and technical audit v1
  (`docs/audit/AUDIT_2026-10.md`, known-answer tests A-H, pushback ore-target
  fix); #29 payables, royalty and project cash flow (capital, tax with
  depreciation and loss carry-forward, closure, IRR, payback); #30
  co-products/by-products; #31 stockpile grade bins, capacity, rehandling;
  #32 sensitivity analysis (spider table/chart) and exact Lane balancing
  points; #33 NPV-maximising MILP schedule (HiGHS via scipy, never below the
  greedy schedule). Owner said not to post Windows build links for now.
- `main`: PRs #1-#26 merged (PR #21-#22: process routes in pit optimisation
  and per-route plant capacity in the scheduler; PR #23: ore drives; PR #24:
  self-test covers routes, Lane cut-off, sectors and the decline; PR #26:
  fixes from the owner's first hands-on Windows test, see below).
- Owner's first hands-on test (2026-10-25 morning) and PR #26 fixes: the
  new-project save dialog looked like it wanted an existing file (now folder,
  then name; open accepts the containing folder); about 5 s "not responding" on
  the first import (libraries now warmed up at start, wait cursor); no app
  icon (`tools/make_icon.py` draws it; exe, window and taskbar); tall dialogs
  (variogram, pit optimisation) did not fit the screen (`gui/layout.py`
  scroll panels and `fit_to_screen`); a second block model with the default
  name crashed (free default name, clear message); user messages showed a
  traceback (plain `RuntimeError` now shows as a warning); the validation
  report mixed English and showed 150 rows for about 10 causes (`gui/issues_tr.py`:
  Turkish wording, one row per interval that overlaps many others).
- Overnight additions (PR #15-#20): string import and section linking, user
  guide (F1), re-blocking, Lane cut-off optimisation, partial-block solid
  fractions and weighted reports, solid CLI, CLI swath, spiral haul ramp in
  bench design, implicit RBF domains, section/plan PDF/PNG/SVG plots,
  end-of-period surfaces, decline and level crosscuts, self-test,
  geotechnical sectors in bench design, process routes (mill + leach).
- Bugs fixed overnight: saving a surface/solid/string set under an existing
  name failed (second bench design run crashed); plan plots of tall models.
- Windows build: "Windows app" workflow, artifact `MineCore-windows`; from
  PR #20 on it runs `MineCore.exe --self-test` (whole chain on the sample).
  Its first run found three packaging bugs that earlier exe builds had:
  pyvista steps crashed (half-bundled mypy), the pit optimisation warning
  crashed (no stderr in a windowed exe), PDF/SVG plots failed (matplotlib
  backends not bundled). All fixed; the self-test passes in CI.
- Local gates: run the scratch `gate.sh` equivalent (ruff check, ruff format
  --check, mypy, cargo fmt) and check for the text GATES-OK; piping through
  `tail` hides the exit status.

## Where things live
- Rust: `mc-core::pitopt` (max closure), `mc-core::kriging`.
- Python: `minecore.estimation`, `minecore.blockmodel` (`workflow`,
  `validation`, `classify`, `calc`, `importer`, `reblock`), `minecore.pitopt`
  (`scheduling`, `design`, `width`, `benchdesign`, `cutoff`),
  `minecore.underground` (`stopes`, `development`), `minecore.geology.implicit`,
  `minecore.surfaces`, `minecore.solids`, `minecore.strings`, `minecore.plots`,
  `minecore.selftest`, `minecore.io` (`excel`, `dxf`), `minecore.cli_modelling`.
- GUI: `gui/app.py` (main window, section view, print), `gui/resource.py`,
  `gui/pit.py`, `gui/underground.py`, `gui/geology.py`, `gui/guide.py`,
  `gui/layout.py` (scroll panels), `gui/issues_tr.py` (report wording), `gui/assets/` (icon).
- Limits: `docs/KNOWN_LIMITATIONS.md` (kept current).

## Next actions
1. Owner feedback on the Windows build with real data comes first.
2. Deeper tests for the smoke-tested features of #36-#37 (scenarios, stope
   economics, fleet, drill and blast, dumps, category inventory).
3. Sub-cells (needs its own ADR).
4. Routes and stockpiles in Lane; short-term (monthly shot) scheduling;
   blending in the greedy schedule.
5. Underground: stope shapes beyond grid boxes, footwall drives and
   drawpoints (development schedule done in #41).
6. Dump ramps (haulage cost and road network done in #39, #42).
7. Interoperability: further open formats (OMF done in #43); M12 installer
   and PyPI release.
8. Dependabot PRs #50-#57: merge when CI is green.

## Owner owes
- Try the Windows build with real data and report problems (Yardım → Kurulumu
  sına checks an installation in one click).
