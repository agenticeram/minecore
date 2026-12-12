# Driving MineCore from scripts and AI agents

Every workbench menu entry has a headless command, so a script or an AI agent
can do the work without clicking (no screen control needed).

## Programs

- Windows build: `minecore-cli.exe` next to `MineCore.exe` (console). From
  Python: `minecore` / `python -m minecore`.
- `minecore commands [--json]`: every command with a one-line help.
  `minecore <command> --help`: its arguments.
- `minecore contents PROJECT [--json]`: drillhole tables and fields, block
  models and attributes, solids, surfaces, string sets. Start here.
- Most reporting commands take `--json` for machine-readable output
  (`stats`, `xval`, `blast`, `dump`, `contents`, `bm report`, `info`, ...).
- Exit code 0 is success; errors go to standard error.

## Printed plans and sections

```
minecore-cli sheet sections P.mcproj --start 451000 4423000 --azimuth 90 --length 800 ^
    --spacing 25 --count 20 --index --model BM --attribute au --classes 0.3 0.5 1 ^
    --surface TOPO --solid CEVHER --drill komp/AU --width 25 --scale 2000 --out kesitler.pdf
minecore-cli sheet plan P.mcproj --z 850 --model BM --attribute au --surface TOPO ^
    --contour-interval 5 --strings BASAMAK --scale 1000 --paper A1 --out plan850.pdf
```

The output lists each page's scale, grid and ground window and what was drawn.

## 3D view tools

```
minecore-cli view box-report P.mcproj --box 451200 4423100 850 200 150 60 --azimuth 30 ^
    --model BM --attribute au --density sg --drill komp/AU --dxf kutu.dxf
minecore-cli view identify P.mcproj --at 451210.5 4423150 862 --tolerance 5 --model BM
minecore-cli view labels P.mcproj --interval komp/AU --decimals 2 --minimum 0.5 ^
    --depth-ticks 50 --bounds 451000 4423000 700 451500 4423400 1000 --out etiket.dxf
```

## Point clouds (drone, laser scanner)

```
minecore-cli cloud import P.mcproj drone.laz --name DRONE --thin 0.5
minecore-cli cloud clean P.mcproj DRONE --neighbours 8 --std 3 --save TEMIZ
minecore-cli cloud ground P.mcproj TEMIZ --slope 0.6 --window 18 --save ZEMIN
minecore-cli cloud surface P.mcproj ZEMIN --cell 1 --max-edge 10 --save TOPO_ARALIK
minecore-cli cloud compare P.mcproj ZEMIN PIT_TASARIM --tolerance 0.3 ^
    --limits -1 -0.3 0.3 1 --cell 2 --asc sapma.asc --save SAPMA --json

## GIS layers and licence boundary

```
minecore-cli gis layers sinir.gpkg
minecore-cli gis import P.mcproj ruhsat.kml ruhsat_cbs --layer-field name
minecore-cli gis export P.mcproj kuyular.shp --collars --traces --crs EPSG:23036
minecore-cli licence import P.mcproj R1 --corners kose.txt --crs EPSG:23036 --order yx ^
    --number "IR 12345"
minecore-cli licence corners P.mcproj R1 --crs EPSG:5254
minecore-cli licence check P.mcproj R1 --safety 20 --model BM --select pit --density 2.7 ^
    --csv ruhsat_kontrol.csv --dxf disari.dxf
```

## Traverse and network adjustment

```
minecore-cli survey traverse poligon.txt --unit gon --rule compass --csv p.csv
minecore-cli survey adjust ag.txt --unit gon --dir-sigma 10 --dist-sigma 3 --ppm 2 ^
    --alpha 0.05 --alpha-w 0.001 --csv sonuc.csv --dxf elips.dxf
```

## Field data, automatic drawing and stake-out

```
minecore-cli survey field proje.mcproj olcum.gsi --codes kodlar.csv --set saha ^
    --surface zemin --max-edge 50 --dxf saha.dxf
minecore-cli survey stakeout proje.mcproj tasarim --interval 10 --offset 0 --offset 2 ^
    --surface tasarim_yuzey --csv aplikasyon.csv
minecore-cli survey stake-check proje.mcproj aplike.csv tasarim --surface tasarim_yuzey ^
    --plan-tol 0.05 --z-tol 0.05 --csv kontrol.csv
```

## Underground scans: drive over/underbreak, stope dilution

```
minecore-cli survey drive-scan proje.mcproj tarama eksen --width 5 --wall 4 --rise 1 ^
    --interval 5 --slice 0.5 --search 1.5 --save tarama_profil --csv kesitler.csv
minecore-cli survey stope-scan proje.mcproj pano_tasarim pano_cms --hw-dip-dir 90 ^
    --cell 0.25 --density 2.8 --csv elos.csv
```

## Bench crest/toe lines and bench geometry check

```
minecore-cli survey benches proje.mcproj olcum_yuzey --face-min 45 --cell 0.5 ^
    --min-area 20 --min-length 10 --spacing 10 --reach 40 ^
    --design-angle 70 --angle-tol 3 --design-height 10 --height-tol 0.5 --min-berm 7 ^
    --save tepe_topuk --csv basamak.csv --dxf tepe_topuk.dxf
```

## Survey logbook and monthly report

```
minecore-cli survey log proje.mcproj --date 2026-11-27 --kind stockpile --surveyor "A. Yilmaz" ^
    --instrument "GNSS RTK" --known nirengi.csv --measured kontrol.csv --plan-tol 0.03 --z-tol 0.05
minecore-cli survey log-list proje.mcproj --from 2026-11-01 --to 2026-11-30 --csv kayit.csv
minecore-cli survey report proje.mcproj --month 2026-11 --title "X Ocagi" ^
    --table "Ay sonu kazi" ay_sonu.csv --pdf kasim_raporu.pdf

## Bench crest and toe lines

```
minecore-cli surface crest-toe proje.mcproj TARAMA --face-angle 45 --min-length 5 ^
    --simplify 0.1 --save kenarlar --dxf kenar.dxf ^
    --design tasarim --crest-layers TEPE --toe-layers TOPUK --tolerance 0.5 --csv kontrol.csv
```

## Check point accuracy (drone, lidar, DSM)

```
minecore-cli survey accuracy proje.mcproj kontrol.csv --measured model.csv ^
    --h-limit 0.05 --v-limit 0.08 --csv dogruluk.csv
minecore-cli survey accuracy proje.mcproj kontrol.csv --surface DSM --v-limit 0.08
```

## Many commands quickly

Each start of the program costs a second or two. For a series of commands,
send them in one call:

```
minecore-cli run - < steps.txt          # or: run steps.txt
```

One command per line, `#` comments, `set NAME=value` and `%NAME%`, `^`
continues a line, `--var NAME=VALUE` overrides. All lines are checked before
any runs; the run stops at the first failure (line number reported) unless
`--keep-going`.

## Working while the desktop program is open

The workbench holds the project's write lock. To let external commands change
the project while it is open, turn on **Görünüm > Projeyi dış komutlara aç**
(command word `PAYLAS`). The window then holds the lock only while one of its
own tools runs and reloads when the project changes. Reading commands
(`contents`, `stats`, `bm report`, ...) always work.

The same commands can be typed into the workbench's own command line
(bottom dock); there the open project's path is filled in.

## Blast prediction

```
minecore-cli blast-predict frag --rock-factor 7 --powder-factor 0.5 --charge 250 --burden 3 ^
    --spacing 3.6 --diameter 102 --deviation 0.3 --bottom 2 --column 5 --bench 10 --xmax 150
minecore-cli blast-predict vibration-fit kayitlar.csv --beta 0.5 --confidence 0.95 ^
    --limit 10 --distance 300,500,800
minecore-cli blast-predict airblast --k 185 --alpha 1.2 --charge 100 --distance 500 --limit-db 120
minecore-cli blast-predict flyrock --k 13.5 --diameter 115 --density 0.85 --burden 3.5 ^
    --stemming 3 --angle 90 --safety 2
```

## Discontinuities: stereonet, sets, kinematics

```
minecore-cli geotech stereonet eklemler.csv --png stereonet.png --count 3 --slope 60/090 --friction 30
minecore-cli geotech sets eklemler.csv --count 3 --csv takimlar.csv --terzaghi 90/0 --max-weight 10
minecore-cli geotech kinematic eklemler.csv --slope-dip 60 --slope-dipdir 90 --friction 30 --lateral 20
minecore-cli geotech sets karot.csv --format alpha-beta --count 2
minecore-cli geotech rmr --ucs 80 --rqd 70 --spacing 0.4 --persistence 2 --aperture 0.5 --roughness rough --infilling none --weathering slightly --groundwater damp
minecore-cli qaqc analizler.csv --grade AU --crm-library crm.csv --rules 1-3s,2-2s,R-4s,10x --detection-limit 0.005 --dl-factor 5 --csv qc.csv --png qc.png
minecore-cli qaqc-dup ciftler.csv --a AU --b AU_DUP --group tip --hard-limit 10 --pass-pct 90 --min-mean 0.05 --precision-at 0.5,1 --csv d.csv --png d.png
minecore-cli qaqc-umpire hakem.csv --a AU_LAB1 --b AU_LAB2 --confidence 0.95 --png h.png
minecore-cli density olcumler.csv --method wax --wax-density 0.9 --domain lito --grades FE,S --min 1.5 --max 5.5 --csv d.csv --table t.csv --png d.png
minecore-cli density-assign proje.mcproj model olcumler.csv --domain lito --block-domain LITO --domain-map OX=1,SUL=2 --default 2.6 --regression --grades FE,S --idw-radius 50 --name YOGUNLUK
minecore-cli contact assay.csv --grade AU_PPM --domain-file lithology.csv --domain LITOLOJI --a AND --b QV --bin 2 --max-distance 20 --alpha 0.05 --tolerance 0.2 --table k.csv --png k.png
minecore-cli topcut assay.csv --grade AU_PPM --domain-file lithology.csv --domain LITOLOJI --only QV --decile-share 0.4 --decile-ratio 2.3 --percentile-share 0.1 --cap "8 10" --apply 8 --csv capped.csv --png t.png
minecore-cli inclinometer inklino.csv --interval 0.5 --constant 25000 --a0-azimuth 120 --shear 2 --csv profil.csv --png profil.png
minecore-cli slope-monitor prizmalar.csv --window 24 --levels "Yesil:0,Sari:5,Kirmizi:20" --inverse-velocity --onset 2026-11-20 --csv hiz.csv --png hiz.png
minecore-cli geotech pillar --width 10 --length 10 --room 6 --crosscut 6 --height 5 --depth 500 --unit-weight 0.027 --method power --k 133 --a 0.5 --b 0.75 --target-fs 1.6
minecore-cli geotech toppling --height 40 --face 70 --upper 5 --base 15 --dx 4 --unit-weight 26 --side-friction 30 --base-friction 35
minecore-cli geotech slope-geometry --bench-height 15 --face 70 --berm 8 --benches 6 --ramps 30 --csv profil.csv
minecore-cli geotech q-support --q 4 --esr 1.6 --span 10 --jr 1.5 --wall-height 6
minecore-cli geotech planar --height 30 --face 60 --plane 35 --crack-depth critical --unit-weight 26 --cohesion 10 --friction 30 --water-fill 50 --seismic 0.1 --target-fs 1.3 --bolt-plunge 20
minecore-cli geotech q --rqd 80 --jn 9 --jr 3 --ja 1 --jw 1 --srf 1
minecore-cli geotech smr --rmr-basic 60 --joint 40/100 --slope 60/110 --mode planar --method presplit
minecore-cli geotech hoek-brown --sigma-ci 50 --gsi 50 --mi 10 --d 0.7 --application slope --unit-weight 0.027 --depth 100 --ei 20000
```
