"""``minecore geochem-threshold``: anomaly thresholds per element (JK16).
``minecore geochem-logratio``: clr / alr log-ratios and the variation matrix.
``minecore geochem-pca``: principal components, loadings, scores, biplot.
``minecore geochem-cluster``: k-means or Gaussian mixture domains (JK26).
``minecore cluster-compare``: clusters against the logged lithology.

minecore geochem-threshold soils.csv --elements "AU_PPB CU_PPM AS_PPM"
    --sd-k 2 --tukey-k 1.5 --mad-k 3 --percentiles "95 98" --dl-fraction 0.5
    --flags flagged.csv --method med+3MAD --table t.csv --png t.png
minecore geochem-logratio soils.csv --elements "CU ZN PB AS" --transform clr
    --out clr.csv --table variation.csv --png variation.png
minecore geochem-pca soils.csv --elements "CU ZN PB AS MO" --basis clr
    --components 3 --out scores.csv --table loadings.csv --png biplot.png
minecore geochem-cluster soils.csv --elements "CU ZN PB AS MO" --k 4
    --k-range "2 8" --restarts 10 --seed 1 --out clusters.csv --png k.png
minecore geochem-cluster soils.csv --elements "CU ZN PB" --method gmm --k 3
    --k-range "1 6" --out gmm.csv
minecore cluster-compare clusters.csv --cluster cluster --lith LITOLOJI
    --lith-file lithology.csv --key NUMUNE_NO --table ct.csv --png ct.png
"""

from __future__ import annotations

import argparse
from typing import Any, TextIO

from minecore import cluster as cl
from minecore import geochem as gc


def _names(text: str | None) -> list[str]:
    return [t for t in (text or "").replace(";", " ").replace(",", " ").split() if t]


def _source(p: Any) -> None:
    p.add_argument("samples", help="CSV with one column per element")
    p.add_argument("--elements", required=True, help="element columns, e.g. 'AU CU AS'")
    p.add_argument("--dl-fraction", type=float, default=0.5,
                   help="value used for <DL, as a fraction of DL")  # fmt: skip
    p.add_argument("--negative-bdl", action="store_true", help="read -DL as below detection")
    p.add_argument("--table", help="write the result table (CSV)")
    p.add_argument("--png", help="write the plot")


def add_parsers(commands: Any) -> None:
    t = commands.add_parser("geochem-threshold", help="geochemical anomaly thresholds")
    _source(t)
    t.add_argument("--sd-k", type=float, help="threshold mean + k SD of log values")
    t.add_argument("--tukey-k", type=float, help="threshold Q3 + k IQR of log values")
    t.add_argument("--mad-k", type=float, help="threshold median + k MAD of log values")
    t.add_argument("--percentiles", help="percentile thresholds, e.g. '95 98'")
    t.add_argument("--flags", help="copy of the samples with anomaly flags")
    t.add_argument("--method", help="method for the 1/0 flag (label as printed)")
    lr = commands.add_parser("geochem-logratio", help="clr / alr log-ratios, variation matrix")
    _source(lr)
    lr.add_argument("--transform", choices=("clr", "alr"), default="clr")
    lr.add_argument("--ref", help="reference element for alr")
    lr.add_argument("--out", help="copy of the samples with the log-ratio columns")
    pc = commands.add_parser("geochem-pca", help="principal components of a multi-element set")
    _source(pc)
    pc.add_argument("--basis", choices=gc.BASES, default="clr",
                    help="clr (default), log (covariance) or logstd (correlation)")  # fmt: skip
    pc.add_argument("--components", type=int, help="score columns to write (default all)")
    pc.add_argument("--out", help="copy of the samples with PC scores")
    km = commands.add_parser("geochem-cluster", help="k-means clustering of samples (domains)")
    _source(km)
    km.add_argument("--basis", choices=cl.BASES, default="clr",
                    help="clr (default), log or logstd (standardised log)")  # fmt: skip
    km.add_argument("--method", choices=("kmeans", "gmm"), default="kmeans",
                    help="k-means or Gaussian mixture (EM)")  # fmt: skip
    km.add_argument("--k", type=int, required=True, help="number of clusters")
    km.add_argument("--k-range", help="scan k from..to: elbow/silhouette or BIC, e.g. '2 8'")
    km.add_argument("--restarts", type=int, default=10, help="k-means++ restarts")
    km.add_argument("--seed", type=int, default=0, help="random seed (repeatable runs)")
    km.add_argument("--out", help="copy of the samples with a cluster column")
    cc = commands.add_parser("cluster-compare", help="clusters against the logged lithology")
    cc.add_argument("samples", help="CSV with a cluster column")
    cc.add_argument("--cluster", default="cluster", help="cluster column (default cluster)")
    cc.add_argument("--lith", required=True, help="lithology column")
    cc.add_argument("--lith-file", help="lithology in a second CSV: joined on --key, or a "
                    "lithology log (hole, from, to) matched at the sample mid-depth")  # fmt: skip
    cc.add_argument("--key", help="sample column present in both files")
    cc.add_argument("--table", help="write the contingency table (CSV)")
    cc.add_argument("--png", help="write the table as a heat map")


def _write(out: TextIO, *paths: str | None) -> None:
    for path in paths:
        if path:
            out.write(f"wrote {path}\n")


def threshold_command(args: argparse.Namespace, out: TextIO) -> int:
    table = gc.read_geochem(args.samples, _names(args.elements), negative_bdl=args.negative_bdl)
    opt = gc.ThresholdOptions(args.sd_k, args.tukey_k, args.mad_k,
                              [float(p) for p in _names(args.percentiles)],
                              args.dl_fraction)  # fmt: skip
    res = gc.thresholds(table, opt)
    for line in gc.threshold_report(table, res, args.dl_fraction):
        out.write(line + "\n")
    if args.flags:
        n = gc.write_flags(table, res, args.dl_fraction, args.flags, args.method)
        out.write(f"samples anomalous in at least one element: {n}\n")
    if args.table:
        gc.write_thresholds(res, args.table)
    if args.png:
        gc.plot_thresholds(table, res, args.dl_fraction, args.png)
    _write(out, args.flags, args.table, args.png)
    return 0


def logratio_command(args: argparse.Namespace, out: TextIO) -> int:
    table = gc.read_geochem(args.samples, _names(args.elements), negative_bdl=args.negative_bdl)
    res = gc.log_ratio(table, args.dl_fraction, args.transform, args.ref)
    for line in gc.logratio_report(table, res, args.dl_fraction):
        out.write(line + "\n")
    if args.out:
        gc.write_logratio(table, res, args.out)
    if args.table:
        gc.write_variation(res, args.table)
    if args.png:
        gc.plot_variation(res, args.png)
    _write(out, args.out, args.table, args.png)
    return 0


def pca_command(args: argparse.Namespace, out: TextIO) -> int:
    table = gc.read_geochem(args.samples, _names(args.elements), negative_bdl=args.negative_bdl)
    res = gc.pca(table, args.dl_fraction, args.basis)
    for line in gc.pca_report(table, res, args.dl_fraction):
        out.write(line + "\n")
    if args.out:
        gc.write_pca(table, res, args.out, args.components)
    if args.table:
        gc.write_loadings(res, args.table)
    if args.png:
        gc.plot_pca(res, args.png)
    _write(out, args.out, args.table, args.png)
    return 0


def _krange(text: str | None) -> range:
    vals = [int(float(v)) for v in _names(text)]
    if not vals:
        return range(0)
    if len(vals) != 2 or not 1 <= vals[0] <= vals[1]:
        raise gc.GeochemError("--k-range needs two numbers, from <= to")
    return range(vals[0], vals[1] + 1)


def cluster_command(args: argparse.Namespace, out: TextIO) -> int:
    table = gc.read_geochem(args.samples, _names(args.elements), negative_bdl=args.negative_bdl)
    prep = cl.prepare(table, args.dl_fraction, args.basis)
    if args.method == "gmm":
        x = cl.gmm_space(prep)
        brows = cl.bic_scan(x, _krange(args.k_range), seed=args.seed, restarts=args.restarts)
        g = cl.gmm(x, args.k, seed=args.seed, restarts=args.restarts)
        for line in cl.gmm_report(table, prep, g, brows, args.dl_fraction, args.seed):
            out.write(line + "\n")
        if args.out:
            cl.write_gmm_labels(table, prep, g, args.out)
        if args.table:
            cl.write_bic(brows, args.table)
        if args.png:
            cl.plot_gmm(prep, g, brows, args.png)
        _write(out, args.out, args.table, args.png)
        return 0
    rows = cl.scan(prep.data, _krange(args.k_range), restarts=args.restarts, seed=args.seed)
    res = cl.kmeans(prep.data, args.k, restarts=args.restarts, seed=args.seed)
    for line in cl.kmeans_report(table, prep, res, rows, args.dl_fraction, args.seed):
        out.write(line + "\n")
    if args.out:
        cl.write_labels(table, prep, res.labels, args.out)
    if args.table:
        cl.write_scan(rows, args.table)
    if args.png:
        cl.plot_kmeans(prep, res, rows, args.png)
    _write(out, args.out, args.table, args.png)
    return 0


def compare_command(args: argparse.Namespace, out: TextIO) -> int:
    clusters, liths = cl.read_compare(args.samples, args.cluster, args.lith, args.lith_file,
                                      args.key)  # fmt: skip
    res = cl.compare(clusters, liths)
    for line in cl.compare_report(res, args.cluster, args.lith):
        out.write(line + "\n")
    if args.table:
        cl.write_compare(res, args.table)
    if args.png:
        cl.plot_compare(res, args.png)
    _write(out, args.table, args.png)
    return 0


HANDLERS = {
    "cluster-compare": compare_command,
    "geochem-cluster": cluster_command,
    "geochem-threshold": threshold_command,
    "geochem-logratio": logratio_command,
    "geochem-pca": pca_command,
}
