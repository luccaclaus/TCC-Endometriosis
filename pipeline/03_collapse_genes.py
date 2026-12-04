"""Probe set -> gene symbol, two strategies.

- maxmean: per gene, keep the probe set with the highest mean expression across all arrays
  (the geo-extract default and the usual choice).
- mean: per gene, average all its probe sets. The second strategy, for the stability check.

Probe sets annotated to more than one gene ("A///B" in gene_symbol_all) are dropped by default:
their signal can't be attributed to one gene, and keeping the first symbol (what GEO2R does)
silently assigns it to an arbitrary one. `--multi first` reproduces the GEO2R behaviour.

The probe means use all 159 arrays and no labels, so the choice of probe can't leak the outcome
(same status as the joint RMA).

Run from the repository root:  pipeline/.venv/bin/python pipeline/03_collapse_genes.py [--multi drop|first]
"""

import argparse
from pathlib import Path

import pandas as pd

OUT = Path("pipeline/output")
ANNOT = Path("geo-extract/data/GSE51981/GSE51981_platform_GPL570_probe_to_gene.csv.gz")


def collapse_to_genes(matrix: pd.DataFrame, symbols: pd.Series, method: str) -> pd.DataFrame:
    """Same rule as geo_extract.collapse_to_genes (not imported: it pulls in the network stack)."""
    genes = symbols.reindex(matrix.index)
    keep = genes.notna() & genes.astype(str).str.strip().ne("")
    matrix, genes = matrix[keep], genes[keep].astype(str).str.strip()
    if method == "maxmean":
        winners = matrix.mean(axis=1).groupby(genes.to_numpy()).idxmax()
        out = matrix.loc[winners.to_numpy()]
        out.index = winners.index
    else:
        out = matrix.groupby(genes.to_numpy()).mean()
    out.index.name = "gene_symbol"
    return out.sort_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--multi", choices=["drop", "first"], default="drop")
    args = ap.parse_args()

    rma = pd.read_csv(OUT / "gpl570_rma.csv.gz", index_col=0)
    annot = pd.read_csv(ANNOT, index_col="probe_id")
    symbols = annot["gene_symbol"]
    multi = annot["gene_symbol_all"].str.contains("///", na=False)
    if args.multi == "drop":
        symbols = symbols.where(~multi)

    report = [
        f"probe sets in RMA matrix: {len(rma)}",
        f"with a gene symbol: {int(annot['gene_symbol'].notna().sum())}",
        f"multi-gene probe sets: {int(multi.sum())} ({args.multi})",
    ]
    for method in ["maxmean", "mean"]:
        genes = collapse_to_genes(rma, symbols, method=method)
        assert not genes.isna().any().any()
        path = OUT / f"gpl570_genes_{method}.csv.gz"
        genes.to_csv(path)
        report.append(f"{method}: {genes.shape[0]} genes x {genes.shape[1]} arrays -> {path}")
    (OUT / "gpl570_genes_report.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
