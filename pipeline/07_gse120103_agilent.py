"""GSE120103 (Agilent GPL6480, one colour): reprocess from the raw Feature Extraction files.

Why not the authors' matrix: it is log2, 75th-percentile normalised and centred per gene in
GeneSpring, and the centring hides 4 arrays with almost no signal.
Same principle as for the Affymetrix arrays: reprocess from raw with one documented method.

Steps (no labels used anywhere except to write the label column of the sample sheet):
1. Parse each FE file: scan date, regular probes only (ControlType == 0), gProcessedSignal
   (background-subtracted, spatially detrended by Feature Extraction), gIsWellAboveBG.
2. Array QC: fraction of probes well above background < QC_MIN_WELL_ABOVE -> array excluded.
   Rule set from the 36 values before any label was looked at in this context; it separates the
   4 failed arrays (0.06-0.37) from the rest (>= 0.46).
3. Replicate probes (same ProbeName printed several times) -> median within the array.
4. log2 (signal floored at 1), then quantile normalisation across the kept arrays.
5. Probe -> gene with the same rule as the GPL570 core (03_collapse_genes.py): single-gene
   probes only, maxmean (main) and mean (comparison).

Output (pipeline/output/): gse120103_samples.csv, gse120103_genes_{maxmean,mean}.csv.gz,
gse120103_report.txt.

Run from the repository root:  pipeline/.venv/bin/python pipeline/07_gse120103_agilent.py
"""

import gzip
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("pipeline/output")
SERIES = Path("geo-extract/data/GSE120103")
RAW = SERIES / "raw_fe"
ANNOT = SERIES / "GSE120103_platform_GPL6480_probe_to_gene.csv.gz"
QC_MIN_WELL_ABOVE = 0.40

_spec = importlib.util.spec_from_file_location("collapse", Path(__file__).parent / "03_collapse_genes.py")
_collapse = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_collapse)
collapse_to_genes = _collapse.collapse_to_genes


def read_fe(path: Path) -> tuple[dict, pd.Series]:
    with gzip.open(path, "rt") as fh:
        head = [next(fh).rstrip("\n").split("\t") for _ in range(3)]
    params = dict(zip(head[1], head[2]))
    feats = pd.read_csv(path, sep="\t", skiprows=9, low_memory=False)
    assert feats.columns[0] == "FEATURES", path
    feats = feats[feats["ControlType"] == 0]
    signal = feats.groupby("ProbeName")["gProcessedSignal"].median()
    info = {
        "scan_date": pd.to_datetime(params["Scan_Date"].split()[0], format="%m-%d-%Y").date(),
        "slide": path.name.split("_")[2],
        "frac_well_above_bg": pd.to_numeric(feats["gIsWellAboveBG"], errors="coerce").mean(),
        "log2_iqr_raw": float(np.subtract(*np.log2(feats["gProcessedSignal"].clip(lower=1)).quantile([0.75, 0.25]))),
    }
    return info, signal


def quantile_normalize(x: pd.DataFrame) -> pd.DataFrame:
    """Each array gets the mean sorted distribution; ties get the average of their quantiles."""
    target = np.sort(x.to_numpy(), axis=0).mean(axis=1)
    grid = np.arange(1, len(target) + 1)
    out = x.rank(axis=0, method="average").apply(lambda r: np.interp(r, grid, target))
    return out


def main() -> None:
    meta = pd.read_csv(SERIES / "GSE120103_samples.csv", index_col=0)
    infos, signals = {}, {}
    for path in sorted(RAW.glob("GSM*.txt.gz")):
        gsm = path.name.split("_")[0]
        infos[gsm], signals[gsm] = read_fe(path)
    assert set(infos) == set(meta.index), "raw files and sample table differ"

    sheet = pd.DataFrame.from_dict(infos, orient="index").loc[meta.index]
    group = meta["sample_group"]
    sheet["label"] = group.str.contains("Stage IV").astype(int)        # sample_group, not source_name_ch1
    sheet["fertility"] = np.where(group.str.contains("Infertile"), "infertile", "fertile")
    sheet["qc_pass"] = sheet["frac_well_above_bg"] >= QC_MIN_WELL_ABOVE
    sheet.index.name = "gsm"
    sheet.to_csv(OUT / "gse120103_samples.csv")

    kept = sheet.index[sheet["qc_pass"]]
    raw = pd.DataFrame(signals)[kept]
    # Two of the failed 2009 arrays use an older grid; a probe present only there is dropped.
    n_partial = int(raw.isna().any(axis=1).sum())
    raw = raw.dropna()
    norm = quantile_normalize(np.log2(raw.clip(lower=1)))

    annot = pd.read_csv(ANNOT, index_col="probe_id")
    symbols = annot["gene_symbol"].where(~annot["gene_symbol_all"].str.contains("///", na=False))

    excluded = sheet[~sheet["qc_pass"]]
    report = [
        f"arrays: {len(sheet)}; QC rule frac_well_above_bg >= {QC_MIN_WELL_ABOVE}",
        f"excluded ({len(excluded)}): " + ", ".join(
            f"{g} (label {r.label}, {r.fertility}, {r.frac_well_above_bg:.2f})" for g, r in excluded.iterrows()),
        f"kept: {len(kept)} = {int(sheet.loc[kept, 'label'].sum())} cases / "
        f"{int((sheet.loc[kept, 'label'] == 0).sum())} controls",
        "kept by label x fertility:\n" + pd.crosstab(sheet.loc[kept, "label"], sheet.loc[kept, "fertility"]).to_string(),
        f"probes (unique ProbeName, regular, on every kept array): {len(raw)} ({n_partial} dropped)",
    ]
    for method in ["maxmean", "mean"]:
        genes = collapse_to_genes(norm, symbols, method=method)
        genes.to_csv(OUT / f"gse120103_genes_{method}.csv.gz")
        report.append(f"{method}: {genes.shape[0]} genes x {genes.shape[1]} arrays")
    (OUT / "gse120103_report.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
