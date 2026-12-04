"""One sample sheet for the 159 GPL570 arrays in the RMA run.

Joins, per array: series, label, control subgroup, severity, cycle phase, patient id (GSE6364
titles) and scan date (read from the CEL headers by 01b_scan_dates.py). Everything downstream reads this
file instead of re-parsing GEO metadata.

No label filter and no control definition is applied here. `control_group` records what each
series says, so the choice between 71 and 34 controls is a filter applied
later, by flag, not baked into the sheet.

Run from the repository root:  pipeline/.venv/bin/python pipeline/02_sample_sheet.py
"""

from pathlib import Path

import pandas as pd

DATA = Path("geo-extract/data")
OUT = Path("pipeline/output")

PHASES = {  # both series' wording -> one vocabulary
    "Proliferative": "PE",
    "Early Secretory": "ESE",
    "Mid-Secretory": "MSE",
    "Mid Secretory": "MSE",
    "Late Secretory": "LSE",
}


def phase_of(text: str) -> str:
    for key, code in PHASES.items():
        if isinstance(text, str) and text.startswith(key):
            return code
    return "unknown"


def gse51981() -> pd.DataFrame:
    s = pd.read_csv(DATA / "GSE51981/GSE51981_samples.csv", index_col=0)
    out = pd.DataFrame(index=s.index)
    out["gse"] = "GSE51981"
    out["label"] = (s["endometriosis_no_endometriosis"] == "Endometriosis").astype(int)
    pathology = s["presence_or_absence_of_uterine_pelvic_pathology"]
    out["control_group"] = pathology.map(
        {"No Uterine Pelvic Pathology": "no_pathology", "Uterine Pelvic Pathology": "other_pathology"}
    ).where(out["label"] == 0)
    out["severity"] = s["endometriosis_severity"].where(out["label"] == 1)
    out["phase"] = s["tissue"].map(phase_of)
    out["patient"] = pd.NA
    return out


def gse6364_unique(keep: list[str]) -> pd.DataFrame:
    s = pd.read_csv(DATA / "GSE6364/GSE6364_samples.csv", index_col=0).loc[keep]
    out = pd.DataFrame(index=s.index)
    out["gse"] = "GSE6364"
    text = s["characteristics_raw"]
    out["label"] = text.str.endswith("Endometriosis").astype(int)
    # GSE6364 calls its controls "normal" and records no pathology field. Whether they meet the
    # stricter 34-control definition is part of the open decision, so keep them distinguishable.
    out["control_group"] = pd.Series("gse6364_normal", index=s.index).where(out["label"] == 0)
    out["severity"] = pd.NA
    out["phase"] = text.map(phase_of)
    out["patient"] = s["title"].str.extract(r"_(\d+)[A-Z]?$")[0]
    return out


def main() -> None:
    scans = pd.read_csv(OUT / "gpl570_scan_dates.csv", index_col=0)
    inputs = pd.read_csv(OUT / "gpl570_rma_inputs.csv", index_col="gsm")
    unique6364 = inputs.index[inputs["gse"] == "GSE6364"].tolist()

    sheet = pd.concat([gse51981(), gse6364_unique(unique6364)])
    sheet.index.name = "gsm"
    assert set(sheet.index) == set(inputs.index)
    sheet = sheet.loc[inputs.index]                          # same order as the RMA matrix

    assert set(scans.index) == set(sheet.index)
    sheet["scan_date"] = scans.loc[sheet.index, "scan_date"]
    sheet["scan_year"] = scans.loc[sheet.index, "scan_year"].astype(int)
    # batch_era (2004 + 2005 as one run) is the batch variable used by ComBat;
    # batch_year is kept only to reproduce the earlier exploratory figure.
    sheet["batch_year"] = sheet["scan_year"].astype(str)
    sheet["batch_era"] = sheet["batch_year"].replace({"2004": "2004-05", "2005": "2004-05"})

    counts = sheet.groupby(["gse", "label"]).size()
    assert counts.to_dict() == {("GSE51981", 0): 71, ("GSE51981", 1): 77, ("GSE6364", 0): 9, ("GSE6364", 1): 2}
    groups = sheet["control_group"].value_counts().to_dict()
    assert groups == {"other_pathology": 37, "no_pathology": 34, "gse6364_normal": 9}, groups

    OUT.mkdir(exist_ok=True)
    sheet.to_csv(OUT / "core_samples.csv")
    print(sheet.groupby(["gse", "label", "control_group"], dropna=False).size().to_string())
    print(pd.crosstab(sheet["batch_era"], sheet["label"]).to_string())
    main_set = sheet[(sheet["label"] == 1) | sheet["control_group"].isin(["no_pathology", "gse6364_normal"])]
    print("main analysis (34 + 9 controls):")
    print(pd.crosstab(main_set["batch_era"], main_set["label"]).to_string())
    print(pd.crosstab(sheet["phase"], sheet["label"]).to_string())


if __name__ == "__main__":
    main()
