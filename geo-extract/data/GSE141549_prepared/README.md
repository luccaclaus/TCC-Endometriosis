# GSE141549_prepared

Analysis-ready bundle for **GSE141549** (Gabriel et al. 2020 — "Transcriptome analysis of
differential gene expression of endometrium, peritoneum, and endometriosis lesions").

**This bundle was NOT produced by a plain `./geo-extract GSE141549` run — that does not work for
this series.** See "Why this folder exists" below.

## Why this folder exists

`GSE141549`'s **series matrix files are empty**: both `GSE141549-GPL10558_series_matrix.txt.gz` and
`GSE141549-GPL13376_series_matrix.txt.gz` contain sample metadata but **no expression table**
(`n_features: 0`). Running `./geo-extract GSE141549` therefore yields a design table and an empty
matrix — the same failure mode as `GSE248593`.

All expression values live in the series' supplementary files instead. This folder was assembled by
hand from those supplementary files plus the GEO metadata.

## Exactly what was done

**1. Sample metadata** — taken from a `./geo-extract GSE141549 --metadata-only` run, which produces
one bundle per platform because this is a multi-platform series:

- `GSE141549-GPL10558_samples.csv` (72 samples, Illumina HumanHT-12 V4.0)
- `GSE141549-GPL13376_samples.csv` (336 samples, Illumina HumanWG-6 v2.0)

These were concatenated (408 rows) and reduced to the informative columns: `title`,
`source_name_ch1`, `description`, `tissue`, `disease_stage`, `cycle_phase`, `age`, `platform_id`.

**2. Subject (patient) linkage** — **GEO's metadata contains no patient identifier.** Sample titles
are per-sample numbers (`SAMPLE 332 PE`), not per-woman. The linkage exists only in the
supplementary file:

```
https://ftp.ncbi.nlm.nih.gov/geo/series/GSE141nnn/GSE141549/suppl/GSE141549_Sample_link.xlsx
```

That file lists 162 subject groups (`SL 001` … `SL 162`), each row naming the sample titles drawn
from one woman. It was parsed and joined onto the design table by exact sample-title match —
**all 408 samples matched, none unlinked** — producing the `subject_id` column.

**3. Expression matrix** — downloaded from:

```
https://ftp.ncbi.nlm.nih.gov/geo/series/GSE141nnn/GSE141549/suppl/GSE141549_batchCorrectednormalizedArrayscombined.xlsx
```

(147 MB). This is the authors' own **normalized, cross-platform batch-corrected** matrix: 28,248
rows × 410 columns (`Gene_symbol`, `Probe_Id`, then 408 sample columns), already on a log2 scale.
It was read with `openpyxl` in `read_only=True` streaming mode (fast, low memory — a plain
`pd.read_excel` on a file this size is not practical).

Transformations applied, and nothing else:

- One trailing row with an empty `Probe_Id` was skipped → **28,247 probes** retained.
- Column headers (sample titles) were **renamed to GSM accessions**. All 408 column headers matched
  a GEO sample title exactly — verified, zero mismatches in either direction.
- Columns were reordered to match the row order of `GSE141549_samples.csv`.
- Values were **rounded to 6 decimal places** to keep the file size sane. The source values carry
  ~15 significant digits, which is far beyond the real precision of the measurement.
- Duplicate probe IDs were checked for: **none found**, so nothing was dropped on that account.

No normalization, filtering, log-transform, batch correction or imputation was performed here —
the values are the authors' batch-corrected values as published, only rounded.

## Contents

| File | What it is |
|---|---|
| `GSE141549_samples.csv` | Design table, 408 rows indexed by GSM. Original GEO fields plus four derived columns (see below). |
| `GSE141549_expression_matrix.csv.gz` | 28,247 probes × 408 samples, numbers only, columns are GSM ids in the same order as the design table. |
| `GSE141549_expression_matrix_annotated.csv.gz` | Same matrix with a `gene_symbol` column in front (all 28,247 probes have a symbol). For reading, not for maths. |
| `GSE141549_qc_report.json` / `.txt` | QC recomputed on this matrix (not from the empty series matrix). |

Derived columns added to the design table:

- `subject_id` — the woman this sample came from (`SL 001`…`SL 162`), from `Sample_link.xlsx`.
- `is_replicate` — `True` for the 16 samples whose title ends in `Replicate` (technical replicates).
- `tissue_clean` — `tissue` with the ` Replicate` suffix stripped, so replicates group with their tissue.
- `group` — `Healthy` when `disease_stage == "Healthy"`, otherwise `Endometriosis`.

## What is actually in here

QC: 28,247 × 408, **0% missing values**, range 5.02–17.42 (log2 scale confirmed).

| Tissue | Endometriosis | Healthy |
|---|---:|---:|
| Endometrium | 105 | 42 |
| Peritoneum | 39 | 24 |
| Peritoneal endometriosis lesion | 79 | 0 |
| Deep infiltrating endometriosis lesion | 42 | 0 |
| Sacrouterine ligament lesion | 27 | 0 |
| Ovarian endometrioma | 28 | 0 |
| Rectovaginal lesion | 22 | 0 |

**408 samples come from only 162 women** (60 contribute a single sample; the rest up to 8 each).

## Things that will bite you if ignored

- **Group your cross-validation splits by `subject_id`.** One woman can contribute up to 8 samples
  across endometrium, peritoneum and several lesion sites. A random split puts the same woman in
  train and test and inflates every metric.
- **Drop or collapse `is_replicate == True` (16 samples)** before modelling — they are technical
  replicates of other samples in the same matrix, not independent observations.
- **The 408 headline is not the usable N for a diagnostic model.** 198 of the samples are lesions,
  which exist only in cases. For "endometriosis vs control from an endometrial biopsy" the relevant
  subset is:

  ```python
  import pandas as pd
  s = pd.read_csv("GSE141549_samples.csv", index_col=0)
  dx = s[(s.tissue_clean == "Endometrium") & (~s.is_replicate)]
  ```

  which gives **139 samples / 130 women**, split by platform as:

  | Platform | Endometriosis | Healthy |
  |---|---:|---:|
  | GPL13376 (HumanWG-6 v2.0) | 63 | 37 |
  | GPL10558 (HumanHT-12 V4.0) | 39 | **0** |

- **All healthy controls are on GPL13376.** GPL10558 contributes cases only, so including it adds
  39 cases and zero controls across a platform boundary. Restricting to GPL13376 gives the cleanest
  single-platform comparison (63 vs 37). The matrix is batch-corrected, which mitigates but does not
  erase this — the confound is structural, not just technical.
- **Hormonal medication is a real covariate.** `cycle_phase == "medication"` means cycle phase could
  not be determined because the patient was on hormonal treatment. In the endometrium subset that is
  22 cases vs 10 controls — modest imbalance, but worth including as a covariate.
- Lesion-vs-endometrium comparisons within this series answer "how does a lesion differ from
  endometrium", not "does this woman have endometriosis". Do not pool them with the diagnostic
  subset above into one label column.

## Provenance

Built 2026-09-09 from the two supplementary files linked above plus a
`./geo-extract GSE141549 --metadata-only` run. The source `.xlsx` files (147 MB and 19 KB) were not
retained in the repo — re-download them from the URLs above if the bundle needs rebuilding.
