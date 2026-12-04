# geo-extract

Pulls **metadata** and **expression matrices** out of NCBI GEO Series (`GSE…`) and writes an
analysis-ready bundle per dataset: a tidy sample/design table, the matrix, probe→gene
annotation, a QC report, a QC figure, and an Excel workbook.

```bash
geo-extract/geo-extract GSE1297
```

The `geo-extract` wrapper uses the virtual environment inside this folder, so there is nothing
to activate. Output goes to `geo-extract/data/<GSE>/` unless you pass `-o`.

---

## Quick start

```bash
cd geo-extract

./geo-extract GSE1297                          # microarray series, full bundle
./geo-extract GSE164073 --supp auto            # RNA-seq: recover counts from supplementary files
./geo-extract GSE1297 --collapse maxmean --log2 # add gene-level and log2 matrices
./geo-extract GSE6919                          # multi-platform series: one bundle per platform
./geo-extract GSE1297 --metadata-only          # just the design table, no expression download
./geo-extract GSE1297 GSE2034 -o ~/Desktop/geo-data
./geo-extract --from-file accessions.txt       # one accession per line, # comments allowed
./geo-extract --help                           # every flag
```

## What you get

| File | What it is |
|---|---|
| `<GSE>_samples.csv` | **The design table.** One row per sample, indexed by GSM id. Every `characteristics_ch1` entry (`"age: 85"`) becomes its own column (`age`), so you can group and filter directly. |
| `<GSE>_expression_matrix.csv.gz` | Features × samples, numbers only. Columns are GSM ids in the same order as the design table. |
| `<GSE>_expression_matrix_annotated.csv.gz` | Same matrix with `gene_symbol` / `gene_title` / `entrez_id` columns in front — for reading, not for maths. |
| `<GSE>_gene_matrix.csv.gz` | Gene-level matrix (`--collapse`). |
| `<GSE>_expression_matrix_log2.csv.gz` | log2(x + 1) version (`--log2`). |
| `<GSE>_platform_<GPL>_probe_to_gene.csv.gz` | Probe → gene map, including `gene_symbol_all` for multi-gene probes. |
| `<GSE>_series_metadata.json` / `.txt` | Study-level fields: title, summary, overall design, PubMed id, contributors. |
| `<GSE>_qc_report.txt` / `.json` | Shape, missingness, value range, scale detection, per-sample statistics, candidate design factors. Read the `.txt` first, before trusting a matrix. |
| `<GSE>_qc_plots.png` | Per-sample distributions, median-signal drift, PCA, sample–sample correlation. Fastest way to spot a bad dataset — see [Things worth knowing](#things-worth-knowing). |
| `<GSE>_supplementary_files.txt` | Every supplementary file with its URL and size. |
| `<GSE>.xlsx` | Series info + samples + QC + matrix in one workbook (matrix skipped above ~1M cells). |
| `<GSE>_manifest.json` | Every URL, size and md5 downloaded, plus the options and warnings for the run — so a result can be reproduced or audited. |
| `raw/` | Cached downloads (`<GSE>_series_matrix.txt.gz` and/or `<GSE>_family.soft.gz`). Re-running is then offline and instant; `--no-keep-raw` deletes them, `--refresh` re-downloads. |

`<GSE>_samples.csv` and `<GSE>_expression_matrix.csv.gz` are the two files an actual analysis loads
(joined on GSM id, see below); everything else is either metadata, QC, or a convenience export.

## Reading the results back

```python
import pandas as pd

samples = pd.read_csv("data/GSE1297/GSE1297_samples.csv", index_col=0)
matrix  = pd.read_csv("data/GSE1297/GSE1297_expression_matrix.csv.gz", index_col=0)

matrix = matrix[samples.index]                       # guarantee the same order
controls = samples.index[samples["group"] == "Control"]
matrix[controls].head()
```

Or skip the files entirely and work in memory:

```python
import sys; sys.path.insert(0, "path/to/geo-extract")
from geo_extract import load_series

result = load_series("GSE1297", write=False)   # downloads are still cached in data/
dataset = result.datasets[0]
dataset.samples, dataset.matrix, dataset.series, dataset.qc
```

## The options that matter

- `--collapse maxmean` — microarrays have several probes per gene. `maxmean` keeps the probe with
  the highest mean signal, which is the usual choice: averaging probes mixes a good probe with a
  dead one for the same gene. Use `mean` / `median` / `sum` / `max` when you do want aggregation
  (`sum` is the sensible one for counts).
- `--log2` — writes an **extra** file rather than overwriting, because most microarray series on
  GEO are already log-scaled and transforming twice silently ruins an analysis. The QC report tells
  you which case you have (`looks_log_scaled`, `suggested_transform`).
- `--supp auto` — sequencing series usually ship an **empty** matrix table, with the real values in
  supplementary files. This downloads the most matrix-looking one and maps its columns back to GSM
  ids. If the columns cannot be matched to samples, the tool says so loudly instead of guessing.
- `--group-col <column>` — which sample column colours the PCA. By default it guesses, preferring
  condition-like columns (`group`, `treatment`, `disease`, `genotype`…) over demographics
  (`sex`, `age`, `donor`…).
- `--slim` — drops contact and protocol fields from the design table.
- `--metadata-only` — no expression data, so it is fast enough to survey many accessions.

## How it finds the data

1. `ftp.ncbi.nlm.nih.gov/geo/series/<bucket>/<GSE>/matrix/*_series_matrix.txt.gz` — one file per
   platform, which is why a multi-platform series produces `<GSE>-<GPL>_…` bundles.
2. `…/soft/<GSE>_family.soft.gz` if no series matrix exists — the matrix is then rebuilt from each
   sample's `VALUE` column.
3. `GEOparse` as a last-resort parser.
4. If the matrix table is empty: NCBI's generated RNA-seq counts, then the supplementary files.

Annotation comes from `GPL<n>.annot.gz` (NCBI's curated probe→Entrez mapping) and falls back to the
platform table inside the series' own SOFT file.

## Things worth knowing

- **Only the `ftp.ncbi.nlm.nih.gov` host is reliable for scripts.** The `www.ncbi.nlm.nih.gov`
  CGI endpoints serve a reCAPTCHA challenge to automated requests, so the NCBI-generated RNA-seq
  counts step often fails — that is expected, and every download is checked for gzip magic bytes so
  an HTML challenge page can never be parsed as data.
- **Multi-gene probes**: `1007_s_at` maps to `MIR4640///DDR1`. `gene_symbol` keeps the first entry
  (what GEO2R does) and `gene_symbol_all` keeps the whole field, so nothing is silently lost.
- **Supplementary matrices are not standardised.** Column names may be lab ids that match no GEO
  sample (e.g. GSE52778's cuffdiff table). The tool warns and labels the source accordingly; check
  the `relation` column of the design table for the SRA link when only raw reads exist.
- The QC figure is the fastest way to spot a bad dataset: a sample that sits apart on the
  correlation heatmap or drifts on the median-signal panel is usually a failed array.

## Environment

Python 3.13 in `.venv` next to the script, with pandas, numpy, requests, tqdm, openpyxl,
matplotlib and GEOparse. Exact versions are in `requirements.txt`.

Developed on macOS originally; now runs on Linux (Debian 13) with the system Python 3.13
(`/usr/bin/python3.13`). The `.venv` is not portable between machines/OSes — rebuild it on each
one rather than copying it over.

**Linux (Debian/Ubuntu):**

```bash
sudo apt install python3.13-venv   # provides ensurepip; needed once per machine

rm -rf geo-extract/.venv
python3.13 -m venv geo-extract/.venv
geo-extract/.venv/bin/pip install --upgrade pip
geo-extract/.venv/bin/pip install -r geo-extract/requirements.txt
```

**macOS (Homebrew):**

```bash
rm -rf geo-extract/.venv
$(brew --prefix python@3.13)/bin/python3.13 -m venv geo-extract/.venv
geo-extract/.venv/bin/pip install -r geo-extract/requirements.txt
```
