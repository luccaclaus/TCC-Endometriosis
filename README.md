# Transcriptomic Biomarkers for Endometriosis via Ensemble Feature Selection

Undergraduate thesis (TCC), Computer Science, Federal University of Rio Grande do Sul (UFRGS),
2026. Machine Learning & Applications in Biomedical Data Lab (MLAB).

**Author:** Lucca Dellazen Claus
**Advisor:** Profa. Dra. Mariana Recamonde-Mendoza · **Co-advisor:** MSc. Renan Soares de Andrades

---

## Summary

Can a biopsy of eutopic endometrium (the lining of the uterus, sampled without surgery) tell
whether a woman has endometriosis? This work applies ensemble feature selection to public
microarray data from the Gene Expression Omnibus (GEO) to look for a gene panel that answers
that question, and tests whether the panel generalizes to independent cohorts.

- **Training:** GSE51981 + GSE6364 (Affymetrix GPL570), reprocessed together from the raw CEL
  files: 122 arrays (79 cases / 43 controls), 54,675 probe sets → 20,848 genes.
  26 of the 37 GSE6364 arrays are byte-identical copies of GSE51981 arrays and enter only once.
- **External validation (never used for training or model choice):** GSE141549 (Illumina,
  63 / 37), GSE120103 (Agilent, 14 / 18), GSE25628 (Affymetrix GPL571, 8 / 6).
- **Method:** homogeneous ensembles (100 bootstrap bags) of four filters (Wilcoxon, information
  gain, symmetrical uncertainty, variance), aggregated by Borda count or mean of scores, compared
  with a single run of each selector; SVM and GBM classifiers; stability by the Kuncheva index.
  Batch correction (ComBat, label protected) and feature selection are fitted **inside each
  training fold**. Also leave-one-study-out (LOSO) and leave-one-scan-batch-out (LOBO) CV.
- **Result:** the ensemble made some selectors more stable but did not improve prediction. The
  best combination (Wilcoxon + mean of scores + SVM, 3 genes: JSRP1, GPAM, PLD2) reached
  AUC-ROC 0.876 in cross-validation, but **did not generalize**: AUC-ROC 0.37 (GSE141549) and
  0.35 (GSE120103). These genes cannot be considered biomarkers of endometriosis.

## Repository layout

```
geo-extract/          tool written for this work: downloads a GEO series (sample table,
                      expression matrix, platform annotation, raw files) and writes a QC report
  data/GSE141549_prepared/README.md   how GSE141549 was assembled (its series matrix is empty)
pipeline/             preprocessing and analysis, numbered in run order
  efs/                ComBat, selectors, ensembles, evaluation, stability (written from scratch)
  tests/              ComBat vs. sva, selectors, tuning, label-leak guard
  run_all.sh          all experiment runs of the thesis, in order
lab_results/2026-11-14/   results reported in the thesis (summaries, metrics, rankings, SHAP)
```

## Reproducing

Everything runs from the repository root. Python 3.13, R 4.5 with Bioconductor.

**1. Environments**

```bash
python3.13 -m venv geo-extract/.venv && geo-extract/.venv/bin/pip install -r geo-extract/requirements.txt
python3.13 -m venv pipeline/.venv    && pipeline/.venv/bin/pip install -r pipeline/requirements.txt
```

R packages: `affy`, `affyPLM`, `sva` (only for the ComBat reference test), `clusterProfiler`,
`org.Hs.eg.db`.

**2. Data** (all public; not stored in this repository)

```bash
geo-extract/geo-extract GSE51981 GSE6364 GSE25628 GSE120103
```

Raw files: `https://ftp.ncbi.nlm.nih.gov/geo/series/<GSEnnn>/<GSE>/suppl/<GSE>_RAW.tar`
(CEL files for the Affymetrix series, Feature Extraction files for GSE120103). The SHA-256 of
every CEL file is in `pipeline/cel_content_sha256.tsv`. GSE141549 has to be assembled from its supplementary files, as
described in `geo-extract/data/GSE141549_prepared/README.md`.

**3. Preprocessing** (in order)

```bash
pipeline/.venv/bin/python pipeline/00_cel_hashes.py        # detect duplicated arrays
Rscript pipeline/01_rma_gpl570.R                           # joint RMA of the 159 GPL570 arrays
pipeline/.venv/bin/python pipeline/01b_scan_dates.py       # scan batch from the CEL headers
pipeline/.venv/bin/python pipeline/02_sample_sheet.py      # labels, controls, batches
Rscript pipeline/01c_array_qc.R                            # array quality control
pipeline/.venv/bin/python pipeline/03_collapse_genes.py    # probe -> gene (maxmean)
pipeline/.venv/bin/python pipeline/07_gse120103_agilent.py # GSE120103 from the raw FE files
Rscript pipeline/07b_rma_gse25628.R                        # GSE25628, 14 eutopic arrays
```

**4. Experiments**

```bash
SMOKE=1 JOBS=8 pipeline/run_all.sh   # every configuration on a toy budget, a few minutes
JOBS=16 pipeline/run_all.sh          # the full runs (~140 core-hours)
```

`run_all.sh` runs the main cross-validation (5 folds × 20 repeats), LOSO, LOBO and the
sensitivity analyses, then the summaries, the final panel with external validation, and SHAP.
Every random step uses a fixed seed. Figures, projections and enrichment analysis:
`10_figures.py`, `11_projections.py`, `12_final_ranking.py`, `13_gsea.R`.

**Tests**

```bash
for t in pipeline/tests/test_*.py; do pipeline/.venv/bin/python "$t"; done
```

## Note on AI assistance

An AI assistant (Claude, from Anthropic) was used to speed up writing this code. Every design
decision was made by the author, and the code was reviewed and tested as described in the thesis.
