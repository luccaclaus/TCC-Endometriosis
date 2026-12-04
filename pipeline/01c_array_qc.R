# Per-array quality, RLE and NUSE (affyPLM; Bolstad et al. 2005).
#
# The same 159 arrays as the RMA run (read from gpl570_rma_inputs.csv). fitPLM fits the probe-level
# model with RMA's background and quantile normalization and a robust (M-estimator) summary.
#
# - RLE (Relative Log Expression): per probe set, array value minus the median over all arrays.
#   A good array has median ~0 and a narrow IQR.
# - NUSE (Normalized Unscaled Standard Error): per probe set, the array's standard error divided
#   by the median standard error of that probe set over all arrays. A good array has median ~1.
#
# RLE is computed twice: against all 159 arrays (affyPLM's default) and against the arrays of the
# same scan run (batch_era). Before batch correction, the first one mostly shows the scan-run effect
# (whole runs shifted up or down), which ComBat handles; array quality is judged on the second.
#
# Flags (both rules reported, on within-run RLE and on NUSE):
# - fixed thresholds common in the literature: |RLE median| > 0.1, NUSE median > 1.05;
# - boxplot rule across arrays, on RLE IQR and NUSE median: above Q3 + 1.5 IQR, as in
#   arrayQualityMetrics.
# A flag means "look at this array", not "exclude it".
#
# Run from the repository root after 02_sample_sheet.py:  Rscript pipeline/01c_array_qc.R   (~3 min, a few GB of RAM)

suppressPackageStartupMessages({
  .libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
  library(affy)
  library(affyPLM)
})

out_dir <- "pipeline/output"
inputs  <- read.csv(file.path(out_dir, "gpl570_rma_inputs.csv"))
stopifnot(nrow(inputs) == 159)
paths <- file.path("geo-extract/data", inputs$gse, "cel", inputs$file)

raw <- ReadAffy(filenames = paths, sampleNames = inputs$gsm, compress = TRUE)
plm <- fitPLM(raw, background = TRUE, normalize = TRUE,
              output.param = list(weights = FALSE, residuals = FALSE, varcov = "none",
                                  resid.SE = TRUE))

rle  <- RLE(plm, type = "stats")    # rows: median, IQR
nuse <- NUSE(plm, type = "stats")   # rows: median, IQR

sheet <- read.csv(file.path(out_dir, "core_samples.csv"), row.names = 1)
batch <- sheet[inputs$gsm, "batch_era"]
stopifnot(!anyNA(batch))
chip <- coefs(plm)                                   # probe sets x arrays, log2
rle_run <- chip
for (b in unique(batch)) {
  cols <- batch == b
  rle_run[, cols] <- chip[, cols] - apply(chip[, cols, drop = FALSE], 1, median)
}

qc <- data.frame(gsm = inputs$gsm, gse = inputs$gse, batch_era = batch,
                 rle_median = rle["median", ], rle_iqr = rle["IQR", ],
                 rle_run_median = apply(rle_run, 2, median), rle_run_iqr = apply(rle_run, 2, IQR),
                 nuse_median = nuse["median", ], nuse_iqr = nuse["IQR", ])

upper <- function(x) quantile(x, 0.75) + 1.5 * IQR(x)
lower <- function(x) quantile(x, 0.25) - 1.5 * IQR(x)
qc$flag_fixed <- abs(qc$rle_run_median) > 0.1 | qc$nuse_median > 1.05
# Not applied to the within-run RLE median: each gene's within-run median is one array's own value,
# so many arrays have a median of exactly 0, the spread of medians is tiny and the rule over-flags.
qc$flag_boxplot <- qc$rle_run_iqr > upper(qc$rle_run_iqr) | qc$nuse_median > upper(qc$nuse_median)
write.csv(qc, file.path(out_dir, "gpl570_array_qc.csv"), row.names = FALSE, quote = FALSE)

png(file.path(out_dir, "gpl570_array_qc.png"), width = 2400, height = 1300, res = 150)
par(mfrow = c(2, 1), mar = c(2, 4, 2, 1))
ord <- order(inputs$gse, inputs$gsm)
RLE(plm, main = "RLE (159 arrays)", names = FALSE, outline = FALSE, ylim = c(-0.75, 0.75),
    col = ifelse(qc$flag_fixed | qc$flag_boxplot, "tomato", "grey80"))
abline(h = 0, col = "blue")
NUSE(plm, main = "NUSE (159 arrays)", names = FALSE, outline = FALSE, ylim = c(0.9, 1.3),
     col = ifelse(qc$flag_fixed | qc$flag_boxplot, "tomato", "grey80"))
abline(h = c(1, 1.05), col = c("blue", "red"), lty = c(1, 2))
invisible(dev.off())

cat("RLE (vs all) median range:", round(range(qc$rle_median), 3), "\n")
cat("RLE (within run) median range:", round(range(qc$rle_run_median), 3),
    " IQR range:", round(range(qc$rle_run_iqr), 3), "\n")
cat("NUSE median range:", round(range(qc$nuse_median), 3), "\n")
cat("flagged (fixed thresholds):", sum(qc$flag_fixed), " flagged (boxplot rule):", sum(qc$flag_boxplot), "\n")
flagged <- qc[qc$flag_fixed | qc$flag_boxplot, ]
print(flagged[order(-flagged$nuse_median), c("gsm", "batch_era", "rle_run_median", "rle_run_iqr", "nuse_median", "flag_fixed", "flag_boxplot")], row.names = FALSE, digits = 3)
