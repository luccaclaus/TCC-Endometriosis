# Joint RMA on the GPL570 (HG-U133 Plus 2) core.
#
# Input set: all 148 GSE51981 CELs + the 11 GSE6364 CELs that are not byte-identical copies of
# a GSE51981 array (see pipeline/cel_content_sha256.tsv). Duplicates are excluded so quantile
# normalization doesn't weight those 26 arrays twice.
#
# Deterministic: no random step. Output depends only on the input set and package versions,
# both written next to the matrix.
#
# Run from the repository root:  Rscript pipeline/01_rma_gpl570.R

suppressPackageStartupMessages({
  .libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
  library(affy)
})

data_dir <- "geo-extract/data"
out_dir  <- "pipeline/output"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# --- input set ------------------------------------------------------------------------
hashes <- read.delim("pipeline/cel_content_sha256.tsv", header = FALSE,
                     col.names = c("sha256", "gse", "file"))
hashes <- hashes[hashes$gse %in% c("GSE51981", "GSE6364"), ]
dup_hashes <- hashes$sha256[duplicated(hashes$sha256)]
keep <- hashes$gse == "GSE51981" | !(hashes$sha256 %in% dup_hashes)
inputs <- hashes[keep, ]
inputs <- inputs[order(inputs$gse, inputs$file), ]          # fixed order
stopifnot(sum(inputs$gse == "GSE51981") == 148, sum(inputs$gse == "GSE6364") == 11)

paths <- file.path(data_dir, inputs$gse, "cel", inputs$file)
gsm   <- sub("^(GSM[0-9]+).*", "\\1", inputs$file)

# --- RMA ------------------------------------------------------------------------------
raw <- ReadAffy(filenames = paths, sampleNames = gsm, compress = TRUE)
stopifnot(cdfName(raw) == "HG-U133_Plus_2")
eset <- rma(raw)                                             # log2 output
expr <- exprs(eset)

# --- write ----------------------------------------------------------------------------
con <- gzfile(file.path(out_dir, "gpl570_rma.csv.gz"), "w")
write.csv(round(expr, 6), con, quote = FALSE)
close(con)

write.csv(data.frame(gsm = gsm, gse = inputs$gse, file = inputs$file, sha256 = inputs$sha256),
          file.path(out_dir, "gpl570_rma_inputs.csv"), row.names = FALSE, quote = FALSE)

# raw (pre-RMA) PM intensity summaries, for the before/after QC plot
pm_log <- log2(pm(raw))
raw_q <- t(apply(pm_log, 2, quantile, probs = c(0.05, 0.25, 0.5, 0.75, 0.95)))
write.csv(data.frame(gsm = gsm, gse = inputs$gse, raw_q, check.names = FALSE),
          file.path(out_dir, "gpl570_raw_pm_quantiles.csv"), row.names = FALSE, quote = FALSE)

sink(file.path(out_dir, "gpl570_rma_sessionInfo.txt"))
cat("Run:", format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z"), "\n")
cat("Arrays:", ncol(expr), " Probe sets:", nrow(expr), "\n\n")
print(sessionInfo())
sink()

cat("RMA done:", nrow(expr), "probe sets x", ncol(expr), "arrays\n")
