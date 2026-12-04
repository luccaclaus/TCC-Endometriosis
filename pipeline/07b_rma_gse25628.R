# GSE25628 (Affymetrix GPL571, HG-U133A_2): RMA for its use as an external validation set.
#
# Separate run from the GPL570 core: GPL571 is a different chip type (different CDF), so it can't
# share an affy run, and as a held-out set it must not be normalized together with the training
# arrays anyway.
#
# Input set: the 14 eutopic endometrium arrays only (8 patients = cases, 6 healthy donors =
# controls). The 8 ectopic lesion arrays are left out BEFORE RMA: quantile
# normalization gives every array in the run the same value distribution, so lesion tissue would
# shift the values of the endometrium arrays.
# Label from the `donor` column, NOT `disease_state` ("Normal (eutopic)" = patient = CASE).
#
# Deterministic. Run from the repository root:  Rscript pipeline/07b_rma_gse25628.R
# Output (pipeline/output/): gse25628_rma.csv.gz (probe sets x 14), gse25628_samples.csv,
#                            gse25628_rma_sessionInfo.txt

suppressPackageStartupMessages({
  .libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
  library(affy)
})

series  <- "geo-extract/data/GSE25628"
out_dir <- "pipeline/output"

s <- read.csv(file.path(series, "GSE25628_samples.csv"), row.names = 1, check.names = FALSE)
s <- s[s$disease_state != "Pathological (ectopic)", ]
stopifnot(nrow(s) == 14, all(s$donor %in% c("patient", "healthy donor")))
s <- s[order(rownames(s)), ]
label <- as.integer(s$donor == "patient")
stopifnot(sum(label) == 8, sum(label == 0) == 6)

paths <- file.path(series, "cel", paste0(rownames(s), ".CEL.gz"))
stopifnot(all(file.exists(paths)))

raw <- ReadAffy(filenames = paths, sampleNames = rownames(s), compress = TRUE)
stopifnot(cdfName(raw) == "HG-U133A_2")
expr <- exprs(rma(raw))                                      # log2 output

con <- gzfile(file.path(out_dir, "gse25628_rma.csv.gz"), "w")
write.csv(round(expr, 6), con, quote = FALSE)
close(con)

write.csv(data.frame(gsm = rownames(s), label = label, donor = s$donor,
                     disease_state = s$disease_state),
          file.path(out_dir, "gse25628_samples.csv"), row.names = FALSE, quote = FALSE)

sink(file.path(out_dir, "gse25628_rma_sessionInfo.txt"))
cat("Run:", format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z"), "\n")
cat("Arrays:", ncol(expr), " Probe sets:", nrow(expr), "\n\n")
print(sessionInfo())
sink()

cat("RMA done:", nrow(expr), "probe sets x", ncol(expr), "arrays\n")
