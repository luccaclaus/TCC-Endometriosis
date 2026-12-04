# Reference output for tests/test_combat.py: sva::ComBat on the maxmean gene matrix, batch =
# scan year, label protected. Writes a 2,000-gene slice to keep the file small.
#
# Run from the repository root:  Rscript pipeline/tests/sva_combat_reference.R

suppressPackageStartupMessages(library(sva))

expr  <- as.matrix(read.csv(gzfile("pipeline/output/gpl570_genes_maxmean.csv.gz"),
                            row.names = 1, check.names = FALSE))
sheet <- read.csv("pipeline/output/core_samples.csv", row.names = 1)
sheet <- sheet[colnames(expr), ]
expr  <- expr[seq(1, nrow(expr), length.out = 2000), ]

mod <- model.matrix(~ label, data = sheet)
out <- ComBat(expr, batch = as.character(sheet$batch_year), mod = mod, par.prior = TRUE)
write.csv(out, gzfile("pipeline/tests/sva_combat_reference.csv.gz"))
