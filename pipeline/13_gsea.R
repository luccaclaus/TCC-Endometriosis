# Enrichment analysis, step 2: GSEA on the full final ranking, following
# Colombelli et al. (2022): clusterProfiler, enrichment of gene sets at the TOP of the ranking.
#
# Input: pipeline/output/final/<run>/ranking.csv from 12_final_ranking.py (all training genes, best
# first; score = Wilcoxon mean |z| over the 100 bags).
#
# Choices:
#   - scoreType = "pos": every score is >= 0 (|z|), and the question is whether a gene set sits at the
#     top, i.e. among the genes that best separate cases from controls, in either direction. The
#     direction of a set is read afterwards from the `direction` column of its core genes.
#   - gene sets: GO (BP, MF, CC; org.Hs.eg.db) and KEGG. KEGG is downloaded from the KEGG website at
#     run time (clusterProfiler default), so the run date is recorded in the session file.
#   - set size 10 to 500 genes (clusterProfiler defaults), Benjamini-Hochberg, significant if
#     FDR <= 0.05 (as in Colombelli et al. 2022). All sets are written, with a `significant` column.
#   - background: GSEA has none to choose; it is the ranking itself (genes with an Entrez ID).
#   - symbols -> Entrez IDs with org.Hs.eg.db; unmapped symbols are dropped; a symbol mapped to
#     several IDs keeps the first; an ID reached from several symbols keeps the best-ranked one.
#   - permutations are random (fgsea): set.seed(SEED) right before each call and seed = FALSE
#     (clusterProfiler's seed = TRUE reseeds with a constant, ignoring SEED); eps = 0 for exact
#     small p-values.
#
# Setup once (R 4.5, Bioconductor):  BiocManager::install(c("clusterProfiler", "org.Hs.eg.db"))
# Run from the repository root:  Rscript pipeline/13_gsea.R main
# Output: pipeline/output/final/<run>/ gsea_go.csv, gsea_kegg.csv, gsea_report.txt, gsea_sessionInfo.txt

suppressPackageStartupMessages({
  .libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
  library(clusterProfiler)
  library(org.Hs.eg.db)
})

SEED <- 20261027                        # the seed of the main run
FDR  <- 0.05
args <- commandArgs(trailingOnly = TRUE)
run  <- if (length(args) >= 1) args[1] else "main"
dir  <- file.path("pipeline/output/final", run)

# --- ranking -> named, decreasing vector of Entrez IDs ---------------------------------
rk <- read.csv(file.path(dir, "ranking.csv"), stringsAsFactors = FALSE)
stopifnot(!anyDuplicated(rk$gene), all(is.finite(rk$score)), all(rk$score >= 0),
          !is.unsorted(rev(rk$score)))                  # best first
n_genes <- nrow(rk)

map <- suppressWarnings(bitr(rk$gene, fromType = "SYMBOL", toType = "ENTREZID", OrgDb = org.Hs.eg.db))
map <- map[!duplicated(map$SYMBOL), ]                    # symbol with several IDs: keep the first
rk  <- merge(rk, map, by.x = "gene", by.y = "SYMBOL")    # unmapped symbols are dropped here
rk  <- rk[order(rk$rank), ]
rk  <- rk[!duplicated(rk$ENTREZID), ]                    # ID from several symbols: keep the best-ranked
gl  <- setNames(rk$score, rk$ENTREZID)
stopifnot(!is.unsorted(rev(gl)))

report <- c(sprintf("run: %s   date: %s", run, format(Sys.Date())),
            sprintf("ranking: %d genes; %d with an Entrez ID enter GSEA (%d dropped)",
                    n_genes, length(gl), n_genes - length(gl)),
            sprintf("ties: %d genes share a score with another gene", sum(duplicated(gl))),
            "")

dir_of <- setNames(rk$direction, rk$ENTREZID)
tidy <- function(res, label) {
  raw <- as.data.frame(res)                              # core genes still as Entrez IDs here
  if (nrow(raw) == 0) return(NULL)
  # direction of the core genes (leading edge): share that is higher in endometriosis
  share_up <- vapply(strsplit(raw$core_enrichment, "/"),
                     function(g) mean(dir_of[g] > 0), numeric(1))
  df <- as.data.frame(setReadable(res, OrgDb = org.Hs.eg.db, keyType = "ENTREZID"))
  stopifnot(identical(df$ID, raw$ID))
  df$core_share_up <- share_up
  df$source <- label
  df$significant <- df$p.adjust <= FDR
  df[order(df$p.adjust, -df$NES), ]
}

# --- GO -------------------------------------------------------------------------------
go <- do.call(rbind, lapply(c("BP", "MF", "CC"), function(ont) {
  set.seed(SEED)
  res <- gseGO(geneList = gl, OrgDb = org.Hs.eg.db, ont = ont, keyType = "ENTREZID",
               minGSSize = 10, maxGSSize = 500, pvalueCutoff = 1, pAdjustMethod = "BH",
               scoreType = "pos", eps = 0, seed = FALSE, verbose = FALSE)
  tidy(res, paste0("GO:", ont))
}))

# --- KEGG -----------------------------------------------------------------------------
set.seed(SEED)
kegg_res <- gseKEGG(geneList = gl, organism = "hsa", keyType = "kegg",   # hsa KEGG IDs = Entrez IDs
                    minGSSize = 10, maxGSSize = 500, pvalueCutoff = 1, pAdjustMethod = "BH",
                    scoreType = "pos", eps = 0, seed = FALSE, verbose = FALSE)
kegg <- tidy(kegg_res, "KEGG")

write.csv(go,   file.path(dir, "gsea_go.csv"),   row.names = FALSE)
write.csv(kegg, file.path(dir, "gsea_kegg.csv"), row.names = FALSE)

summ <- function(df, label) {
  if (is.null(df) || nrow(df) == 0) return(sprintf("%s: no gene sets tested", label))
  s <- df[which(df$significant), ]
  head_rows <- if (nrow(s)) sprintf("  %-12s %-60s NES %.2f  FDR %.3g  core %d genes",
                                    s$ID, substr(s$Description, 1, 60), s$NES, s$p.adjust,
                                    lengths(strsplit(s$core_enrichment, "/")))[seq_len(min(15, nrow(s)))]
              else character(0)
  c(sprintf("%s: %d sets tested, %d with FDR <= %.2f", label, nrow(df), nrow(s), FDR), head_rows, "")
}
report <- c(report,
            unlist(lapply(c("GO:BP", "GO:MF", "GO:CC"), function(o) summ(go[go$source == o, ], o))),
            summ(kegg, "KEGG"))
writeLines(report, file.path(dir, "gsea_report.txt"))
cat(report, sep = "\n")

kegg_info <- tryCatch(readLines("https://rest.kegg.jp/info/hsa", warn = FALSE),
                      error = function(e) "KEGG release: could not be read")
writeLines(c(sprintf("run date: %s (KEGG gene sets downloaded on this date)", format(Sys.time())),
             kegg_info, "",
             capture.output(sessionInfo())),
           file.path(dir, "gsea_sessionInfo.txt"))
