#!/usr/bin/env Rscript
# =============================================================================
# Is phosphosite missingness batch-level (whole TMT plex) or per-rat?
#
# In TMT, ~10 samples are run together in one plex. A site that is not
# selected for MS2 in a plex is missing for ALL samples in that plex.
# For each tissue this script:
#   1. finds plex labels in the package metadata if present; otherwise
#      infers plexes by clustering samples on their missingness patterns
#      (samples in the same plex share missing sites)
#   2. splits every (site x plex) block into: complete / whole-plex missing /
#      partially missing, and reports the share of missing values in each
#   3. checks MNAR signals:
#      (a) plex-level: sites that are whole-plex missing somewhere have lower
#          observed values elsewhere?  (abundance-driven plex dropout)
#      (b) within-plex: in partially-missing blocks, are the observed values
#          lower than the same site's values in complete plexes?
# Output: results/plex_missingness.csv (one row per tissue)
# =============================================================================
suppressPackageStartupMessages({
  library(MotrpacRatTraining6moData)
  library(data.table)
})
set.seed(100)
out_dir <- file.path(Sys.getenv("PROJ", "."), "results")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

items <- data(package = "MotrpacRatTraining6moData")$results[, "Item"]
load_obj <- function(nm) {
  e <- new.env(); data(list = nm, package = "MotrpacRatTraining6moData", envir = e)
  get(nm, envir = e)
}
sample_cols <- function(dt) {
  cn <- names(dt); cn[grepl("^[0-9]+$", cn) & vapply(dt, is.numeric, logical(1))]
}

# ---- 1. look for plex labels in small metadata-like objects ------------------
meta_names <- grep("META|PHENO|SAMPLE|PLEX|QC", items, value = TRUE, ignore.case = TRUE)
plex_map <- NULL
for (nm in meta_names) {
  x <- tryCatch(as.data.table(load_obj(nm)), error = function(e) NULL)
  if (is.null(x) || nrow(x) > 1e6) next
  pc <- grep("plex", names(x), value = TRUE, ignore.case = TRUE)
  vc <- grep("^viallabel$|vial_label|^vial", names(x), value = TRUE, ignore.case = TRUE)
  if (length(pc) && length(vc)) {
    cat("plex labels found in", nm, ":", pc[1], "/", vc[1], "\n")
    keep <- unique(x[, c(vc[1], pc[1], intersect("tissue", names(x))), with = FALSE])
    setnames(keep, c(vc[1], pc[1]), c("viallabel", "plex"))
    keep[, viallabel := as.character(viallabel)]
    plex_map <- rbind(plex_map, keep, fill = TRUE)
  }
}
if (is.null(plex_map)) cat("No plex labels found in metadata; plexes will be inferred.\n")

# ---- helpers -----------------------------------------------------------------
infer_plex <- function(na, k) {
  # samples x samples similarity of missingness indicators (sites with any NA)
  keep <- rowSums(na) > 0 & rowSums(na) < ncol(na)
  m <- na[keep, , drop = FALSE] * 1
  d <- as.dist(1 - suppressWarnings(cor(m)))
  d[is.na(d)] <- 1
  cutree(hclust(d, method = "average"), k = k)
}

res <- list()
phos <- grep("^PHOSPHO_.*_NORM", items, value = TRUE)
for (nm in phos) {
  tis <- sub("^PHOSPHO_(.*)_NORM.*$", "\\1", nm)
  dt <- as.data.table(load_obj(nm)); sc <- sample_cols(dt)
  X  <- as.matrix(dt[, ..sc]); na <- is.na(X)

  # plex assignment
  src <- "inferred"
  plex <- NULL
  if (!is.null(plex_map)) {
    pm <- plex_map[viallabel %in% sc]
    if ("tissue" %in% names(pm)) pm <- pm[grepl(tis, tissue, ignore.case = TRUE) | is.na(tissue)]
    pm <- unique(pm[, .(viallabel, plex)])
    if (nrow(pm) == length(sc) && uniqueN(pm$viallabel) == length(sc)) {
      plex <- pm$plex[match(sc, pm$viallabel)]; src <- "metadata"
    }
  }
  if (is.null(plex)) {
    k <- max(2, round(length(sc) / 10))                 # TMT ~10 samples/plex
    plex <- infer_plex(na, k)
  }
  plex <- as.character(plex); P <- sort(unique(plex))

  # 2. block classification (site x plex)
  miss_cnt <- sapply(P, function(p) rowSums(na[, plex == p, drop = FALSE]))
  size     <- sapply(P, function(p) sum(plex == p))
  whole    <- sweep(miss_cnt, 2, size, "==")
  partial  <- miss_cnt > 0 & !whole
  tot_miss <- sum(na)
  miss_whole   <- sum(miss_cnt * whole)
  miss_partial <- sum(miss_cnt * partial)

  # 3a. plex-level MNAR: mean observed value of sites with any whole-plex dropout
  site_mean <- rowMeans(X, na.rm = TRUE)
  any_whole <- rowSums(whole) > 0
  never_miss <- rowSums(na) == 0
  d_plex <- mean(site_mean[any_whole], na.rm = TRUE) - mean(site_mean[never_miss], na.rm = TRUE)

  # 3b. within-plex MNAR: for sites with >=1 complete and >=1 partial plex,
  # observed mean in partial plexes minus observed mean in complete plexes
  comp <- miss_cnt == 0
  diffs <- c()
  idx <- which(rowSums(partial) > 0 & rowSums(comp) > 0)
  if (length(idx) > 20000) idx <- sample(idx, 20000)
  for (i in idx) {
    pp <- P[partial[i, ]]; cp <- P[comp[i, ]]
    a <- X[i, plex %in% pp]; b <- X[i, plex %in% cp]
    diffs <- c(diffs, mean(a, na.rm = TRUE) - mean(b, na.rm = TRUE))
  }

  res[[tis]] <- data.table(
    tissue = tis, plex_source = src, n_plexes = length(P),
    plex_sizes = paste(size, collapse = "/"),
    pct_missing = round(100 * tot_miss / length(na), 2),
    pct_of_missing_whole_plex = round(100 * miss_whole / tot_miss, 1),
    pct_of_missing_within_plex = round(100 * miss_partial / tot_miss, 1),
    plexMNAR_mean_diff = round(d_plex, 3),
    withinMNAR_mean_diff = round(mean(diffs, na.rm = TRUE), 3),
    withinMNAR_pct_negative = round(100 * mean(diffs < 0, na.rm = TRUE), 1),
    n_sites_within_check = length(idx)
  )
  print(res[[tis]])
}
res <- rbindlist(res)
fwrite(res, file.path(out_dir, "plex_missingness.csv"))
cat("\nInterpretation:\n",
    " pct_of_missing_whole_plex  = share of missing values that are whole-plex dropouts\n",
    " plexMNAR_mean_diff < 0     = sites that drop out of plexes are lower-abundance (MNAR at plex level)\n",
    " withinMNAR_mean_diff < 0   = within a plex, partially-missing sites have lower observed values (MNAR within plex)\n")
cat("DONE plex\n")
