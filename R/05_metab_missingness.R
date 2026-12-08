#!/usr/bin/env Rscript
# =============================================================================
# MoTrPAC metabolomics: is missingness per-sample and value-driven (MNAR)?
# For every METAB* data object (per tissue; split by platform if a platform/
# dataset column exists):
#   p, n, % missing, % features with any missing
#   per-sample missingness spread (per-sample MNAR => varies by sample)
#   MNAR signal: Spearman correlation between a feature's missing rate and
#     its mean observed value (negative => low-abundance features go missing)
#   cross-platform shadow candidates: metabolites measured on >= 2 platforms
# Also lists every METAB object name so we can see what the package holds.
# Output: results/metab_missingness.csv
# =============================================================================
suppressPackageStartupMessages({ library(MotrpacRatTraining6moData); library(data.table) })
set.seed(100)
out_dir <- file.path(Sys.getenv("PROJ", "."), "results")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
items <- data(package = "MotrpacRatTraining6moData")$results[, "Item"]
met <- grep("METAB", items, value = TRUE)
cat("METAB objects (", length(met), "):\n", paste(met, collapse = "\n "), "\n\n")
load_obj <- function(nm) { e <- new.env(); data(list = nm, package = "MotrpacRatTraining6moData", envir = e); get(nm, envir = e) }
sample_cols <- function(dt) { cn <- names(dt); cn[grepl("^[0-9]+$", cn) & vapply(dt, is.numeric, logical(1))] }

data_objs <- grep("NORM|DATA", met, value = TRUE)
data_objs <- data_objs[!grepl("DA$|_DA_|TIMEWISE|TRAINING|FEATURE|META", data_objs)]
if (length(data_objs) == 0) data_objs <- met

res <- list()
for (nm in data_objs) {
  dt <- tryCatch(as.data.table(load_obj(nm)), error = function(e) NULL)
  if (is.null(dt)) next
  sc <- sample_cols(dt)
  if (length(sc) < 5) { cat("skip", nm, "(no sample columns)\n"); next }
  pcol <- intersect(c("dataset", "platform", "assay_code", "metabolomics_dataset"), names(dt))[1]
  fcol <- intersect(c("feature_ID", "feature", "metabolite", "refmet_name", "name"), names(dt))[1]
  cat(nm, ": platform col =", pcol, " feature col =", fcol, " columns:",
      paste(head(setdiff(names(dt), sc), 8), collapse = ","), "\n")
  groups <- if (!is.na(pcol)) unique(dt[[pcol]]) else "all"
  n_multi <- NA
  if (!is.na(pcol) && !is.na(fcol)) {
    n_multi <- dt[, .(np = uniqueN(get(pcol))), by = fcol][np >= 2, .N]
  }
  for (gp in groups) {
    sub <- if (gp == "all") dt else dt[get(pcol) == gp]
    X <- as.matrix(sub[, ..sc]); X <- X[, colSums(!is.na(X)) > 0, drop = FALSE]
    if (ncol(X) < 5 || nrow(X) < 10) next
    na <- is.na(X); fmiss <- rowMeans(na); smiss <- colMeans(na)
    part <- fmiss > 0 & fmiss < 1
    rho <- if (sum(part) >= 20) suppressWarnings(cor(fmiss[part], rowMeans(X[part, , drop = FALSE], na.rm = TRUE),
                                                    method = "spearman")) else NA
    res[[paste(nm, gp)]] <- data.table(
      object = nm, platform = gp, p_features = nrow(X), n_samples = ncol(X),
      p_over_n = round(nrow(X) / ncol(X), 1),
      pct_missing = round(100 * mean(na), 2),
      pct_features_any_missing = round(100 * mean(fmiss > 0), 1),
      sample_missing_min_pct = round(100 * min(smiss), 1),
      sample_missing_max_pct = round(100 * max(smiss), 1),
      mnar_rho_missrate_vs_mean = round(rho, 3),
      n_partial_features = sum(part),
      metabolites_on_2plus_platforms = n_multi)
  }
}
res <- rbindlist(res, fill = TRUE)
fwrite(res, file.path(out_dir, "metab_missingness.csv"))
print(res[, .(object, platform, p_features, n_samples, pct_missing, sample_missing_min_pct,
              sample_missing_max_pct, mnar_rho_missrate_vs_mean, metabolites_on_2plus_platforms)])
cat("\nmnar_rho < 0: features with more missing values have lower observed abundance (MNAR).\n")
cat("DONE metab\n")
