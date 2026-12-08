#!/usr/bin/env Rscript
# =============================================================================
# MoTrPAC rat data check for the shadow-variable project.
# For every tissue with phosphoproteomics (PHOSPHO) and global proteomics (PROT):
#   - number of features (p) and samples (n)
#   - missingness: overall, per feature, per sample
#   - how many samples appear in BOTH PHOSPHO and PROT (shadow-variable overlap)
#   - samples per sex x training group (randomized arms)
# Output: results/motrpac_missingness_summary.csv, results/motrpac_overlap.csv
#
# The script discovers object names from the package itself, so it does not
# depend on exact naming. set.seed(100) for any random step.
# =============================================================================
suppressPackageStartupMessages({
  library(MotrpacRatTraining6moData)
  library(data.table)
})
set.seed(100)

out_dir <- file.path(Sys.getenv("PROJ", "."), "results")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

items <- data(package = "MotrpacRatTraining6moData")$results[, "Item"]
cat("Objects in package:", length(items), "\n")

# prefer NORMALIZED data objects; keep only PHOSPHO and PROT
pick <- function(assay) {
  x <- grep(paste0("^", assay, "_"), items, value = TRUE)
  x <- grep("NORM", x, value = TRUE)
  x
}
phos_objs <- pick("PHOSPHO")
prot_objs <- pick("PROT")
cat("PHOSPHO objects:", paste(phos_objs, collapse = ", "), "\n")
cat("PROT objects:   ", paste(prot_objs, collapse = ", "), "\n")
if (length(phos_objs) == 0) {
  cat("\nNo PHOSPHO *NORM* objects found. All items containing PHOSPHO or PROT:\n")
  print(grep("PHOSPHO|PROT", items, value = TRUE))
  stop("Adjust pick() to the names printed above.")
}

load_obj <- function(nm) {
  e <- new.env()
  data(list = nm, package = "MotrpacRatTraining6moData", envir = e)
  as.data.table(get(nm, envir = e))
}

# sample columns = numeric columns whose names look like vial labels (all digits)
sample_cols <- function(dt) {
  cn <- names(dt)
  cn[grepl("^[0-9]+$", cn) & vapply(dt, is.numeric, logical(1))]
}

tissue_of <- function(nm) sub("^(PHOSPHO|PROT)_(.*)_NORM.*$", "\\2", nm)

# phenotype / design (sex, group) if available
pheno <- NULL
if ("PHENO" %in% items) {
  pheno <- load_obj("PHENO")
  cat("PHENO columns:", paste(head(names(pheno), 15), collapse = ", "), "...\n")
}

summ <- list(); ov <- list()
for (nm in c(phos_objs, prot_objs)) {
  dt  <- load_obj(nm)
  sc  <- sample_cols(dt)
  m   <- as.matrix(dt[, ..sc])
  na  <- is.na(m)
  per_feat <- rowMeans(na)
  summ[[nm]] <- data.table(
    object = nm,
    assay = sub("_.*$", "", nm),
    tissue = tissue_of(nm),
    p_features = nrow(m),
    n_samples = ncol(m),
    p_over_n = round(nrow(m) / max(ncol(m), 1), 1),
    pct_missing_overall = round(100 * mean(na), 2),
    pct_features_any_missing = round(100 * mean(per_feat > 0), 2),
    pct_features_over_50pct_missing = round(100 * mean(per_feat > 0.5), 2),
    median_pct_missing_per_sample = round(100 * median(colMeans(na)), 2),
    min_value = signif(min(m, na.rm = TRUE), 4),
    max_value = signif(max(m, na.rm = TRUE), 4)
  )
  cat(sprintf("%-35s p=%6d n=%3d  missing=%5.1f%%\n", nm, nrow(m), ncol(m), 100 * mean(na)))
}
summ <- rbindlist(summ)
fwrite(summ, file.path(out_dir, "motrpac_missingness_summary.csv"))

# overlap of samples between PHOSPHO and PROT in the same tissue
for (ph in phos_objs) {
  tis <- tissue_of(ph)
  pr  <- grep(paste0("^PROT_", tis, "_"), prot_objs, value = TRUE)
  if (length(pr) == 0) next
  s_ph <- sample_cols(load_obj(ph)); s_pr <- sample_cols(load_obj(pr[1]))
  both <- intersect(s_ph, s_pr)
  row <- data.table(tissue = tis, n_phospho = length(s_ph), n_prot = length(s_pr),
                    n_both = length(both))
  if (!is.null(pheno) && "viallabel" %in% names(pheno)) {
    pz <- pheno[as.character(viallabel) %in% both]
    gcol <- intersect(c("group", "training_group", "intervention"), names(pheno))
    scol <- intersect(c("sex"), names(pheno))
    if (length(gcol) && length(scol)) {
      tab <- pz[, .N, by = c(scol[1], gcol[1])]
      row[, by_sex_group := paste(sprintf("%s/%s=%d", tab[[1]], tab[[2]], tab$N), collapse = "; ")]
    }
  }
  ov[[tis]] <- row
}
ov <- rbindlist(ov, fill = TRUE)
fwrite(ov, file.path(out_dir, "motrpac_overlap.csv"))
print(summ); print(ov)
cat("\nDONE: wrote motrpac_missingness_summary.csv and motrpac_overlap.csv to", out_dir, "\n")
