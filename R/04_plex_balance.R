#!/usr/bin/env Rscript
# Does each (inferred) TMT plex contain one rat of every sex x training group?
# If yes, whole-plex dropouts remove all arms together and do not bias the
# training contrast. Output: results/plex_balance.csv
suppressPackageStartupMessages({ library(MotrpacRatTraining6moData); library(data.table) })
set.seed(100)
out_dir <- file.path(Sys.getenv("PROJ", "."), "results")
items <- data(package = "MotrpacRatTraining6moData")$results[, "Item"]
load_obj <- function(nm) { e <- new.env(); data(list = nm, package = "MotrpacRatTraining6moData", envir = e); get(nm, envir = e) }
sample_cols <- function(dt) { cn <- names(dt); cn[grepl("^[0-9]+$", cn) & vapply(dt, is.numeric, logical(1))] }
infer_plex <- function(na, k) {
  keep <- rowSums(na) > 0 & rowSums(na) < ncol(na)
  d <- as.dist(1 - suppressWarnings(cor(na[keep, , drop = FALSE] * 1))); d[is.na(d)] <- 1
  cutree(hclust(d, method = "average"), k = k)
}
pheno <- as.data.table(load_obj("PHENO"))
gcol <- intersect(c("group", "training_group", "intervention"), names(pheno))[1]
pheno[, viallabel := as.character(viallabel)]
out <- list()
for (nm in grep("^PHOSPHO_.*_NORM", items, value = TRUE)) {
  tis <- sub("^PHOSPHO_(.*)_NORM.*$", "\\1", nm)
  dt <- as.data.table(load_obj(nm)); sc <- sample_cols(dt)
  plex <- infer_plex(is.na(as.matrix(dt[, ..sc])), max(2, round(length(sc) / 10)))
  info <- pheno[match(sc, viallabel), c("sex", gcol), with = FALSE]
  tab <- data.table(tissue = tis, plex = plex, sex = info$sex, group = info[[gcol]])
  bal <- tab[, .(n = .N, n_cells = uniqueN(paste(sex, group)),
                 composition = paste(sort(paste0(substr(sex, 1, 1), "/", group)), collapse = " ")),
             by = .(tissue, plex)]
  bal[, one_of_each := n_cells == n]
  print(bal)
  out[[tis]] <- bal
}
out <- rbindlist(out)
fwrite(out, file.path(out_dir, "plex_balance.csv"))
cat(sprintf("\nPlexes with one rat per distinct sex x group cell: %d of %d\n",
            sum(out$one_of_each), nrow(out)))
cat(sprintf("Plexes containing all 10 sex x group cells: %d of %d\n",
            sum(out$n_cells == 10), nrow(out)))
cat("DONE balance\n")
