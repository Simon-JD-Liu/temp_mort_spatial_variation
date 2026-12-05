#!/usr/bin/env Rscript
# =============================================================================
# Stage 0d: split the development pool into 5 EA-blocked folds
# -----------------------------------------------------------------------------
# The fixed Test set (27 EAs, 471 counties) of ml_meta/data/split_ea2004 is kept
# untouched. The former Train + Dev counties (150 EAs, 2,586 counties) form the
# development pool and are split into 5 folds with the SAME method as
# ml_meta/code/14_ea_split.R:
#   1. each EA keeps its stratum label (NOAA9 region holding most of its 2000 population);
#   2. one draw: within each stratum shuffle the EAs and assign fold by the EA's
#      county midpoint, fold = floor(5 * f) + 1, f in [0, 1);
#   3. 20,000 draws (new seed 261113); keep draws whose 5 folds each hold
#      20% +- 1 pp of the pool's counties; choose the draw minimising
#         sum_{f=1..5} sum_{k=1..9} (q_fk - q_k)^2
#      (q = county shares by each county's own NOAA9 region; DC excluded).
#   EAs are never split, and all five decades of a county share its fold.
# Inputs : ml_meta/data/split_ea2004/{county_ea2004_split.csv, ea2004_split.csv}
# Outputs: ml_meta/data/uamr/splits/
#   uamr_pool_folds.csv          one row per county: fips, set (pool/test), fold, ea2004, noaa_region
#   uamr_pool_fold_composition.csv
#   uamr_pool_fold_search_summary.csv
# Usage  : Rscript s0d_pool_folds.R
# =============================================================================
suppressPackageStartupMessages(library(data.table))
split_dir <- '/path/to/research/ml_meta/data/split_ea2004'
out_dir <- '/path/to/research/ml_meta/data/uamr/splits'
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

seed <- 261113L
n_draws <- 20000L
n_folds <- 5L
tol <- 0.01

u <- fread(file.path(split_dir, 'county_ea2004_split.csv'), colClasses = list(character = 'fips'))
ea <- fread(file.path(split_dir, 'ea2004_split.csv'))
stopifnot(nrow(u) == 3057L, u[, uniqueN(set), by = ea2004][, all(V1 == 1)])
u[, pool := set != 'Test']
stopifnot(u[pool == FALSE, .N] == 471L, u[pool == TRUE, .N] == 2586L)

regions <- c('Northeast', 'Upper Midwest', 'Ohio Valley', 'Southeast', 'Northern Rockies and Plains',
             'South', 'Southwest', 'Northwest', 'West')
pu <- u[pool == TRUE]
ea_t <- ea[ea2004 %in% pu$ea2004][order(ea2004)]
stopifnot(nrow(ea_t) == 150L)

# EA x region county-count matrix (rows in ea_t order); DC has no region.
M <- as.matrix(dcast(pu[!is.na(noaa_region)], ea2004 ~ factor(noaa_region, levels = regions),
                     fun.aggregate = length, value.var = 'fips', drop = FALSE)[, -1])
stopifnot(nrow(M) == nrow(ea_t))
q <- colSums(M) / sum(M)
n_ea <- ea_t$n_counties
N <- sum(n_ea)
idx <- lapply(sort(unique(ea_t$label_region)), function(s) which(ea_t$label_region == s))

draw <- function() {
  fold <- integer(nrow(ea_t))
  for (i in idx) {
    i <- i[sample.int(length(i))]
    f <- (cumsum(n_ea[i]) - n_ea[i] / 2) / sum(n_ea[i])
    fold[i] <- pmin(floor(n_folds * f) + 1L, n_folds)
  }
  fold
}
evaluate <- function(fold) {
  share <- vapply(seq_len(n_folds), function(f) sum(n_ea[fold == f]) / N, 0)
  obj <- 0
  for (f in seq_len(n_folds)) {
    x <- colSums(M[fold == f, , drop = FALSE])
    obj <- obj + sum((x / sum(x) - q)^2)
  }
  c(share, objective = obj)
}

set.seed(seed)
best <- NULL; best_obj <- Inf; best_r <- NA_integer_; n_ok <- 0L
for (r in seq_len(n_draws)) {
  fd <- draw()
  ev <- evaluate(fd)
  if (all(abs(ev[seq_len(n_folds)] - 1 / n_folds) <= tol)) {
    n_ok <- n_ok + 1L
    if (ev['objective'] < best_obj) { best_obj <- ev['objective']; best <- fd; best_r <- r; best_ev <- ev }
  }
}
if (n_ok == 0L) stop('No draw satisfied the fold-size rule; widen tol.')
cat(sprintf('draws %d | all folds within 20%% +- %.1fpp: %d | chosen draw %d | objective %.6f\n',
            n_draws, 100 * tol, n_ok, best_r, best_obj))

ea_t[, fold := best]
u <- merge(u, ea_t[, .(ea2004, fold)], by = 'ea2004', all.x = TRUE)
u[, set := fifelse(pool, 'pool', 'test')]
stopifnot(u[set == 'pool', !anyNA(fold)], u[set == 'test', all(is.na(fold))])

comp <- u[set == 'pool' & !is.na(noaa_region), .N, by = .(fold, noaa_region)]
comp <- merge(CJ(fold = seq_len(n_folds), noaa_region = regions), comp, by = c('fold', 'noaa_region'), all.x = TRUE)
comp[is.na(N), N := 0L]
comp[, share := N / sum(N), by = fold]
comp <- merge(comp, data.table(noaa_region = regions, q_pool = q), by = 'noaa_region')
comp[, diff_pp := 100 * (share - q_pool)]
size <- u[set == 'pool', .(n_counties = .N, n_eas = uniqueN(ea2004)), by = fold][order(fold)]
size[, share_pool := n_counties / sum(n_counties)]
print(size)
cat('max |q_fk - q_k| (pp):', round(comp[, max(abs(diff_pp))], 2), '\n')

fwrite(u[order(fips), .(fips, set, fold, ea2004, noaa_region)], file.path(out_dir, 'uamr_pool_folds.csv'))
fwrite(comp[order(fold, match(noaa_region, regions))], file.path(out_dir, 'uamr_pool_fold_composition.csv'))
fwrite(data.table(seed = seed, n_draws = n_draws, size_rule = 'each fold 20% +- 1pp of pool counties',
                  n_draws_size_ok = n_ok, chosen_draw = best_r, objective = best_obj,
                  max_abs_dev_pp = comp[, max(abs(diff_pp))],
                  r_version = R.version.string, rng_kind = paste(RNGkind(), collapse = ' / ')),
       file.path(out_dir, 'uamr_pool_fold_search_summary.csv'))
cat('saved to', out_dir, '\n')
