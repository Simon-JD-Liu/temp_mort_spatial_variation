#!/usr/bin/env Rscript
# =============================================================================
# Stage 0b: convert the first-stage coefficients to excess risk (ER, %)
# -----------------------------------------------------------------------------
# Final ER definition (agreed 2026-11-13):
#   A_bar_{i,d} = sum_m ASMR_{i,d,m} / sum_m temp_days_m      (daily baseline)
#   k_{i,d}     = 100 / A_bar_{i,d}
#   theta_ER    = k * theta_raw ,   V_ER = k^2 * V_raw
#   ER_{i,d}(T) = [c(T) - c(MMT_d)]' theta_ER ,  c(T) = (z, z^2, z^3, z^4), z = (T - 15)/10
# Meaning: excess deaths over lags 0-20 caused by one day at T (vs MMT_d), as a
# percentage of the county-decade's average daily deaths. MMT_d is set later
# (Model 0 on the development pool), so it is NOT computed here.
#
# This script only rescales and merges; it does not touch the regression.
# Inputs : ml_meta/data/uamr/stage0/uamr_stage1_nw_theta_raw.parquet   (s0a)
#          ml_meta/data/uamr/stage0/uamr_temp_support_county_decade.parquet (s0c)
#          ml_meta/data/county_decade_X_imputed.parquet (key check only)
# Output : ml_meta/data/uamr/stage0/uamr_theta_er.parquet  <- MAIN ANALYSIS FILE
# Usage  : Rscript s0b_theta_er.R
# =============================================================================
suppressPackageStartupMessages({
  library(arrow)
  library(data.table)
})
stage0 <- '/path/to/research/ml_meta/data/uamr/stage0'
x_path <- '/path/to/research/ml_meta/data/county_decade_X_imputed.parquet'
vnames <- c('v11', 'v21', 'v31', 'v41', 'v22', 'v32', 'v42', 'v33', 'v43', 'v44')
vech_to_matrix <- function(v) {
  m <- matrix(0, 4, 4)
  m[lower.tri(m, diag = TRUE)] <- v
  m[upper.tri(m)] <- t(m)[upper.tri(m)]
  m
}

raw <- as.data.table(read_parquet(file.path(stage0, 'uamr_stage1_nw_theta_raw.parquet')))
support <- as.data.table(read_parquet(file.path(stage0, 'uamr_temp_support_county_decade.parquet')))
stopifnot(nrow(raw) == 15285L, nrow(support) == 15285L, all(raw$a_bar > 0))

# ---- rescale ----------------------------------------------------------------------
er <- copy(raw)
er[, k := 100 / a_bar]
for (j in 1:4) set(er, j = paste0('theta', j), value = er[[paste0('theta', j)]] * er$k)
for (v in vnames) set(er, j = v, value = er[[v]] * er$k^2)
setnames(er, c('eig_min', 'cond'), c('eig_min_raw', 'cond_raw'))

# eigenvalues of V_ER (scaling by k^2 leaves the condition number unchanged)
ev <- t(vapply(seq_len(nrow(er)), function(i) {
  e <- eigen(vech_to_matrix(unlist(er[i, ..vnames])), symmetric = TRUE, only.values = TRUE)$values
  c(min(e), max(e))
}, numeric(2)))
er[, `:=`(eig_min_er = ev[, 1], cond_er = ev[, 2] / ev[, 1])]
stopifnot(all(er$eig_min_er > 0), max(abs(er$cond_er / er$cond_raw - 1)) < 1e-6)

# ---- merge temperature support ---------------------------------------------------------
er <- merge(er, support[, .(fips, decade, p01_c, p99_c, min_c, max_c, n_temp_days = n_days)],
            by = c('fips', 'decade'), all.x = TRUE)
stopifnot(!anyNA(er$p01_c))

# ---- key check against the covariate table ------------------------------------------------
X <- as.data.table(read_parquet(x_path, col_select = c('fips', 'decade')))
X[, fips := sprintf('%05d', as.integer(fips))]
stopifnot(nrow(X) == 15285L, nrow(merge(er[, .(fips, decade)], X, by = c('fips', 'decade'))) == 15285L)

setcolorder(er, c('fips', 'decade', 'period', paste0('theta', 1:4), vnames, 'k', 'a_bar',
                  'p01_c', 'p99_c'))
setorder(er, fips, decade)
write_parquet(er, file.path(stage0, 'uamr_theta_er.parquet'))

cat('\nk = 100 / A_bar by decade (A_bar in deaths per 100k per day):\n')
print(er[, .(median_a_bar = median(a_bar), median_k = median(k), min_k = min(k), max_k = max(k)), by = decade])
cat('\ntheta_ER summary:\n')
print(summary(er[, paste0('theta', 1:4), with = FALSE]))
cat('\nsaved', file.path(stage0, 'uamr_theta_er.parquet'), '\n')
