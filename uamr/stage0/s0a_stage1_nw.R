#!/usr/bin/env Rscript
# =============================================================================
# Stage 0a: decade-specific first stage with Newey-West covariance
# -----------------------------------------------------------------------------
# For every county x decade (3,057 x 5 = 15,285 fits), refit EXACTLY the model
# behind the top-right panel of
#   winter_amplification/ml_meta/figs/us_fullyear_absolute_poly4_ols_period_and_lag_er_2x2.png
#   ASMR_m = cb20 (poly4 x NS-lag df3, lag 0-20; 12 columns)
#            + precip_d1 + precip_d2 + temp_days + factor(year) + factor(month)
# by unweighted OLS. Only the covariance changes:
#   OLD: year-clustered HC1 (10-11 clusters)  ->  NEW: Newey-West, lag 4,
#        prewhite = FALSE, adjust = TRUE (same settings as script 15).
# The cumulative lag-0-20 coefficients are theta_raw = L beta, V_raw = L V_NW L'.
#
# In the same pass we compute the daily baseline needed for the ER conversion:
#   A_bar = sum_m ASMR_m / sum_m temp_days_m   (deaths per 100k std pop per day)
# and three diagnostics that are stored but NOT used downstream:
#   djf_ratio, jja_ratio : season-specific daily baseline / A_bar
#   cv_abar              : SD of the annual daily means / sqrt(n_years) / A_bar
#
# Checks: theta_raw must equal the saved year-clustered run to < 1e-9 (OLS point
# estimates do not depend on the covariance estimator); every V_raw must be PD.
#
# Inputs  (read only):
#   winter_amplification/data/monthly_exposure_matched.parquet        (outcomes)
#   winter_amplification/data/ml_meta_poly4/us_fullyear_absolute_poly4_lag020_nsdf3_sum_crossbasis.parquet
#   winter_amplification/data/ml_meta_poly4/us_fullyear_absolute_poly4_lag020_nsdf3_sum_metadata.rds
#   winter_amplification/data/ml_meta_poly4/models/us_fullyear_absolute_poly4_ols_period_and_lag_first_stage_theta.parquet
# Outputs:
#   ml_meta/data/uamr/stage0/uamr_stage1_nw_theta_raw.parquet   (one row per county x decade)
#   ml_meta/data/uamr/stage0/uamr_stage1_nw_status.csv
#   ml_meta/data/uamr/stage0/uamr_stage1_nw_vs_cluster_V.csv     (diagnostic: NW vs old V)
# Usage: Rscript s0a_stage1_nw.R
# =============================================================================

# 00_common.R supplies read_outcome_panel(), cb_names(), vech_names(), pad_fips()
# and outcome_specs; it is the code that built the existing first stage.
source('/path/to/research/winter_amplification/ml_meta/code/00_common.R')
setDTthreads(1L)

poly_dir <- '/path/to/research/winter_amplification/data/ml_meta_poly4'
cb_path <- file.path(poly_dir, 'us_fullyear_absolute_poly4_lag020_nsdf3_sum_crossbasis.parquet')
metadata_path <- file.path(poly_dir, 'us_fullyear_absolute_poly4_lag020_nsdf3_sum_metadata.rds')
old_theta_path <- file.path(poly_dir, 'models', 'us_fullyear_absolute_poly4_ols_period_and_lag_first_stage_theta.parquet')
out_dir <- '/path/to/research/ml_meta/data/uamr/stage0'
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# iCloud guard: brctl is unreliable on this machine, so if a file is still a
# dataless placeholder we force a full sequential read, which materializes it.
ensure_local <- function(path) {
  if (!file.exists(path)) stop('Missing input: ', path)
  blocks <- function() as.numeric(system2('stat', c('-f', '%b', shQuote(path)), stdout = TRUE))
  if (isTRUE(blocks() > 0)) return(invisible(TRUE))
  message('Materializing iCloud placeholder by full read: ', path)
  system2('cat', shQuote(path), stdout = FALSE)
  if (!isTRUE(blocks() > 0)) stop('File still not local after full read: ', path)
}
invisible(lapply(c(panel_path, cb_path, metadata_path, old_theta_path), ensure_local))

# ---- decade definitions (labels match county_decade_X: '1970s', ...) --------
decades <- data.table(decade = c('1970s', '1980s', '1990s', '2000s', '2010s'),
                      start = c(1969L, 1980L, 1990L, 2000L, 2010L),
                      end = c(1979L, 1989L, 1999L, 2009L, 2019L))
decades[, period := sprintf('%d-%d', start, end)]

# ---- design pieces -------------------------------------------------------------
metadata <- readRDS(metadata_path)
stopifnot(metadata$temperature_center_c == 15, metadata$temperature_scale_c == 10,
          identical(metadata$lag_days, 0L:20L), metadata$lag_basis_df == 3L)
terms <- cb_names(20L)                       # cb20_b1_l1 ... cb20_b4_l3
L <- metadata$reduction_matrix               # 4 x 12: sums the lag basis per poly degree
stopifnot(identical(colnames(L), terms))
rhs <- c(terms, 'precip_d1', 'precip_d2', 'temp_days', 'factor(year)', 'factor(month)')
vnames <- vech_names(4L)                     # v11 v21 v31 v41 v22 v32 v42 v33 v43 v44

# ---- data ----------------------------------------------------------------------
message(format(Sys.time()), ' reading outcomes and the lag-20 cross-basis')
outcomes <- read_outcome_panel()             # adds asr2000_100k (monthly ASMR per 100k)
exposure <- as.data.table(read_parquet(cb_path, col_select = dplyr::all_of(c('fips', 'year', 'month', terms))))
keys <- c('fips', 'year', 'month')
stopifnot(!anyDuplicated(outcomes, by = keys), !anyDuplicated(exposure, by = keys))
d <- merge(outcomes, exposure, by = keys, all.x = TRUE)
stopifnot(nrow(d) == nrow(outcomes), all(is.finite(as.matrix(d[, ..terms]))))
rm(outcomes, exposure); invisible(gc())
setkey(d, fips, year, month)
counties <- unique(d$fips)
stopifnot(length(counties) == 3057L, all(d[, .N, by = fips]$N == 612L))

# ---- one fit -------------------------------------------------------------------
fit_one <- function(dpi) {
  # Newey-West needs time-ordered rows; keyed data.table guarantees year-month order.
  stopifnot(!is.unsorted(dpi$year * 12L + dpi$month, strictly = TRUE))
  nw_lag <- floor(4 * (nrow(dpi) / 100)^(2 / 9))   # = 4 for n = 120 and n = 132
  stopifnot(nw_lag == 4L)
  fit <- lm(reformulate(rhs, response = 'asr2000_100k'), data = dpi)
  if (anyNA(coef(fit))) stop('Not estimable: ', paste(names(coef(fit))[is.na(coef(fit))], collapse = ', '))
  stopifnot(is.null(fit$weights), nobs(fit) == nrow(dpi))
  vc <- NeweyWest(fit, lag = nw_lag, prewhite = FALSE, adjust = TRUE)
  V <- L %*% vc[terms, terms] %*% t(L)
  V <- (V + t(V)) / 2
  ev <- eigen(V, symmetric = TRUE, only.values = TRUE)$values

  # Daily baseline and the stored-only diagnostics.
  a_bar <- sum(dpi$asr2000_100k) / sum(dpi$temp_days)
  season_rate <- function(months) dpi[month %in% months, sum(asr2000_100k) / sum(temp_days)]
  annual <- dpi[, .(r = sum(asr2000_100k) / sum(temp_days)), by = year]$r
  list(theta = as.vector(L %*% coef(fit)[terms]), vech = V[lower.tri(V, diag = TRUE)],
       eig_min = min(ev), cond = max(ev) / min(ev), n_obs = nobs(fit),
       n_years = uniqueN(dpi$year), df_resid = fit$df.residual, nw_lag = nw_lag,
       a_bar = a_bar, sum_asr = sum(dpi$asr2000_100k), sum_days = sum(dpi$temp_days),
       djf_ratio = season_rate(c(12L, 1L, 2L)) / a_bar,
       jja_ratio = season_rate(6:8) / a_bar,
       cv_abar = sd(annual) / sqrt(length(annual)) / a_bar)
}

# ---- loop over counties x decades ---------------------------------------------------
rows <- statuses <- vector('list', length(counties) * nrow(decades))
n <- 0L
t0 <- Sys.time()
for (i in seq_along(counties)) {
  if (i == 1L || i %% 250L == 0L) message(format(Sys.time()), ' county ', i, '/', length(counties))
  di <- d[.(counties[i])]
  for (k in seq_len(nrow(decades))) {
    dk <- decades[k]
    dpi <- di[year >= dk$start & year <= dk$end]
    stopifnot(nrow(dpi) == 12L * (dk$end - dk$start + 1L))
    n <- n + 1L
    res <- tryCatch(fit_one(dpi), error = function(e) conditionMessage(e))
    statuses[[n]] <- data.table(fips = counties[i], decade = dk$decade,
                                status = if (is.character(res)) 'failed' else 'ok',
                                message = if (is.character(res)) res else NA_character_)
    if (is.character(res)) next
    rows[[n]] <- cbind(
      data.table(fips = counties[i], decade = dk$decade, period = dk$period,
                 n_obs = res$n_obs, n_years = res$n_years, df_resid = res$df_resid,
                 nw_lag = res$nw_lag, eig_min = res$eig_min, cond = res$cond,
                 a_bar = res$a_bar, sum_asr = res$sum_asr, sum_days = res$sum_days,
                 djf_ratio = res$djf_ratio, jja_ratio = res$jja_ratio, cv_abar = res$cv_abar),
      as.data.table(as.list(setNames(res$theta, paste0('theta', 1:4)))),
      as.data.table(as.list(setNames(res$vech, vnames))))
  }
}
message(format(Sys.time()), ' fits finished in ', format(round(difftime(Sys.time(), t0, units = 'mins'), 1)))
theta <- rbindlist(rows)
status <- rbindlist(statuses)
print(status[, .N, by = .(decade, status)])
stopifnot(nrow(theta) == 15285L, all(status$status == 'ok'))
stopifnot(all(theta$eig_min > 0), all(theta$a_bar > 0))

# ---- check 1: OLS point estimates equal the saved year-clustered run ----------------
old <- as.data.table(read_parquet(old_theta_path))[outcome == 'asr' & row == 'period' & lag_max == 20L]
old[, fips := pad_fips(fips)]
cmp <- merge(theta[, c('fips', 'period', paste0('theta', 1:4), vnames, 'eig_min'), with = FALSE],
             old[, c('fips', 'period', paste0('theta', 1:4), vnames, 'eig_min'), with = FALSE],
             by = c('fips', 'period'), suffixes = c('_nw', '_cl'))
stopifnot(nrow(cmp) == 15285L)
theta_err <- max(abs(as.matrix(cmp[, paste0('theta', 1:4, '_nw'), with = FALSE]) -
                     as.matrix(cmp[, paste0('theta', 1:4, '_cl'), with = FALSE])))
message('max |theta_NW-run - theta_saved| = ', signif(theta_err, 3))
stopifnot(theta_err < 1e-9)

# ---- diagnostic: how much does the covariance change? --------------------------------
# trace ratio NW / clustered, and the ratio of the SE of the curve at two temperatures.
tr <- function(dt, suffix) dt[[paste0('v11', suffix)]] + dt[[paste0('v22', suffix)]] +
  dt[[paste0('v33', suffix)]] + dt[[paste0('v44', suffix)]]
cmp[, trace_ratio := tr(cmp, '_nw') / tr(cmp, '_cl')]
curve_var <- function(dt, suffix, temp_c) {
  b <- ((temp_c - 15) / 10)^(1:4)
  vapply(seq_len(nrow(dt)), function(j) {
    V <- vech_to_matrix(unlist(dt[j, paste0(vnames, suffix), with = FALSE]), 4L)
    drop(t(b) %*% V %*% b)
  }, numeric(1))
}
cmp[, se_ratio_m5 := sqrt(curve_var(cmp, '_nw', -5) / curve_var(cmp, '_cl', -5))]
cmp[, se_ratio_28 := sqrt(curve_var(cmp, '_nw', 28) / curve_var(cmp, '_cl', 28))]
vdiag <- cmp[, .(fips, period, trace_ratio, se_ratio_m5, se_ratio_28,
                 eig_min_nw = eig_min_nw, eig_min_cl = eig_min_cl)]
print(vdiag[, .(median_trace_ratio = median(trace_ratio), p10 = quantile(trace_ratio, .1),
                p90 = quantile(trace_ratio, .9), median_se_ratio_m5 = median(se_ratio_m5),
                median_se_ratio_28 = median(se_ratio_28)), by = period])

# ---- save ---------------------------------------------------------------------------------
write_parquet(theta, file.path(out_dir, 'uamr_stage1_nw_theta_raw.parquet'))
fwrite(status, file.path(out_dir, 'uamr_stage1_nw_status.csv'))
fwrite(vdiag, file.path(out_dir, 'uamr_stage1_nw_vs_cluster_V.csv'))
message(format(Sys.time()), ' saved to ', out_dir)
