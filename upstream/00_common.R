#!/usr/bin/env Rscript

# Shared settings and helpers for the US full-year two-stage analysis on the
# county local-percentile exposure (ns df = 4 on mid-ECDF u, lag 0-28 monthly sums).
#
# Stage 1 (each county separately, WLS, weights = all-age population):
#   Y = cross-basis + precip_d1 + precip_d2 [+ temp_days] + factor(year) + factor(month)
#   SE clustered by year within county (vcovCL, HC1, cadjust = TRUE, fix = FALSE).
#   Output: 4-dim lag-cumulative coefficients theta = L beta and V = L vcov L'.
# Stage 2: intercept-only random-effects meta (mixmeta, REML), no covariates.

suppressPackageStartupMessages({
  library(arrow)
  library(data.table)
  library(dlnm)
  library(mixmeta)
  library(sandwich)
  library(splines)
})

project_dir <- "/path/to/research/winter_amplification"
panel_path <- file.path(project_dir, "data", "monthly_exposure_matched.parquet")
ml_dir <- file.path(project_dir, "ml_meta")
data_dir <- file.path(ml_dir, "data")
fig_dir <- Sys.getenv("MLMETA_FIG_DIR", file.path(ml_dir, "figs"))
# model results; exposure files are always read from data_dir
result_dir <- Sys.getenv("MLMETA_RESULT_DIR", data_dir)
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(result_dir, recursive = TRUE, showWarnings = FALSE)

year_min <- 1969L
year_max <- 2019L
ns_df <- 4L
exposure_prefix <- "temp_ns_df4_localpct"

knot_versions <- list(
  p10p75p90 = list(knots = c(0.10, 0.75, 0.90), label = "Knots P10 / P75 / P90"),
  p25p50p75 = list(knots = c(0.25, 0.50, 0.75), label = "Knots P25 / P50 / P75")
)
exposure_path <- function(version) {
  file.path(data_dir, sprintf("us_fullyear_lag_ns_df4_localpct_%s_lag028_sum.parquet", version))
}

lag_windows <- c(6L, 13L, 20L)
lag_basis_df <- 3L

outcome_specs <- list(
  crude = list(var = "crude_100k", label = "Crude mortality rate"),
  asr = list(var = "asr2000_100k", label = "Age-standardized mortality rate (US 2000 standard)")
)

age_groups <- c("lt1", "1_4", "5_14", "15_24", "25_34", "35_44", "45_54", "55_64", "65_74", "75_84", "gt85")
# US 2000 standard population per million, NCHS 11 age groups
std_pop_2000 <- c(13818, 55317, 145565, 138646, 135573, 162613, 134834, 87247, 66037, 44842, 15508)

# Main models use temp_days; one extra crude / P10-P75-P90 / lag 0-20 run drops it.
model_grid <- rbind(
  CJ(outcome = names(outcome_specs), version = names(knot_versions), lag_max = lag_windows, temp_days = TRUE),
  data.table(outcome = "crude", version = "p10p75p90", lag_max = 20L, temp_days = FALSE)
)
model_grid[, model_id := sprintf("%s_%s_lag%02d_%s", outcome, version, lag_max, fifelse(temp_days, "td", "notd"))]

percentile_boundary <- c(0, 1)
curve_grid <- seq(0.01, 0.99, by = 0.001)

pad_fips <- function(x) sprintf("%05d", as.integer(x))

make_lag_basis <- function(lag_max) {
  lag_knots <- logknots(lag_max, fun = "ns", df = lag_basis_df, intercept = TRUE)
  unclass(onebasis(0:lag_max, fun = "ns", knots = lag_knots, intercept = TRUE))
}

make_temp_basis <- function(u, version) {
  unclass(ns(u, knots = knot_versions[[version]]$knots, Boundary.knots = percentile_boundary, intercept = FALSE))
}

cb_names <- function(lag_max) {
  as.vector(outer(
    seq_len(lag_basis_df),
    seq_len(ns_df),
    function(j, k) sprintf("cb%02d_b%d_l%d", lag_max, k, j)
  ))
}

# Cross-basis term (k, j) = sum over lags L of lag_basis[L, j] * monthly sum of basis k at lag L.
add_crossbasis <- function(dt, lag_max) {
  lag_basis <- make_lag_basis(lag_max)
  for (k in seq_len(ns_df)) {
    lag_cols <- paste0(exposure_prefix, "_", k, "_lag", sprintf("%02d", 0:lag_max))
    x <- as.matrix(dt[, ..lag_cols])
    for (j in seq_len(ncol(lag_basis))) {
      set(dt, j = sprintf("cb%02d_b%d_l%d", lag_max, k, j), value = as.vector(x %*% lag_basis[, j]))
    }
  }
  invisible(dt)
}

# theta_k = sum_j beta_(k, j) * sum_L lag_basis[L, j]  (lag-cumulative coefficients)
make_reduction_matrix <- function(lag_max) {
  lag_weights <- colSums(make_lag_basis(lag_max))
  terms <- cb_names(lag_max)
  L <- matrix(0, nrow = ns_df, ncol = length(terms), dimnames = list(paste0("theta", seq_len(ns_df)), terms))
  for (k in seq_len(ns_df)) {
    for (j in seq_along(lag_weights)) {
      L[k, sprintf("cb%02d_b%d_l%d", lag_max, k, j)] <- lag_weights[j]
    }
  }
  L
}

# Age-group pieces of each rate (they sum exactly to the total rate):
#   crude_<g>  = 1e5 * deaths in g / all-age population
#   asr2000_<g> = 1e5 * sum over a in g of w_a * deaths_a / pop_a
age_components <- list(
  lt65 = c("lt1", "1_4", "5_14", "15_24", "25_34", "35_44", "45_54", "55_64"),
  a6584 = c("65_74", "75_84"),
  a85p = "gt85"
)

read_outcome_panel <- function(fips_subset = character(), components = FALSE) {
  death_cols <- paste0("deaths_", age_groups)
  pop_cols <- paste0("pop_", age_groups)
  dt <- as.data.table(read_parquet(
    panel_path,
    col_select = dplyr::all_of(c("fips", "year", "month", death_cols, pop_cols, "precip_d1", "precip_d2", "temp_days"))
  ))
  dt[, `:=`(fips = pad_fips(fips), year = as.integer(year), month = as.integer(month), temp_days = as.numeric(temp_days))]
  dt <- dt[year >= year_min & year <= year_max]
  if (length(fips_subset) > 0L) dt <- dt[fips %in% fips_subset]

  if (dt[, any(!complete.cases(.SD)), .SDcols = c(death_cols, pop_cols, "precip_d1", "precip_d2", "temp_days")]) {
    stop("Missing outcome, population or precipitation values in 1969-2019.")
  }
  if (dt[, any(as.matrix(.SD) <= 0), .SDcols = pop_cols]) {
    stop("Non-positive age-group population in 1969-2019.")
  }

  dt[, deaths_all := rowSums(.SD), .SDcols = death_cols]
  dt[, pop_all := rowSums(.SD), .SDcols = pop_cols]
  dt[, crude_100k := 1e5 * deaths_all / pop_all]
  std_w <- std_pop_2000 / sum(std_pop_2000)
  age_rates <- as.matrix(dt[, ..death_cols]) / as.matrix(dt[, ..pop_cols])
  dt[, asr2000_100k := 1e5 * as.vector(age_rates %*% std_w)]
  if (components) {
    for (g in names(age_components)) {
      idx <- match(age_components[[g]], age_groups)
      set(dt, j = paste0("crude_", g), value = 1e5 * rowSums(dt[, death_cols[idx], with = FALSE]) / dt$pop_all)
      set(dt, j = paste0("asr2000_", g), value = 1e5 * as.vector(age_rates[, idx, drop = FALSE] %*% std_w[idx]))
    }
    if (dt[, max(abs(crude_lt65 + crude_a6584 + crude_a85p - crude_100k))] > 1e-8 ||
        dt[, max(abs(asr2000_lt65 + asr2000_a6584 + asr2000_a85p - asr2000_100k))] > 1e-8) {
      stop("Age components do not sum to the total rates.")
    }
  }
  dt[, c(death_cols, pop_cols) := NULL]
  setkey(dt, fips, year, month)
  dt
}

read_exposure <- function(version, fips_subset = character()) {
  max_lag <- max(lag_windows)
  lag_cols <- as.vector(outer(
    seq_len(ns_df),
    0:max_lag,
    function(k, L) paste0(exposure_prefix, "_", k, "_lag", sprintf("%02d", L))
  ))
  ds <- open_dataset(exposure_path(version), format = "parquet")
  if (length(fips_subset) > 0L) {
    ds <- ds |> dplyr::filter(fips %in% fips_subset)
  }
  dt <- as.data.table(dplyr::collect(dplyr::select(ds, dplyr::all_of(c("fips", "year", "month", lag_cols)))))
  dt[, `:=`(year = as.integer(year), month = as.integer(month))]
  for (lag_max in lag_windows) add_crossbasis(dt, lag_max)
  dt[, (lag_cols) := NULL]
  setkey(dt, fips, year, month)
  dt
}

vech_names <- function(p = ns_df) {
  idx <- which(lower.tri(diag(p), diag = TRUE), arr.ind = TRUE)
  idx <- idx[order(idx[, "col"], idx[, "row"]), , drop = FALSE]
  sprintf("v%d%d", idx[, "row"], idx[, "col"])
}

vech_to_matrix <- function(v, p = ns_df) {
  m <- matrix(0, p, p)
  m[lower.tri(m, diag = TRUE)] <- v
  m[upper.tri(m)] <- t(m)[upper.tri(m)]
  m
}

# ---- Stage 1: one county, one outcome ------------------------------------------

reduction_matrices <- setNames(lapply(lag_windows, make_reduction_matrix), as.character(lag_windows))

# vcov_type: "cl_year" = clustered by year (HC1, cadjust);
#            "nw"      = Newey-West HAC, lag = floor(4 (n/100)^(2/9)); rows must be in time order
fit_county_model <- function(dt_i, outcome_var, lag_max, use_temp_days, vcov_type = "cl_year") {
  terms <- cb_names(lag_max)
  rhs <- c(terms, "precip_d1", "precip_d2", if (use_temp_days) "temp_days", "factor(year)", "factor(month)")
  fit <- lm(reformulate(rhs, response = outcome_var), data = dt_i, weights = pop_all)
  b <- coef(fit)
  if (anyNA(b)) {
    stop("Not estimable: ", paste(names(b)[is.na(b)], collapse = ", "))
  }
  if (vcov_type == "nw" && is.unsorted(dt_i$year * 12L + dt_i$month, strictly = TRUE)) {
    stop("Newey-West needs county rows in strict time order.")
  }
  vc <- switch(
    vcov_type,
    cl_year = vcovCL(fit, cluster = dt_i$year, type = "HC1", cadjust = TRUE, fix = FALSE),
    nw = NeweyWest(fit, lag = floor(4 * (nrow(dt_i) / 100)^(2 / 9)), prewhite = FALSE, adjust = TRUE),
    stop("Unknown vcov_type: ", vcov_type)
  )
  L <- reduction_matrices[[as.character(lag_max)]]
  V <- L %*% vc[terms, terms] %*% t(L)
  V <- (V + t(V)) / 2
  list(
    theta = as.vector(L %*% b[terms]),
    vech = V[lower.tri(V, diag = TRUE)],
    eig_min = min(eigen(V, symmetric = TRUE, only.values = TRUE)$values),
    n_obs = nobs(fit),
    df_resid = fit$df.residual
  )
}

# ---- Stage 2: random-effects meta and pooled curve --------------------------

# d: one row per county with theta1..theta4 and vech(V) columns
# init_psi: optional starting value for the unstructured Psi (speeds up refits, same optimum)
fit_meta <- function(d, init_psi = NULL) {
  Y <- as.matrix(d[, paste0("theta", seq_len(ns_df)), with = FALSE])
  S <- as.matrix(d[, vech_names(), with = FALSE])
  for (bscov in c("unstr", "diag")) {
    control <- list(showiter = FALSE)
    if (bscov == "unstr" && !is.null(init_psi)) control$initPsi <- init_psi
    fit <- tryCatch(
      mixmeta(Y ~ 1, S = S, method = "reml", bscov = bscov, control = control),
      error = function(e) {
        message("    mixmeta bscov = ", bscov, " failed: ", conditionMessage(e))
        NULL
      }
    )
    if (!is.null(fit)) return(list(fit = fit, bscov = bscov))
  }
  stop("Random-effects meta failed under both unstructured and diagonal covariance.")
}

# Cumulative curve b(p) - b(ref); ref defaults to the minimum on curve_grid (MMP).
pooled_curve <- function(coef_vec, vcov_mat, version, ref = NULL) {
  B <- make_temp_basis(curve_grid, version)
  eta <- as.vector(B %*% coef_vec)
  if (is.null(ref)) ref <- curve_grid[which.min(eta)]
  D <- B - matrix(make_temp_basis(ref, version), nrow = nrow(B), ncol = ns_df, byrow = TRUE)
  est <- as.vector(D %*% coef_vec)
  se <- sqrt(pmax(rowSums((D %*% vcov_mat) * D), 0))
  data.table(percentile = curve_grid, estimate = est, se = se, low = est - 1.96 * se, high = est + 1.96 * se, mmp = ref)
}

# Contrast vector b(p) - b(ref) for one percentile
contrast_vector <- function(p, ref, version) {
  as.vector(make_temp_basis(p, version) - make_temp_basis(ref, version))
}
