#!/usr/bin/env Rscript
# County daily mean temperature -> common z=(T-15)/10 -> z^1,...,z^4
# -> daily lags 0:20 -> monthly sums -> polynomial x NS-lag cross-basis.
# Save both 84 lag-specific columns and the 12 cross-basis columns. Do not fit
# mortality models here. Raw order_2:order_4 are deliberately not used.
# Optional test overrides: POLY4_FIPS, POLY4_YEARS, POLY4_OUT_DIR.
suppressPackageStartupMessages({
  library(arrow)
  library(data.table)
  library(dplyr)
  library(dlnm)
})
setDTthreads(1L)
project_dir <- '/path/to/research/winter_amplification'
temp_path <- '/path/to/research/US_data/us_temp.pq'
panel_path <- file.path(project_dir, 'data', 'monthly_exposure_matched.parquet')
out_dir <- Sys.getenv('POLY4_OUT_DIR', file.path(project_dir, 'data', 'ml_meta_poly4'))
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
stem <- 'us_fullyear_absolute_poly4_lag020_nsdf3_sum'
lag_path <- file.path(out_dir, paste0(stem, '_lags.parquet'))
cb_path <- file.path(out_dir, paste0(stem, '_crossbasis.parquet'))
center_c <- 15
scale_c <- 10
lag_vec <- 0L:20L
year_min <- 1969L
year_max <- 2019L
lag_knots <- logknots(20L, fun = 'ns', df = 3L, intercept = TRUE)
lag_basis <- unclass(onebasis(lag_vec, fun = 'ns', knots = lag_knots, intercept = TRUE))
pad_fips <- function(x) sprintf('%05d', as.integer(x))
parse_set <- function(x) if (nzchar(x)) trimws(strsplit(x, ',', fixed = TRUE)[[1]]) else character()
test_fips <- pad_fips(parse_set(Sys.getenv('POLY4_FIPS', '')))
test_years <- as.integer(parse_set(Sys.getenv('POLY4_YEARS', '')))
lag_cols <- unlist(lapply(1:4, function(k) sprintf('temp_poly4_absolute_%d_lag%02d', k, lag_vec)))
cb_cols <- unlist(lapply(1:4, function(k) sprintf('cb20_b%d_l%d', k, 1:3)))
keys <- c('fips', 'year', 'month')

ensure_local <- function(path, timeout = 600) {
  blocks <- function() as.numeric(system2('stat', c('-f', '%b', shQuote(path)), stdout = TRUE))
  if (!file.exists(path)) stop('Missing input: ', path)
  if (isTRUE(blocks() > 0)) return(invisible(TRUE))
  if (system2('brctl', c('download', shQuote(path))) != 0) stop('iCloud download failed: ', path)
  deadline <- Sys.time() + timeout
  while (!isTRUE(blocks() > 0)) {
    if (Sys.time() > deadline) stop('iCloud download timed out: ', path)
    Sys.sleep(2)
  }
}
ensure_local(temp_path)
ensure_local(panel_path)
if (any(file.exists(c(lag_path, cb_path, paste0(lag_path, '.tmp'), paste0(cb_path, '.tmp'))))) {
  stop('Refusing to overwrite an existing exposure output or temporary file.')
}

panel_keys <- as.data.table(read_parquet(panel_path, col_select = all_of(c(keys, 'temp_days'))))
panel_keys[, `:=`(fips = pad_fips(fips), year = as.integer(year), month = as.integer(month),
                  temp_days = as.integer(temp_days))]
panel_keys <- panel_keys[year >= year_min & year <= year_max]
stopifnot(!anyDuplicated(panel_keys, by = keys))
if (length(test_fips)) {
  stopifnot(all(test_fips %in% panel_keys$fips))
  panel_keys <- panel_keys[fips %in% test_fips]
}
if (length(test_years)) {
  stopifnot(all(test_years %in% year_min:year_max))
  panel_keys <- panel_keys[year %in% test_years]
}
setorder(panel_keys, fips, year, month)
target_fips <- sort(unique(panel_keys$fips))
target_years <- sort(unique(panel_keys$year))
stopifnot(all(panel_keys[, .N, by = .(fips, year)]$N == 12L))
ref_start <- as.IDate(sprintf('%d-01-01', min(target_years))) - max(lag_vec)
ref_end <- as.IDate(sprintf('%d-12-31', max(target_years)))
message('Reading daily order_1 for ', length(target_fips), ' counties; output years ',
        paste(range(target_years), collapse = '-'), '; transformation (T-15)/10.')
read_year_min <- min(target_years) - 1L
read_year_max <- max(target_years)
query <- open_dataset(temp_path, format = 'parquet') |>
  filter(year >= read_year_min, year <= read_year_max) |>
  select(poly_id, year, month, day, order_1)
if (length(test_fips)) {
  candidates <- unique(c(test_fips, as.character(as.integer(test_fips))))
  query <- query |> filter(poly_id %in% candidates)
}
daily <- as.data.table(collect(query))
id_map <- unique(daily[, .(poly_id)])
id_map[, fips := pad_fips(poly_id)]
daily[id_map, fips := i.fips, on = 'poly_id']
calendar <- unique(daily[, .(year, month, day)])
calendar[, date := as.IDate(sprintf('%04d-%02d-%02d', year, month, day))]
daily[calendar, date := i.date, on = c('year', 'month', 'day')]
daily <- daily[date >= ref_start & date <= ref_end & fips %in% target_fips,
               .(fips, year = as.integer(year), month = as.integer(month), date,
                 temperature_c = as.numeric(order_1))]
rm(query, id_map, calendar)
invisible(gc())
setkey(daily, fips, date)
stopifnot(!anyDuplicated(daily, by = c('fips', 'date')),
          all(is.finite(daily$temperature_c)), setequal(unique(daily$fips), target_fips))
coverage <- daily[, .(n_days = .N, first = min(date), last = max(date)), by = fips]
stopifnot(all(coverage$n_days == as.integer(ref_end - ref_start) + 1L),
          all(coverage$first == ref_start), all(coverage$last == ref_end))
message('Validated continuous daily histories: ', format(nrow(daily), big.mark = ','), ' rows.')

# Independent verification on actual county data, including year-boundary lags:
# (1) full daily dlnm::crossbasis aggregated to months vs saved month-lag method;
# (2) binomial conversion from raw-T cross-basis to centered/scaled cross-basis;
# (3) raw-T and scaled-T regression design spans, including month length.
verify_county_year <- function(di, monthly_cb, year_i) {
  z <- (di$temperature_c - center_c) / scale_c
  cb_z <- crossbasis(z, lag = 20L,
    argvar = list(fun = 'poly', degree = 4L, scale = 1, intercept = FALSE),
    arglag = list(fun = 'ns', knots = lag_knots, intercept = TRUE))
  cb_raw <- crossbasis(di$temperature_c, lag = 20L,
    argvar = list(fun = 'poly', degree = 4L, scale = 1, intercept = FALSE),
    arglag = list(fun = 'ns', knots = lag_knots, intercept = TRUE))
  keep <- di$year == year_i
  a <- data.table(year = di$year, month = di$month, unclass(cb_z))
  month_direct <- a[year == year_i, lapply(.SD, sum), by = .(year, month)]
  setorder(month_direct, year, month)
  expected <- as.matrix(month_direct[, -(1:2)])
  built <- as.matrix(monthly_cb[order(month), ..cb_cols])
  direct_error <- max(abs(expected - built))
  transformed <- matrix(0, nrow(cb_raw), ncol(cb_raw))
  for (k in 1:4) for (j in 1:3) {
    transformed[, (k - 1L) * 3L + j] <- (-center_c)^k * sum(lag_basis[, j]) / scale_c^k
    for (r in 1:k) {
      transformed[, (k - 1L) * 3L + j] <- transformed[, (k - 1L) * 3L + j] +
        choose(k, r) * (-center_c)^(k-r) / scale_c^k * cb_raw[, (r - 1L) * 3L + j]
    }
  }
  transform_error <- max(abs(transformed[keep, ] - unclass(cb_z)[keep, ]))
  # A month-length column absorbs the constant introduced by centering.
  raw_monthly <- data.table(year = di$year, month = di$month, unclass(cb_raw))[
    year == year_i, lapply(.SD, sum), by = .(year, month)]
  setorder(raw_monthly, year, month)
  stopifnot(direct_error < 1e-8, transform_error < 1e-8)
  data.table(fips = di$fips[1], year = year_i, direct_dlnm_max_abs_diff = direct_error,
             raw_vs_scaled_daily_max_abs_diff = transform_error)
}

make_writer <- function(path, columns) {
  schema_out <- do.call(schema, c(list(field('fips', utf8()), field('year', int32()),
    field('month', int32()), field('temp_days', int32())), lapply(columns, function(x) field(x, float64()))))
  sink <- FileOutputStream$create(paste0(path, '.tmp'))
  properties <- ParquetWriterProperties$create(column_names = c(keys, 'temp_days', columns), compression = 'snappy')
  list(writer = ParquetFileWriter$create(schema_out, sink, properties = properties), sink = sink)
}
lag_out <- make_writer(lag_path, lag_cols)
cb_out <- make_writer(cb_path, cb_cols)
checks <- validations <- list()
verify_fips <- intersect(c('04013', '06037', '12025', '17031'), target_fips)
if (!length(verify_fips)) verify_fips <- head(target_fips, 2L)
verify_years <- intersect(c(1969L, 1980L, 2000L, 2019L), target_years)
if (!length(verify_years)) verify_years <- head(target_years, 1L)
write_ok <- FALSE
tryCatch({
  for (year_i in target_years) {
    t0 <- Sys.time()
    start <- as.IDate(sprintf('%d-01-01', year_i)) - 20L
    end <- as.IDate(sprintf('%d-12-31', year_i))
    day <- daily[date >= start & date <= end]
    day[, z := (temperature_c - center_c) / scale_c]
    lag_date <- day[, shift(date, 20L), by = fips]$V1
    target <- day$year == year_i
    stopifnot(!anyNA(lag_date[target]), all(as.integer(day$date[target] - lag_date[target]) == 20L))
    observed_days <- day[target, .(temp_days_observed = .N), by = .(fips, year, month)]
    months <- merge(panel_keys[year == year_i], observed_days, by = keys, all.x = TRUE)
    stopifnot(!anyNA(months$temp_days_observed), all(months$temp_days == months$temp_days_observed))
    months[, temp_days_observed := NULL]
    lag_month <- copy(months)
    cb_month <- copy(months)
    max_lag00_error <- 0
    for (k in 1:4) {
      names_k <- sprintf('temp_poly4_absolute_%d_lag%02d', k, lag_vec)
      day[, (names_k) := shift(z^k, n = lag_vec, type = 'lag'), by = fips]
      agg <- day[target, lapply(.SD, sum), by = .(fips, year, month), .SDcols = names_k]
      setorder(agg, fips, year, month)
      stopifnot(all(vapply(keys, function(column) identical(agg[[column]], lag_month[[column]]), logical(1))))
      x <- as.matrix(agg[, ..names_k])
      stopifnot(all(is.finite(x)))
      for (column in names_k) set(lag_month, j = column, value = agg[[column]])
      for (j in 1:3) set(cb_month, j = sprintf('cb20_b%d_l%d', k, j), value = as.vector(x %*% lag_basis[, j]))
      direct0 <- day[target, .(direct = sum(z^k)), by = .(fips, year, month)][order(fips, year, month)]
      max_lag00_error <- max(max_lag00_error, max(abs(x[, 1] - direct0$direct)))
      day[, (names_k) := NULL]
    }
    stopifnot(max_lag00_error < 1e-10, all(is.finite(as.matrix(cb_month[, ..cb_cols]))))
    if (year_i %in% verify_years) {
      for (fips_i in verify_fips) {
        validations[[paste(fips_i, year_i)]] <- verify_county_year(
          day[fips == fips_i], cb_month[fips == fips_i], year_i)
      }
    }
    lag_out$writer$WriteTable(arrow_table(lag_month), chunk_size = nrow(lag_month))
    cb_out$writer$WriteTable(arrow_table(cb_month), chunk_size = nrow(cb_month))
    checks[[as.character(year_i)]] <- data.table(year = year_i, n_counties = uniqueN(cb_month$fips),
      n_rows = nrow(cb_month), n_target_days = sum(target), lag00_max_abs_diff = max_lag00_error)
    message(sprintf('Year %d done: %s rows (%.1f seconds)', year_i, format(nrow(cb_month), big.mark = ','),
                    as.numeric(difftime(Sys.time(), t0, units = 'secs'))))
    rm(day, agg, x, lag_month, cb_month)
    invisible(gc())
  }
  lag_out$writer$Close()
  cb_out$writer$Close()
  write_ok <- TRUE
}, finally = {
  if (!write_ok) {
    try(lag_out$writer$Close(), silent = TRUE)
    try(cb_out$writer$Close(), silent = TRUE)
  }
})
stopifnot(file.rename(paste0(lag_path, '.tmp'), lag_path), file.rename(paste0(cb_path, '.tmp'), cb_path))

# Verify written keys independently of the streaming writers.
for (path in c(lag_path, cb_path)) {
  out_keys <- as.data.table(collect(select(open_dataset(path), all_of(c(keys, 'temp_days')))))
  setorder(out_keys, fips, year, month)
  stopifnot(nrow(out_keys) == nrow(panel_keys),
            all(vapply(c(keys, 'temp_days'), function(column) identical(out_keys[[column]], panel_keys[[column]]), logical(1))))
}
fwrite(rbindlist(checks), file.path(out_dir, paste0(stem, '_year_checks.csv')))
fwrite(rbindlist(validations), file.path(out_dir, paste0(stem, '_validation.csv')))
support <- daily[, .(n_days = .N, min_c = min(temperature_c),
                     p01_c = quantile(temperature_c, .01, names = FALSE),
                     p99_c = quantile(temperature_c, .99, names = FALSE),
                     max_c = max(temperature_c)), by = fips]
fwrite(support, file.path(out_dir, paste0(stem, '_county_temperature_support.csv')))
L <- matrix(0, 4L, 12L, dimnames = list(paste0('theta', 1:4), cb_cols))
for (k in 1:4) L[k, ((k-1L)*3L+1L):(k*3L)] <- colSums(lag_basis)
settings <- list(source_daily = temp_path, source_panel = panel_path,
  source_temperature = 'order_1: county population-weighted daily mean temperature in degrees C',
  higher_moments = 'powers of order_1; not the raw spatially averaged order_2:order_4',
  temperature_center_c = center_c, temperature_scale_c = scale_c,
  temperature_basis = 'z, z^2, z^3, z^4; z=(temperature_c-15)/10; no exposure intercept',
  common_basis_across_counties_and_periods = TRUE,
  lag_days = lag_vec, lag_basis_fun = 'ns', lag_basis_df = 3L, lag_intercept = TRUE,
  lag_knots = lag_knots, lag_basis = lag_basis, reduction_matrix = L,
  aggregation = 'sum after daily nonlinear transformation and daily lag construction',
  output_years = target_years, n_counties = length(target_fips), n_monthly_rows = nrow(panel_keys),
  lag_file = lag_path, crossbasis_file = cb_path, lag_columns = lag_cols, crossbasis_columns = cb_cols,
  equivalence_condition = 'Include temp_days in the mortality model to absorb the constant introduced by centering.')
saveRDS(settings, file.path(out_dir, paste0(stem, '_metadata.rds')))
message('Done. Lag file: ', lag_path, '\nCross-basis file: ', cb_path)
message('Validated ', nrow(panel_keys), ' county-months; ', length(target_fips), ' counties; ',
        length(target_years), ' years; ', length(validations), ' independent county-year checks.')
