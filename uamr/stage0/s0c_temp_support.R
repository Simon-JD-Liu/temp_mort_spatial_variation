#!/usr/bin/env Rscript
# =============================================================================
# Stage 0c: county x decade temperature support and decade coverage functions
# -----------------------------------------------------------------------------
# Uses ONLY daily temperature (no outcomes), so using all counties is not leakage.
#
# For decade d the relevant days are those entering that decade's first-stage
# design: from 20 days before the decade's first 1 January (lag 20) through
# 31 December of its last year.
#   county x decade : P1, P99 (quantile type 7, as in the exposure build), min, max
#   decade pooled   : P1, P99 over all county-days (equal county-day weight)
#   coverage cov_d(T) on a 0.1 C grid = share of counties with P1_i <= T <= P99_i
#
# Validation: recomputing the FULL-period P1/P99 must reproduce the saved
# county support file of the exposure build (difference < 1e-10).
#
# Input  (read only): US_data/us_temp.pq (column order_1 = daily mean temperature)
#                     ml_meta/data/split_ea2004/county_ea2004_split.csv (county list)
# Outputs: ml_meta/data/uamr/stage0/
#   uamr_temp_support_county_decade.parquet   fips, decade, n_days, min_c, p01_c, p99_c, max_c
#   uamr_temp_pooled_decade.csv               decade, pooled p01/p99, county-day count
#   uamr_temp_coverage_decade.parquet         decade, temperature_c, coverage
# Usage: Rscript s0c_temp_support.R
# =============================================================================
suppressPackageStartupMessages({
  library(arrow)
  library(data.table)
  library(dplyr)
})
setDTthreads(4L)

temp_path <- '/path/to/research/US_data/us_temp.pq'
split_path <- '/path/to/research/ml_meta/data/split_ea2004/county_ea2004_split.csv'
old_support_path <- '/path/to/research/winter_amplification/data/ml_meta_poly4/us_fullyear_absolute_poly4_lag020_nsdf3_sum_county_temperature_support.csv'
out_dir <- '/path/to/research/ml_meta/data/uamr/stage0'
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
pad_fips <- function(x) sprintf('%05d', as.integer(x))

ensure_local <- function(path) {
  if (!file.exists(path)) stop('Missing input: ', path)
  blocks <- function() as.numeric(system2('stat', c('-f', '%b', shQuote(path)), stdout = TRUE))
  if (isTRUE(blocks() > 0)) return(invisible(TRUE))
  message('Materializing iCloud placeholder by full read: ', path)
  system2('cat', shQuote(path), stdout = FALSE)
  if (!isTRUE(blocks() > 0)) stop('File still not local after full read: ', path)
}
invisible(lapply(c(temp_path, split_path, old_support_path), ensure_local))

decades <- data.table(decade = c('1970s', '1980s', '1990s', '2000s', '2010s'),
                      start = c(1969L, 1980L, 1990L, 2000L, 2010L),
                      end = c(1979L, 1989L, 1999L, 2009L, 2019L))
lag_max <- 20L
decades[, `:=`(first_day = as.IDate(sprintf('%d-01-01', start)) - lag_max,
               last_day = as.IDate(sprintf('%d-12-31', end)))]

target_fips <- fread(split_path, colClasses = list(character = 'fips'))$fips
stopifnot(length(target_fips) == 3057L, !anyDuplicated(target_fips))

# ---- read daily temperature (same reading logic as the exposure build) ---------
message(format(Sys.time()), ' reading daily order_1, 1968-2019')
daily <- as.data.table(collect(
  open_dataset(temp_path, format = 'parquet') |>
    filter(year >= 1968L, year <= 2019L) |>
    select(poly_id, year, month, day, order_1)))
id_map <- unique(daily[, .(poly_id)])
id_map[, fips := pad_fips(poly_id)]          # pad to 5 digits (states 01-09!)
daily[id_map, fips := i.fips, on = 'poly_id']
calendar <- unique(daily[, .(year, month, day)])
calendar[, date := as.IDate(sprintf('%04d-%02d-%02d', year, month, day))]
daily[calendar, date := i.date, on = c('year', 'month', 'day')]
daily <- daily[fips %in% target_fips & date >= min(decades$first_day) & date <= max(decades$last_day),
               .(fips, date, temperature_c = as.numeric(order_1))]
rm(id_map, calendar); invisible(gc())
setkey(daily, fips, date)
stopifnot(!anyDuplicated(daily, by = c('fips', 'date')), all(is.finite(daily$temperature_c)),
          setequal(unique(daily$fips), target_fips))
n_expected <- as.integer(max(decades$last_day) - min(decades$first_day)) + 1L
stopifnot(all(daily[, .N, by = fips]$N == n_expected))       # continuous daily histories
message('daily rows: ', format(nrow(daily), big.mark = ','))

# ---- validation against the saved full-period support -----------------------------
full <- daily[, .(p01_c = quantile(temperature_c, .01, names = FALSE),
                  p99_c = quantile(temperature_c, .99, names = FALSE)), by = fips]
old <- fread(old_support_path, colClasses = list(character = 'fips'))
chk <- merge(full, old[, .(fips, p01_old = p01_c, p99_old = p99_c)], by = 'fips')
stopifnot(nrow(chk) == 3057L)
val_err <- chk[, max(abs(c(p01_c - p01_old, p99_c - p99_old)))]
message('full-period P1/P99 vs saved support file: max abs diff = ', signif(val_err, 3))
stopifnot(val_err < 1e-10)

# ---- county x decade support and decade pooled quantiles -------------------------------
support <- vector('list', nrow(decades))
pooled <- vector('list', nrow(decades))
for (k in seq_len(nrow(decades))) {
  dk <- decades[k]
  dd <- daily[date >= dk$first_day & date <= dk$last_day]
  stopifnot(all(dd[, .N, by = fips]$N == as.integer(dk$last_day - dk$first_day) + 1L))
  support[[k]] <- dd[, .(decade = dk$decade, n_days = .N, min_c = min(temperature_c),
                         p01_c = quantile(temperature_c, .01, names = FALSE),
                         p99_c = quantile(temperature_c, .99, names = FALSE),
                         max_c = max(temperature_c)), by = fips]
  pooled[[k]] <- data.table(decade = dk$decade, first_day = dk$first_day, last_day = dk$last_day,
                            n_county_days = nrow(dd),
                            pooled_p01_c = quantile(dd$temperature_c, .01, names = FALSE),
                            pooled_p99_c = quantile(dd$temperature_c, .99, names = FALSE))
  message(dk$decade, ': pooled P1 = ', round(pooled[[k]]$pooled_p01_c, 2),
          ', P99 = ', round(pooled[[k]]$pooled_p99_c, 2))
}
support <- rbindlist(support)
pooled <- rbindlist(pooled)
stopifnot(nrow(support) == 15285L, all(support$p01_c < support$p99_c))

# ---- coverage function on a 0.1 C grid --------------------------------------------------
grid <- seq(floor(min(support$p01_c)), ceiling(max(support$p99_c)), by = 0.1)
coverage <- support[, .(temperature_c = grid,
                        coverage = vapply(grid, function(t) mean(p01_c <= t & p99_c >= t), numeric(1))),
                    by = decade]

write_parquet(support, file.path(out_dir, 'uamr_temp_support_county_decade.parquet'))
fwrite(pooled, file.path(out_dir, 'uamr_temp_pooled_decade.csv'))
write_parquet(coverage, file.path(out_dir, 'uamr_temp_coverage_decade.parquet'))
message(format(Sys.time()), ' saved to ', out_dir)
