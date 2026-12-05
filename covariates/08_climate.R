# Background climate by consistent county x decade (1970s-2010s).
#
# Temperature: US_data/us_temp.pq, order_1 = population-weighted daily mean (deg C).
#   poly_id is already the mortality consistent-county code, so no crosswalk is needed.
# Precipitation: precip_d1 in winter_amplification/data/monthly_exposure_matched.parquet
#   (monthly sum of daily precipitation, metres -> converted to mm; checked below).
#
# Definitions (confirmed with the user 2026-11-11)
#   summer = Jun-Aug of year Y; winter Y = Dec of Y-1 + Jan-Feb of Y
#   tmean_summer / tmean_winter : mean daily temperature in the season, decade mean
#   tsd_summer / tsd_winter     : within-season SD of daily temperature (each season-year),
#                                 decade mean -> day-to-day variability, no interannual part
#   trange_annual               : warmest minus coldest calendar-month mean in each year, decade mean
#   precip_annual_mm            : 12-month total in each year, decade mean
#   heatwave_days               : days in runs of >= 3 consecutive days with T > county P95
#                                 of all JJA days 1969-2019; counted over the whole calendar
#                                 year; decade mean of annual counts
#   coldspell_days              : same with T < county P5 of all DJF days 1969-2019
# Decades: 1970s = 1969-1979 (11 years), then X0-X9; season-years use the same rule.
#
# Output: ml_meta/data/intermediate/climate_county_decade.csv
#         ml_meta/data/intermediate/climate_thresholds.csv
# Usage : Rscript 08_climate.R

suppressPackageStartupMessages({
  library(data.table)
  library(arrow)
  library(dplyr)
})

root <- "/path/to/research"
temp_file <- file.path(root, "US_data/us_temp.pq")
mort_file <- file.path(root, "winter_amplification/data/monthly_exposure_matched.parquet")
out_dir <- file.path(root, "ml_meta/data/intermediate")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

decade_of <- function(y) ifelse(y <= 1979, "1970s", paste0(floor(y / 10) * 10, "s"))
yrs <- 1969:2019

# iCloud: a full read materialises the file; make sure blocks are on disk first
blocks <- as.numeric(system2("stat", c("-f", "%b", shQuote(temp_file)), stdout = TRUE))
cat("us_temp.pq physical blocks:", blocks, "\n")
if (blocks == 0) stop("us_temp.pq is an iCloud placeholder; open/read it once to download first")

mort_fips <- unique(sprintf("%05d", as.integer(read_parquet(mort_file, col_select = "fips")$fips)))

# ---- daily temperature ----------------------------------------------------------------
t0 <- Sys.time()
dt <- open_dataset(temp_file) |>
  filter(year >= 1968, year <= 2020) |>
  select(poly_id, year, month, day, order_1) |>
  collect() |>
  as.data.table()
dt[, date := as.IDate(sprintf("%04d-%02d-%02d", as.integer(year), as.integer(month), day))]
dt <- dt[date >= as.IDate("1968-12-01") & date <= as.IDate("2020-01-31")]
dt[, fips := sprintf("%05d", as.integer(poly_id))]
dt[, c("poly_id", "day") := NULL]
dt[, `:=`(year = as.integer(year), month = as.integer(month))]
setnames(dt, "order_1", "t")
setkey(dt, fips, date)
cat(sprintf("read %s rows in %.1f min\n", format(nrow(dt), big.mark = ","),
            as.numeric(difftime(Sys.time(), t0, units = "mins"))))

# checks: county set, one row per county-day, no gaps, no missing temperature
stopifnot(!anyDuplicated(dt, by = c("fips", "date")))
cat("counties in temperature file:", uniqueN(dt$fips),
    "| mortality counties missing:", length(setdiff(mort_fips, dt$fips)), "\n")
dt <- dt[fips %in% mort_fips]
n_days <- as.integer(as.IDate("2020-01-31") - as.IDate("1968-12-01")) + 1L
gaps <- dt[, .(n = .N, max_gap = max(diff(as.integer(date))), n_na = sum(is.na(t))), by = fips]
print(gaps[, .(min_n = min(n), max_n = max(n), expected = n_days, max_gap = max(max_gap), n_na = sum(n_na))])
stopifnot(all(gaps$n == n_days), all(gaps$max_gap == 1L), all(gaps$n_na == 0L))

# ---- county thresholds ----------------------------------------------------------------
base <- dt[date >= as.IDate("1969-01-01") & date <= as.IDate("2019-12-31")]
thr <- merge(base[month %in% 6:8, .(p95_summer = quantile(t, 0.95)), by = fips],
             base[month %in% c(12, 1, 2), .(p05_winter = quantile(t, 0.05)), by = fips], by = "fips")
rm(base)
dt <- merge(dt, thr, by = "fips", sort = FALSE)
setkey(dt, fips, date)

# ---- heat waves / cold spells: runs of >= 3 days on the continuous series ----------
dt[, flag := t > p95_summer]
dt[, rid := rleid(fips, flag)]
dt[, hw := flag & .N >= 3L, by = rid]
dt[, flag := t < p05_winter]
dt[, rid := rleid(fips, flag)]
dt[, cs := flag & .N >= 3L, by = rid]
dt[, c("flag", "rid", "p95_summer", "p05_winter") := NULL]

annual <- dt[year %in% yrs, .(heatwave_days = sum(hw), coldspell_days = sum(cs)), by = .(fips, year)]

# annual temperature range from calendar-month means
mon <- dt[year %in% yrs, .(tm = mean(t)), by = .(fips, year, month)]
rng <- mon[, .(trange_annual = max(tm) - min(tm), n_month = .N), by = .(fips, year)]
stopifnot(all(rng$n_month == 12L))
annual <- merge(annual, rng[, .(fips, year, trange_annual)], by = c("fips", "year"))

# ---- seasonal mean and within-season SD ---------------------------------------------------
dt[, season := fifelse(month %in% 6:8, "summer", fifelse(month %in% c(12, 1, 2), "winter", NA_character_))]
dt[, syear := year + as.integer(month == 12L)]
seas <- dt[!is.na(season) & syear %in% yrs,
           .(tmean = mean(t), tsd = sd(t), n = .N), by = .(fips, season, syear)]
stopifnot(seas[season == "summer", all(n == 92L)], seas[season == "winter", all(n %in% 90:91)])
seas_w <- dcast(seas, fips + syear ~ season, value.var = c("tmean", "tsd"))
setnames(seas_w, "syear", "year")
annual <- merge(annual, seas_w, by = c("fips", "year"), all = TRUE)
rm(dt); invisible(gc())

# ---- precipitation ------------------------------------------------------------------------
pr <- as.data.table(read_parquet(mort_file, col_select = c("fips", "year", "month", "precip_d1")))
pr[, fips := sprintf("%05d", as.integer(fips))]
pr <- pr[year %in% yrs, .(precip_annual_mm = 1000 * sum(precip_d1), n_month = .N), by = .(fips, year)]
stopifnot(all(pr$n_month == 12L), !anyNA(pr$precip_annual_mm))
annual <- merge(annual, pr[, .(fips, year, precip_annual_mm)], by = c("fips", "year"), all = TRUE)

cat("\nPrecipitation unit check (1969-2019 mean annual total, mm):\n")
chk <- data.table(fips = c("53033", "04013", "12025", "06037", "17031", "36005"),
                  place = c("King WA (Seattle ~950)", "Maricopa AZ (Phoenix ~200)",
                            "Miami-Dade FL (~1500)", "Los Angeles CA (~380)",
                            "Cook IL (Chicago ~950)", "NYC (~1200)"))
print(merge(chk, annual[, .(mm = round(mean(precip_annual_mm))), by = fips], by = "fips"))

# ---- decade means -------------------------------------------------------------------------
annual[, decade := decade_of(year)]
vars <- c("tmean_summer", "tmean_winter", "tsd_summer", "tsd_winter", "trange_annual",
          "precip_annual_mm", "heatwave_days", "coldspell_days")
clim <- annual[, c(lapply(.SD, mean), list(n_years = .N)), by = .(fips, decade), .SDcols = vars]
setorder(clim, fips, decade)
stopifnot(nrow(clim) == length(mort_fips) * 5L, !anyNA(clim[, ..vars]))
print(clim[, .(n_years = paste(range(n_years), collapse = "-")), by = decade])

cat("\nSanity checks\n")
cat("summer warmer than winter in every county-decade:", clim[, all(tmean_summer > tmean_winter)], "\n")
print(clim[, lapply(.SD, function(x) round(mean(x), 2)), by = decade, .SDcols = vars])

fwrite(clim, file.path(out_dir, "climate_county_decade.csv"))
fwrite(thr, file.path(out_dir, "climate_thresholds.csv"))
cat("saved", file.path(out_dir, "climate_county_decade.csv"), "\n")
