# Assemble the county x decade covariate table (one row per consistent county x decade).
#
# Inputs (built by 05b-08):
#   ml_meta/data/intermediate/census_county_decade.csv   census / ACS modules
#   ml_meta/data/intermediate/ahrf_county_decade.csv     health resources
#   ml_meta/data/intermediate/climate_county_decade.csv  background climate
#   ml_meta/data/crosswalk/*.csv                         crosswalk + land area
# plus, read-only: income_panel.pq (BEA pc income, population), mortality panel (65+ pop),
#   LACE 2023 county AC, CDC USDSS county diabetes / obesity / inactivity (2004+)
#
# Output:
#   ml_meta/data/county_decade_X.parquet (+ .csv)
#   ml_meta/data/county_decade_X_dictionary.csv
#   ml_meta/data/diagnostics/county_decade_X_missing.csv
# Usage: Rscript 09_assemble.R

suppressPackageStartupMessages({
  library(data.table)
  library(arrow)
})

root <- "/path/to/research"
md <- file.path(root, "ml_meta/data")
inc_file <- file.path(root, "US_data/US/moderators/income_panel.pq")
mort_file <- file.path(root, "winter_amplification/data/monthly_exposure_matched.parquet")
lace_file <- file.path(root, "US_data/US/moderators/AC/LACE_23_County.csv")
cdc_file <- file.path(md, "raw/cdc_usdss/usdss_county_ageadj_2004_2024.csv")
z1 <- file.path(md, "raw/nhgis/nhgis0001_csv.zip")

decades <- c("1970s", "1980s", "1990s", "2000s", "2010s")
decade_of <- function(y) ifelse(y <= 1979, "1970s", paste0(floor(y / 10) * 10, "s"))
f5 <- function(x) sprintf("%05d", as.integer(x))

census <- fread(file.path(md, "intermediate/census_county_decade.csv"), colClasses = c(mort_fips = "character"))
ahrf <- fread(file.path(md, "intermediate/ahrf_county_decade.csv"), colClasses = c(mort_fips = "character"))
clim <- fread(file.path(md, "intermediate/climate_county_decade.csv"), colClasses = c(fips = "character"))
setnames(clim, "fips", "mort_fips")
land <- fread(file.path(md, "crosswalk/consistent_county_land_km2.csv"), colClasses = c(mort_fips = "character"))
xw <- fread(file.path(md, "crosswalk/crosswalk_nhgis_county.csv"),
            colClasses = c(vintage = "character", src_fips = "character", mort_fips = "character"))
fmap <- unique(xw[!is.na(mort_fips), .(src_fips, mort_fips)])
stopifnot(!anyDuplicated(fmap$src_fips))

mort_fips <- sort(unique(f5(read_parquet(mort_file, col_select = "fips")$fips)))
base <- CJ(mort_fips = mort_fips, decade = decades)
cat("base rows:", nrow(base), "(", length(mort_fips), "counties x 5 decades )\n")

# ---- population scale and urbanization --------------------------------------------------
bea <- as.data.table(read_parquet(inc_file, col_select = c("year", "fips", "pop", "pc_income")))
bea[, mort_fips := f5(fips)]
bea <- bea[year %between% c(1969, 2019)]
bea_dec <- bea[, .(pop_total = mean(pop), pc_income_real = mean(pc_income)), by = .(mort_fips, decade = decade_of(year))]

p65 <- as.data.table(read_parquet(mort_file, col_select = c("fips", "year", "pop_65plus")))
p65 <- p65[year %between% c(1969, 2019), .(p = mean(pop_65plus, na.rm = TRUE)), by = .(mort_fips = f5(fips), year)]
p65[is.nan(p), p := NA_real_]
p65_dec <- p65[, .(pop_65plus = mean(p, na.rm = TRUE), n65 = sum(!is.na(p))), by = .(mort_fips, decade = decade_of(year))]
p65_dec[n65 == 0, pop_65plus := NA_real_]
cat("65+ population: unit-decades using fewer years than available because of missing years:",
    p65_dec[, sum(n65 < fifelse(decade == "1970s", 11L, 10L))], "\n")

scale <- merge(bea_dec, p65_dec[, .(mort_fips, decade, pop_65plus)], by = c("mort_fips", "decade"), all = TRUE)
scale <- merge(scale, land[, .(mort_fips, land_km2)], by = "mort_fips", all.x = TRUE)
scale[, pop_density_log := log(pop_total / land_km2)]

# ---- LACE 2023 air conditioning (2010s column of the AC variable) -----------------------
lace <- fread(lace_file, colClasses = "character")
lace <- lace[, .(src_fips = substr(GEO_ID, 10, 14), occ = as.numeric(HSE_OCC_E), ac = as.numeric(AC_E))]
lace <- merge(lace, fmap, by = "src_fips", all.x = TRUE)
cat("LACE 2023 counties without a consistent county (CT planning regions, AK, HI, PR):",
    lace[is.na(mort_fips), .N], "| CT among them:", lace[is.na(mort_fips) & startsWith(src_fips, "09"), .N], "\n")
lace_u <- lace[!is.na(mort_fips), .(ac_lace = sum(ac) / sum(occ)), by = mort_fips][, decade := "2010s"]

# ---- CDC USDSS (adults 20+, age-adjusted %, 2004-2019) ----------------------------------
ts <- fread(cmd = paste("unzip -p", shQuote(z1), shQuote("nhgis0001_csv/nhgis0001_ts_nominal_county.csv")),
            select = c("GISJOIN", "YEAR", "AV0AA"), colClasses = "character")[-1]
w <- ts[YEAR %in% c("2010", "2015-2019"), .(src_fips = paste0(substr(GISJOIN, 2, 3), substr(GISJOIN, 5, 7)),
                                            YEAR, pop = as.numeric(AV0AA))]
w <- w[order(src_fips, YEAR)][, .SD[1], by = src_fips]   # 2010 census pop; 2015-19 if not in 2010
cdc <- fread(cdc_file, colClasses = c(fips = "character"))
cdc <- cdc[year %between% c(2004, 2019), .(src_fips = f5(fips), year, indicator, est = estimate_pct)]
cdc <- merge(cdc, fmap, by = "src_fips", all.x = TRUE)
cat("CDC rows without a consistent county (AK/HI etc.):", cdc[is.na(mort_fips), uniqueN(src_fips)], "counties\n")
cdc <- merge(cdc[!is.na(mort_fips)], w[, .(src_fips, pop)], by = "src_fips", all.x = TRUE)
stopifnot(!anyNA(cdc$pop))
cdc_u <- cdc[, .(est = if (anyNA(est)) NA_real_ else sum(est * pop) / sum(pop)), by = .(mort_fips, indicator, year)]
cdc_d <- cdc_u[, .(est = if (all(is.na(est))) NA_real_ else mean(est, na.rm = TRUE)),
               by = .(mort_fips, indicator, decade = decade_of(year))]
cdc_w <- dcast(cdc_d, mort_fips + decade ~ indicator, value.var = "est")
setnames(cdc_w, c("diagnosed_diabetes", "obesity", "physical_inactivity"),
         c("diabetes_pct", "obesity_pct", "inactivity_pct"))

# ---- merge everything -----------------------------------------------------------------------
X <- Reduce(function(a, b) merge(a, b, by = c("mort_fips", "decade"), all.x = TRUE),
            list(base, scale, census, ahrf, clim, lace_u, cdc_w))
X[decade == "2010s", ac_share := ac_lace]
X[, ac_lace := NULL]
setnames(X, "mort_fips", "fips")
X[, state_fips := substr(fips, 1, 2)]

modules <- list(
  id      = c("fips", "state_fips", "decade"),
  scale   = c("pop_total", "pop_65plus", "urban_share", "pop_density_log"),
  demo    = c("black_share", "hisp_share", "hh1_share", "hh_size", "p65_alone_share", "p65_inst_share"),
  econ    = c("pc_income_real", "mhi_real", "poverty_rate", "lowedu_share", "college_share", "unemp_rate",
              "lfpr", "emp_agmin_share", "emp_manuf_share", "emp_constr_share"),
  housing = c("owner_share", "heat_gas_share", "heat_elec_share", "heat_oil_share", "heat_wood_share",
              "pre1940_share", "crowded_share", "mobile_share", "value_real", "rent35_share",
              "noveh_share", "noplumb_share"),
  health  = c("md_per1000", "stgh_beds_per1000", "hosp_beds_per1000"),
  climate = c("tmean_summer", "tmean_winter", "tsd_summer", "tsd_winter", "trange_annual",
              "precip_annual_mm", "heatwave_days", "coldspell_days"),
  not_comparable = c("commute_min_mean", "ac_share", "emp_ag_share", "nhblack_share", "nh_beds_per1000_65",
                     "diabetes_pct", "obesity_pct", "inactivity_pct"),
  flags   = c("ahrf_shared_rate")
)
cols <- unlist(modules, use.names = FALSE)
stopifnot(all(cols %in% names(X)))
X <- X[, ..cols]
X[, decade := factor(decade, levels = decades)]
setorder(X, fips, decade)
X[, decade := as.character(decade)]
X[is.na(ahrf_shared_rate), ahrf_shared_rate := FALSE]

# ---- checks ---------------------------------------------------------------------------------
stopifnot(nrow(X) == length(mort_fips) * 5L, !anyDuplicated(X, by = c("fips", "decade")))
share_cols <- grep("_share$|_rate$|^lfpr$", cols, value = TRUE)
bad <- melt(X, id.vars = c("fips", "decade"), measure.vars = share_cols)[!is.na(value) & (value < 0 | value > 1)]
cat("share values outside [0,1]:", nrow(bad), "\n")
cat("summer warmer than winter everywhere:", X[, all(tmean_summer > tmean_winter)], "\n")

miss <- melt(X[, c("decade", cols[!cols %in% c(modules$id, "ahrf_shared_rate")]), with = FALSE],
             id.vars = "decade")[, .(n_na = sum(is.na(value))), by = .(variable, decade)]
miss_w <- dcast(miss, variable ~ decade, value.var = "n_na")
miss_w[, module := rep(names(modules), lengths(modules))[match(variable, cols)]]
setcolorder(miss_w, c("module", "variable"))
miss_w <- miss_w[order(match(variable, cols))]
cat("\nMissing cells by variable x decade (of", length(mort_fips), "counties):\n")
print(miss_w, nrows = 100)

na_units <- melt(X, id.vars = c("fips", "decade"), measure.vars = setdiff(cols, c(modules$id, "ahrf_shared_rate")))[
  is.na(value), .(n = .N, fips = if (.N <= 30) paste(fips, collapse = " ") else "(many)"), by = .(variable, decade)]
miss_w <- merge(miss_w, dcast(na_units, variable ~ decade, value.var = "fips"), by = "variable",
                all.x = TRUE, suffixes = c("", "_fips"), sort = FALSE)

dir.create(file.path(md, "diagnostics"), showWarnings = FALSE)
fwrite(miss_w, file.path(md, "diagnostics/county_decade_X_missing.csv"))
write_parquet(X, file.path(md, "county_decade_X.parquet"))
fwrite(X, file.path(md, "county_decade_X.csv"))
cat("\nsaved", file.path(md, "county_decade_X.parquet"), "with", nrow(X), "rows and", ncol(X), "columns\n")
