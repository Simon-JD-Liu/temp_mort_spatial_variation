# Census / ACS covariates by consistent county x data period, then x decade.
#
# Steps
#   1. Read each NHGIS table and build source-county COUNT columns (numerators and
#      denominators) plus medians, for every data period:
#        1970, 1980, 1990, 2000 census; 2010 census (short form); ACS 2008-12; ACS 2015-19
#   2. Map source counties to mortality consistent counties with the area-overlay
#      crosswalk of the matching boundary vintage (05b_build_crosswalk.R).
#   3. Sum counts within each consistent county BEFORE forming shares. Medians cannot be
#      summed: household-weighted (income) or owner-unit-weighted (value) mean of member
#      medians. 1970 value: sum the value distribution, then interpolate the median.
#      Any member with a missing count makes the unit value missing (no partial sums).
#   4. Dollars -> 2015 dollars with the BEA deflator in income_panel.pq (index, 2015 = 1).
#      Census income refers to the previous calendar year (1969/1979/1989/1999);
#      ACS medians are in 2012 / 2019 dollars; house values refer to the census year.
#   5. Decade value: one census per decade 1970s-2000s; 2010s = mean of the two ACS
#      periods (user decision), except 65+ institutionalized share and urban share, which
#      only exist in the 2010 census.
#
# Inputs : ml_meta/data/raw/nhgis/nhgis0001_csv.zip, nhgis0002_csv.zip (urban/rural)
#          ml_meta/data/raw/census_hist_income/county1_median_hh_income_1969_1999.csv (1969 MHI)
#          ml_meta/data/crosswalk/crosswalk_nhgis_county.csv
#          US_data/US/moderators/income_panel.pq (read-only; deflator + BEA population check)
# Outputs: ml_meta/data/intermediate/census_county_period.csv
#          ml_meta/data/intermediate/census_county_decade.csv
# Usage  : Rscript 06_census_vars.R

suppressPackageStartupMessages({
  library(data.table)
  library(arrow)
})

root <- "/path/to/research"
z1 <- file.path(root, "ml_meta/data/raw/nhgis/nhgis0001_csv.zip")
z2 <- file.path(root, "ml_meta/data/raw/nhgis/nhgis0002_csv.zip")
c1_file <- file.path(root, "ml_meta/data/raw/census_hist_income/county1_median_hh_income_1969_1999.csv")
xw_file <- file.path(root, "ml_meta/data/crosswalk/crosswalk_nhgis_county.csv")
inc_file <- file.path(root, "US_data/US/moderators/income_panel.pq")
out_dir <- file.path(root, "ml_meta/data/intermediate")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# ================================================================== helpers
zip_member <- function(zipfile, key, suffix) {
  files <- unzip(zipfile, list = TRUE)$Name
  hit <- files[grepl(key, files, fixed = TRUE) & endsWith(files, suffix)]
  if (length(hit) != 1L) stop("expected one file for ", key, suffix, ", found ", length(hit))
  hit
}

read_nhgis <- function(zipfile, key) {
  inner <- zip_member(zipfile, key, ".csv")
  x <- fread(cmd = paste("unzip -p", shQuote(zipfile), shQuote(inner)),
             colClasses = "character", encoding = "UTF-8", header = TRUE, showProgress = FALSE)
  x[-1]  # NHGIS csv_header: the first data row holds the variable descriptions
}

read_codebook <- function(zipfile, key) {
  inner <- zip_member(zipfile, key, "codebook.txt")
  lines <- readLines(unz(zipfile, inner), encoding = "latin1", warn = FALSE)
  lines <- lines[grep("^Data Dictionary", lines)[1]:length(lines)]
  m <- regmatches(lines, regexec("^\\s+([A-Z0-9]{3,8}):\\s+(.*?)\\s*$", lines))
  m <- m[lengths(m) == 3L]
  unique(data.table(code = vapply(m, `[`, "", 2), label = vapply(m, `[`, "", 3)), by = "code")
}

# codes with a given prefix whose label matches a regex; stop if none match
cols <- function(cb, prefix, pattern = ".", n = NULL) {
  hit <- cb[startsWith(code, prefix) & grepl(pattern, label, perl = TRUE), code]
  if (!length(hit)) stop("no column for ", prefix, " / ", pattern)
  if (!is.null(n) && length(hit) != n) stop(prefix, " / ", pattern, ": expected ", n, " got ", length(hit))
  hit
}

# row sum of numeric columns; NHGIS negative values (1970 suppression) -> NA; NA propagates
num <- function(d, codes) {
  m <- vapply(codes, function(cc) suppressWarnings(as.numeric(d[[cc]])), numeric(nrow(d)))
  if (is.null(dim(m))) m <- matrix(m, nrow = nrow(d))
  m[m < 0] <- NA
  rowSums(m)
}

fips_of <- function(gj) paste0(substr(gj, 2, 3), substr(gj, 5, 7))

norm_name <- function(x) {
  x <- iconv(x, from = "UTF-8", to = "ASCII//TRANSLIT")
  gsub("[^a-z]", "", tolower(x))
}

# ================================================================== crosswalk
xw <- fread(xw_file, colClasses = c(vintage = "character", src_fips = "character", mort_fips = "character"))
xw <- xw[!is.na(mort_fips), .(vintage, GISJOIN, mort_fips)]
mort_fips <- sort(unique(xw$mort_fips))
cat("consistent counties in crosswalk:", length(mort_fips), "\n")

# ================================================================== source tables
ts <- read_nhgis(z1, "ts_nominal")
cb_ts <- read_codebook(z1, "ts_nominal")[nchar(code) == 5L]  # drop ACS margin codes (6 chars, end in M)
ts_period <- c("1970" = "1970", "1980" = "1980", "1990" = "1990", "2000" = "2000",
               "2010" = "2010c", "2008-2012" = "acs2012", "2015-2019" = "acs2019")
period_vintage <- c("1970" = "1970", "1980" = "1980", "1990" = "1990", "2000" = "2000",
                    "2010c" = "2010", "acs2012" = "2012", "acs2019" = "2019")
ts[, period := ts_period[YEAR]]
stopifnot(!anyNA(ts$period))

# --- time-series counts (all periods; missing where a table is not tabulated) ---------
ts_counts <- ts[, .(
  GISJOIN, period,
  pop            = num(.SD, "AV0AA"),
  black          = num(.SD, "B18AB"),
  hisp           = num(.SD, "A35AA"),
  nhblack        = num(.SD, "AE7AB"),
  hh             = num(.SD, "AR5AA"),
  pop_in_hh      = num(.SD, "B14AA"),
  hh1            = num(.SD, "CV5AA"),
  hhsize_den     = num(.SD, cols(cb_ts, "CV5")),
  p65            = num(.SD, c("B57AP", "B57AQ", "B57AR")),
  p65_nonfam_hhr = num(.SD, "B04AD"),
  p65_inst       = num(.SD, "AH4AE"),
  pov_num        = num(.SD, "CL6AA"),
  pov_den        = num(.SD, "AX6AA"),
  edu_den        = num(.SD, cols(cb_ts, "BX3")),
  edu_low        = num(.SD, cols(cb_ts, "BX3", "Less than 5th|5th to 8th|9th to 11th", 6)),
  edu_college    = num(.SD, cols(cb_ts, "BX3", "4 years of college|5 or more years of college", 4)),
  lf             = num(.SD, "B84AA"),
  notlf          = num(.SD, "B84AF"),
  civ_lf         = num(.SD, "B84AC"),
  unemp          = num(.SD, "B84AE"),
  owner_units    = num(.SD, "B37AA"),
  occ_units      = num(.SD, c("B37AA", "B37AB")),
  commute_min    = num(.SD, "C98AA"),
  commuters      = num(.SD, "CW0AA"),
  mhi_nom        = num(.SD, "B79AA")
)]
# B79 0 / NA: treat 0 median income as missing
ts_counts[mhi_nom <= 0, mhi_nom := NA]

# --- urban / rural (extract 2) --------------------------------------------------------
ur <- read_nhgis(z2, "ts_nominal")
ur[, period := ts_period[YEAR]]
ur <- ur[, .(GISJOIN, period, urban = num(.SD, "D15AA"), urban_den = num(.SD, c("D15AA", "D15AB")))]

# --- per-census source tables -> standard count columns -------------------------------
src_1970 <- function() {
  a <- read_nhgis(z1, "ds95_1970"); ca <- read_codebook(z1, "ds95_1970")
  b <- read_nhgis(z1, "ds97_1970"); cb <- read_codebook(z1, "ds97_1970")
  c <- read_nhgis(z1, "ds99_1970"); cc <- read_codebook(z1, "ds99_1970")
  A <- a[, .(GISJOIN,
    room_den = num(.SD, cols(ca, "CFR")), room_crowded = num(.SD, cols(ca, "CFR", "^1\\.01|^1\\.51|^2\\.01", 3)),
    plumb_den = num(.SD, cols(ca, "CHL")), plumb_lack = num(.SD, cols(ca, "CHL", "^Lacking", 2)))]
  for (k in sprintf("CG7%03d", 1:11)) A[[paste0("v", k)]] <- num(a, k)   # value distribution
  B <- b[, .(GISJOIN,
    yb_den = num(.SD, cols(cb, "CZ2")), yb_pre1940 = num(.SD, cols(cb, "CZ2", "1939 or earlier", 1)),
    units_den = num(.SD, cols(cb, "C0K")), units_mobile = num(.SD, cols(cb, "C0K", "Mobile home", 1)),
    veh_den = num(.SD, cols(cb, "CRZ")), veh_none = num(.SD, cols(cb, "CRZ", "^None$", 1)),
    ac_den = num(.SD, cols(cb, "CSE")), ac_none = num(.SD, cols(cb, "CSE", "No air", 1)),
    fuel_den = num(.SD, cols(cb, "CTT")), fuel_gas = num(.SD, cols(cb, "CTT", "^Utility gas$", 1)),
    fuel_elec = num(.SD, cols(cb, "CTT", "^Electricity$", 1)),
    fuel_oil = num(.SD, cols(cb, "CTT", "^Fuel, oil, kerosene", 1)), fuel_wood = num(.SD, cols(cb, "CTT", "^Wood$", 1)),
    rent_den = num(.SD, cols(cb, "CO7", "percent", 48)),
    rent_35 = num(.SD, cols(cb, "CO7", "35 percent or more", 8)))]
  ind <- sprintf("C3B%03d", 1:41)
  C <- c[, .(GISJOIN,
    emp_den = num(.SD, ind), emp_ag = num(.SD, "C3B001"), emp_agmin = num(.SD, c("C3B001", "C3B002")),
    emp_constr = num(.SD, "C3B003"), emp_manuf = num(.SD, sprintf("C3B%03d", 4:15)))]
  stopifnot(grepl("^Agriculture", cc[code == "C3B001", label]), cc[code == "C3B002", label] == "Mining",
            grepl("^Furniture", cc[code == "C3B004", label]), grepl("^Other nondurable", cc[code == "C3B015", label]))
  Reduce(function(x, y) merge(x, y, by = "GISJOIN", all = TRUE), list(A, B, C))
}

src_1980 <- function() {
  a <- read_nhgis(z1, "ds104_1980"); ca <- read_codebook(z1, "ds104_1980")
  b <- read_nhgis(z1, "ds107_1980"); cb <- read_codebook(z1, "ds107_1980")
  A <- a[, .(GISJOIN,
    room_den = num(.SD, cols(ca, "C8G")), room_crowded = num(.SD, cols(ca, "C8G", "^1\\.01|^1\\.51", 2)),
    plumb_den = num(.SD, cols(ca, "C8R")), plumb_lack = num(.SD, cols(ca, "C8R", "^Lacking", 1)),
    value_nom = num(.SD, "C8J001"))]
  B <- b[, .(GISJOIN,
    emp_den = num(.SD, cols(cb, "DIA")), emp_agmin = num(.SD, "DIA001"), emp_constr = num(.SD, "DIA002"),
    emp_manuf = num(.SD, c("DIA003", "DIA004")),
    units_den = num(.SD, cols(cb, "DEG")), units_mobile = num(.SD, cols(cb, "DEG", "Mobile home", 1)),
    yb_den = num(.SD, cols(cb, "DEQ")), yb_pre1940 = num(.SD, cols(cb, "DEQ", "1939 or earlier", 1)),
    fuel_den = num(.SD, cols(cb, "DEW")), fuel_gas = num(.SD, cols(cb, "DEW", "^Utility gas$", 1)),
    fuel_elec = num(.SD, cols(cb, "DEW", "^Electricity$", 1)),
    fuel_oil = num(.SD, cols(cb, "DEW", "^Fuel oil, kerosene", 1)), fuel_wood = num(.SD, cols(cb, "DEW", "^Wood$", 1)),
    ac_den = num(.SD, cols(cb, "DFC")), ac_none = num(.SD, cols(cb, "DFC", "^None$", 1)),
    veh_none = num(.SD, "DFD001"),
    rent_den = num(.SD, cols(cb, "DFQ", "percent", 20)), rent_35 = num(.SD, cols(cb, "DFQ", "35 percent or more", 5)))]
  stopifnot(grepl("mining", cb[code == "DIA001", label]), grepl("^Construction", cb[code == "DIA002", label]))
  merge(A, B, by = "GISJOIN", all = TRUE)
}

src_1990 <- function() {
  a <- read_nhgis(z1, "ds120_1990"); ca <- read_codebook(z1, "ds120_1990")
  b <- read_nhgis(z1, "ds123_1990"); cb <- read_codebook(z1, "ds123_1990")
  A <- a[, .(GISJOIN,
    room_den = num(.SD, cols(ca, "ESP")), room_crowded = num(.SD, cols(ca, "ESP", "^1\\.01|^1\\.51|^2\\.01", 3)),
    value_nom = num(.SD, "EST001"))]
  B <- b[, .(GISJOIN,
    emp_den = num(.SD, cols(cb, "E4P")), emp_ag = num(.SD, "E4P001"), emp_agmin = num(.SD, c("E4P001", "E4P002")),
    emp_constr = num(.SD, "E4P003"), emp_manuf = num(.SD, c("E4P004", "E4P005")),
    units_den = num(.SD, cols(cb, "EX2")), units_mobile = num(.SD, cols(cb, "EX2", "Mobile home", 1)),
    yb_den = num(.SD, cols(cb, "EX7")), yb_pre1940 = num(.SD, cols(cb, "EX7", "1939 or earlier", 1)),
    fuel_den = num(.SD, cols(cb, "EYE")), fuel_gas = num(.SD, cols(cb, "EYE", "^Utility gas$", 1)),
    fuel_elec = num(.SD, cols(cb, "EYE", "^Electricity$", 1)),
    fuel_oil = num(.SD, cols(cb, "EYE", "^Fuel oil, kerosene", 1)), fuel_wood = num(.SD, cols(cb, "EYE", "^Wood$", 1)),
    veh_den = num(.SD, cols(cb, "EYL")), veh_none = num(.SD, cols(cb, "EYL", ">> None$", 2)),
    rent_den = num(.SD, cols(cb, "EY2", "percent", 25)), rent_35 = num(.SD, cols(cb, "EY2", "35 percent or more", 5)),
    plumb_den = num(.SD, cols(cb, "EZL")), plumb_lack = num(.SD, cols(cb, "EZL", "^Lacking", 1)))]
  stopifnot(grepl("^Agriculture", cb[code == "E4P001", label]), grepl("^Mining", cb[code == "E4P002", label]))
  merge(A, B, by = "GISJOIN", all = TRUE)
}

src_2000 <- function() {
  b <- read_nhgis(z1, "ds151_2000"); cb <- read_codebook(z1, "ds151_2000")
  b[, .(GISJOIN,
    emp_den = num(.SD, cols(cb, "GMH")),
    emp_agmin = num(.SD, cols(cb, "GMH", ">> Agriculture, forestry, fishing and hunting, and mining$", 2)),
    emp_ag = num(.SD, cols(cb, "GMU", ">> Agriculture, forestry, fishing and hunting$", 2)),
    emp_constr = num(.SD, cols(cb, "GMH", ">> Construction$", 2)),
    emp_manuf = num(.SD, cols(cb, "GMH", ">> Manufacturing$", 2)),
    room_den = num(.SD, cols(cb, "F90")), room_crowded = num(.SD, cols(cb, "F90", ">> (1\\.01|1\\.51|2\\.01)", 6)),
    units_den = num(.SD, cols(cb, "GAF")), units_mobile = num(.SD, cols(cb, "GAF", "^Mobile home$", 1)),
    yb_den = num(.SD, cols(cb, "GAJ")), yb_pre1940 = num(.SD, cols(cb, "GAJ", "1939 or earlier", 1)),
    fuel_den = num(.SD, cols(cb, "GAR")), fuel_gas = num(.SD, cols(cb, "GAR", "^Utility gas$", 1)),
    fuel_elec = num(.SD, cols(cb, "GAR", "^Electricity$", 1)),
    fuel_oil = num(.SD, cols(cb, "GAR", "^Fuel oil, kerosene", 1)), fuel_wood = num(.SD, cols(cb, "GAR", "^Wood$", 1)),
    veh_den = num(.SD, cols(cb, "GAW")), veh_none = num(.SD, cols(cb, "GAW", ">> No vehicle", 2)),
    plumb_den = num(.SD, cols(cb, "GA1")), plumb_lack = num(.SD, cols(cb, "GA1", "^Lacking", 1)),
    rent_den = num(.SD, cols(cb, "GBW", "percent", 9)),
    rent_35 = num(.SD, cols(cb, "GBW", "^(35\\.0 to 39\\.9|40\\.0 to 49\\.9|50\\.0 percent or more)", 3)),
    value_nom = num(.SD, "GB7001"))]
}

src_acs <- function(key) {
  b <- read_nhgis(z1, key); cb <- read_codebook(z1, key)
  pre <- function(src) {  # NHGIS table prefix (estimates) for an ACS source table
    zl <- trimws(readLines(unz(z1, zip_member(z1, key, "codebook.txt")), encoding = "latin1", warn = FALSE))
    i <- grep(paste0("^Source code:\\s+", src, "$"), zl)[1]
    stopifnot(!is.na(i), grepl("^NHGIS code:", zl[i + 1]))
    paste0(sub("^NHGIS code:\\s+", "", zl[i + 1]), "E")
  }
  p <- vapply(c("B09020", "B19013", "C24030", "B25014", "B25024", "B25034", "B25040",
                "B25044", "B25047", "B25070", "B25077"), pre, "")
  tot <- function(tb) paste0(p[[tb]], "001")
  b[, .(GISJOIN,
    p65_acs = num(.SD, tot("B09020")),
    p65_nonfam_hhr_acs = num(.SD, cols(cb, p[["B09020"]], "^In households: In nonfamily households: Householder$", 1)),
    emp_den = num(.SD, tot("C24030")),
    emp_agmin = num(.SD, cols(cb, p[["C24030"]], "^(Male|Female): Agriculture, forestry, fishing and hunting, and mining$", 2)),
    emp_ag = num(.SD, cols(cb, p[["C24030"]], "and mining: Agriculture, forestry, fishing and hunting$", 2)),
    emp_constr = num(.SD, cols(cb, p[["C24030"]], "^(Male|Female): Construction$", 2)),
    emp_manuf = num(.SD, cols(cb, p[["C24030"]], "^(Male|Female): Manufacturing$", 2)),
    room_den = num(.SD, tot("B25014")),
    room_crowded = num(.SD, cols(cb, p[["B25014"]], ": (1\\.01|1\\.51|2\\.01)", 6)),
    units_den = num(.SD, tot("B25024")), units_mobile = num(.SD, cols(cb, p[["B25024"]], "^Mobile home$", 1)),
    yb_den = num(.SD, tot("B25034")), yb_pre1940 = num(.SD, cols(cb, p[["B25034"]], "1939 or earlier", 1)),
    fuel_den = num(.SD, tot("B25040")), fuel_gas = num(.SD, cols(cb, p[["B25040"]], "^Utility gas$", 1)),
    fuel_elec = num(.SD, cols(cb, p[["B25040"]], "^Electricity$", 1)),
    fuel_oil = num(.SD, cols(cb, p[["B25040"]], "^Fuel oil, kerosene", 1)),
    fuel_wood = num(.SD, cols(cb, p[["B25040"]], "^Wood$", 1)),
    veh_den = num(.SD, tot("B25044")), veh_none = num(.SD, cols(cb, p[["B25044"]], ": No vehicle available$", 2)),
    plumb_den = num(.SD, tot("B25047")), plumb_lack = num(.SD, cols(cb, p[["B25047"]], "^Lacking", 1)),
    rent_den = num(.SD, tot("B25070")) - num(.SD, cols(cb, p[["B25070"]], "^Not computed$", 1)),
    rent_35 = num(.SD, cols(cb, p[["B25070"]], "^(35\\.0 to 39\\.9|40\\.0 to 49\\.9|50\\.0 percent or more)", 3)),
    value_nom = num(.SD, tot("B25077")))]
}

src <- rbindlist(list(
  cbind(period = "1970", src_1970()), cbind(period = "1980", src_1980()),
  cbind(period = "1990", src_1990()), cbind(period = "2000", src_2000()),
  cbind(period = "acs2012", src_acs("ds191_20125")), cbind(period = "acs2019", src_acs("ds244_20195"))
), use.names = TRUE, fill = TRUE)
src[value_nom <= 0, value_nom := NA]

# --- 1969 median household income from Census table C1 (names, no FIPS) ---------------
c1 <- fread(c1_file, header = FALSE, colClasses = "character", fill = TRUE)
c1 <- c1[grepl(", [A-Z]{2}$", V1)]
to_num <- function(x) suppressWarnings(as.numeric(gsub(",", "", x)))
c1 <- c1[, .(name = sub(", [A-Z]{2}$", "", V1), st = sub(".*, ", "", V1),
             mhi1999 = to_num(V2), mhi1989 = to_num(V3), mhi1979 = to_num(V4), mhi1969 = to_num(V5))]
st_tab <- data.table(st = c(state.abb, "DC"), STATE = c(state.name, "District of Columbia"))
c1 <- merge(c1, st_tab, by = "st")
c1[, key := paste(norm_name(STATE), norm_name(name))]
stopifnot(!anyDuplicated(c1$key))

match_c1 <- function(per) {
  d <- ts[period == per, .(GISJOIN, key = paste(norm_name(STATE), norm_name(COUNTY)))]
  merge(d, c1, by = "key", all.x = TRUE)
}
cat("\nC1 name match, validated against NHGIS medians of the same income year:\n")
for (pp in c("1980", "1990", "2000")) {
  m <- match_c1(pp)
  yr <- c("1980" = "mhi1979", "1990" = "mhi1989", "2000" = "mhi1999")[[pp]]
  m <- merge(m, ts_counts[period == pp, .(GISJOIN, mhi_nom)], by = "GISJOIN")
  m <- m[substr(GISJOIN, 2, 3) %in% sprintf("%02d", setdiff(1:56, c(2, 15)))]
  cat(sprintf("  %s: %d NHGIS counties, %d matched by name, identical value %d, corr %.4f\n",
              pp, nrow(m), sum(!is.na(m[[yr]])), sum(m[[yr]] == m$mhi_nom, na.rm = TRUE),
              cor(m[[yr]], m$mhi_nom, use = "complete.obs")))
}
c1_1970 <- match_c1("1970")[substr(GISJOIN, 2, 3) %in% sprintf("%02d", setdiff(1:56, c(2, 15)))]
cat("  1970: CONUS NHGIS counties", nrow(c1_1970), "| with a 1969 C1 value:", sum(!is.na(c1_1970$mhi1969)), "\n")
print(c1_1970[is.na(mhi1969), .(GISJOIN, key)])
ts_counts[c1_1970[, .(GISJOIN, period = "1970", m = mhi1969)], mhi_nom := i.m, on = .(GISJOIN, period)]
# C1's 1999 column is row-shifted in places (see the 2000 line above), while 1979 and 1989
# match NHGIS exactly. Check that the 1969 column is aligned: it should track BEA 1969
# per-capita income about as closely as 1979 does.
bea69 <- as.data.table(read_parquet(inc_file, col_select = c("year", "fips", "pc_income")))[year %in% c(1969, 1979)]
bea69[, fips := sprintf("%05d", as.integer(fips))]
for (yy in c(1969, 1979)) {
  src_col <- if (yy == 1969) "mhi1969" else "mhi1979"
  m <- merge(match_c1(if (yy == 1969) "1970" else "1980")[, .(fips = fips_of(GISJOIN), v = get(src_col))],
             bea69[year == yy, .(fips, pc_income)], by = "fips")
  cat(sprintf("  C1 %d vs BEA %d per-capita income (directly matched counties): n %d, log-corr %.3f\n",
              yy, yy, m[!is.na(v), .N], m[!is.na(v), cor(log(v), log(pc_income))]))
}

# ================================================================== to consistent counties
all_src <- merge(ts_counts, src, by = c("GISJOIN", "period"), all = TRUE)
all_src <- merge(all_src, ur, by = c("GISJOIN", "period"), all = TRUE)
all_src[, vintage := period_vintage[period]]
all_src <- all_src[!substr(GISJOIN, 2, 3) %in% c("02", "15", "72")]
n0 <- nrow(all_src)
all_src <- merge(all_src, xw, by = c("vintage", "GISJOIN"), all.x = TRUE)
cat("\nsource rows:", n0, "| without crosswalk match:", all_src[is.na(mort_fips), .N], "\n")
if (all_src[is.na(mort_fips), .N] > 0) print(all_src[is.na(mort_fips), .(period, GISJOIN)])
all_src <- all_src[!is.na(mort_fips)]

# weights for medians must exist where the median exists
all_src[, w_mhi := hh]
all_src[, w_value := owner_units]
all_src[, pop_w := pop]

count_cols <- setdiff(names(all_src), c("vintage", "GISJOIN", "period", "mort_fips", "mhi_nom", "value_nom",
                                        "w_mhi", "w_value", "pop_w"))
# sum of member counts; a member with a missing (suppressed) count may be skipped only if
# it holds < 1% of the unit's population (e.g. Yellowstone NP, ~60 people, inside 30031)
usum <- function(x, p) {
  miss <- is.na(x)
  if (!any(miss)) return(sum(x))
  if (all(miss) || anyNA(p) || sum(p[miss]) >= 0.01 * sum(p)) return(NA_real_)
  sum(x[!miss])
}
# weighted mean of member medians; members without a median may be skipped only if the
# members with a median hold >= 99% of the weight (e.g. Yellowstone NP inside 30031)
wmean <- function(x, w) {
  ok <- !is.na(x)
  if (anyNA(w) || !any(ok) || sum(w) <= 0 || sum(w[ok]) < 0.99 * sum(w)) return(NA_real_)
  sum(x[ok] * w[ok]) / sum(w[ok])
}
unit <- all_src[, c(lapply(.SD, usum, p = pop_w),
                    list(mhi_nom = wmean(mhi_nom, w_mhi), value_nom = wmean(value_nom, w_value),
                         n_members = .N)),
                by = .(mort_fips, period), .SDcols = count_cols]

# 1970 median value from the summed distribution (linear interpolation, Census style)
interp_median <- function(counts, lower, upper) {
  if (anyNA(counts) || sum(counts) <= 0) return(NA_real_)
  cum <- cumsum(counts) / sum(counts)
  k <- which(cum >= 0.5)[1]
  if (is.infinite(upper[k])) return(NA_real_)  # median in the open top bracket
  prev <- if (k == 1) 0 else cum[k - 1]
  lower[k] + (0.5 - prev) / (cum[k] - prev) * (upper[k] - lower[k])
}
lo <- c(0, 5000, 7500, 10000, 12500, 15000, 17500, 20000, 25000, 35000, 50000)
hi <- c(lo[-1], Inf)
vcols <- sprintf("vCG7%03d", 1:11)
unit[period == "1970", value_nom := apply(.SD, 1, interp_median, lower = lo, upper = hi), .SDcols = vcols]
full_dist <- unit[period == "1970", complete.cases(.SD), .SDcols = vcols]
cat("1970 median value: units with complete distribution", sum(full_dist),
    "| interpolated", unit[period == "1970", sum(!is.na(value_nom))],
    "| median in open top bracket ($50k+):", sum(full_dist & unit[period == "1970", is.na(value_nom)]), "\n")

# ================================================================== deflate to 2015 dollars
idx <- as.data.table(read_parquet(inc_file, col_select = c("year", "index")))[, .(index = index[1]), by = year]
ix <- function(y) idx[year == y, index]
inc_year <- c("1970" = 1969, "1980" = 1979, "1990" = 1989, "2000" = 1999, "acs2012" = 2012, "acs2019" = 2019)
val_year <- c("1970" = 1970, "1980" = 1980, "1990" = 1990, "2000" = 2000, "acs2012" = 2012, "acs2019" = 2019)
unit[, mhi_real := NA_real_]
unit[, value_real := NA_real_]
for (pp in names(inc_year)) {
  unit[period == pp, mhi_real := mhi_nom / ix(inc_year[[pp]])]
  unit[period == pp, value_real := value_nom / ix(val_year[[pp]])]
}

# ================================================================== derived variables
r <- function(a, b) fifelse(b > 0, a / b, NA_real_)
unit[, `:=`(
  pop_census          = pop,
  black_share         = r(black, pop),
  hisp_share          = r(hisp, pop),
  nhblack_share       = r(nhblack, pop),
  hh1_share           = r(hh1, hhsize_den),
  hh_size             = r(pop_in_hh, hh),
  p65_alone_share     = fifelse(period %in% c("acs2012", "acs2019"), r(p65_nonfam_hhr_acs, p65_acs),
                                r(p65_nonfam_hhr, p65)),
  p65_inst_share      = r(p65_inst, p65),
  urban_share         = r(urban, urban_den),
  poverty_rate        = r(pov_num, pov_den),
  lowedu_share        = r(edu_low, edu_den),
  college_share       = r(edu_college, edu_den),
  unemp_rate          = r(unemp, civ_lf),
  lfpr                = r(lf, lf + notlf),
  emp_agmin_share     = r(emp_agmin, emp_den),
  emp_manuf_share     = r(emp_manuf, emp_den),
  emp_constr_share    = r(emp_constr, emp_den),
  emp_ag_share        = r(emp_ag, emp_den),
  owner_share         = r(owner_units, occ_units),
  heat_gas_share      = r(fuel_gas, fuel_den),
  heat_elec_share     = r(fuel_elec, fuel_den),
  heat_oil_share      = r(fuel_oil, fuel_den),
  heat_wood_share     = r(fuel_wood, fuel_den),
  pre1940_share       = r(yb_pre1940, yb_den),
  crowded_share       = r(room_crowded, room_den),
  mobile_share        = r(units_mobile, units_den),
  rent35_share        = r(rent_35, rent_den),
  noveh_share         = fifelse(period == "1980", r(veh_none, occ_units), r(veh_none, veh_den)),
  noplumb_share       = r(plumb_lack, plumb_den),
  ac_share            = 1 - r(ac_none, ac_den),
  commute_min_mean    = r(commute_min, commuters)
)]
# 1970 Hispanic origin comes from a sample; tiny counties can exceed their 100% count
cat("\nHispanic share > 1 set to NA:\n")
print(unit[hisp_share > 1, .(mort_fips, period, pop, hisp, hisp_share)])
unit[hisp_share > 1, hisp_share := NA_real_]
vars <- c("black_share", "hisp_share", "hh1_share", "hh_size", "p65_alone_share", "p65_inst_share",
          "urban_share", "mhi_real", "poverty_rate", "lowedu_share", "college_share", "unemp_rate", "lfpr",
          "emp_agmin_share", "emp_manuf_share", "emp_constr_share", "owner_share", "heat_gas_share",
          "heat_elec_share", "heat_oil_share", "heat_wood_share", "pre1940_share", "crowded_share",
          "mobile_share", "value_real", "rent35_share", "noveh_share", "noplumb_share",
          "commute_min_mean", "ac_share", "emp_ag_share", "nhblack_share")
period_out <- unit[, c("mort_fips", "period", "n_members", "pop_census", "hh", vars), with = FALSE]
setorder(period_out, mort_fips, period)

# ---- checks ------------------------------------------------------------------------------
cat("\nShares outside [0,1]:\n")
share_vars <- grep("_share$|_rate$|^lfpr$", vars, value = TRUE)
print(melt(period_out, id.vars = c("mort_fips", "period"), measure.vars = share_vars)[
  !is.na(value) & (value < 0 | value > 1), .N, by = .(period, variable)])

cat("\nCensus population vs BEA population (ratio by unit):\n")
bea <- as.data.table(read_parquet(inc_file, col_select = c("year", "fips", "pop")))
bea[, mort_fips := sprintf("%05d", as.integer(fips))]
bea_year <- list("1970" = 1970, "1980" = 1980, "1990" = 1990, "2000" = 2000, "2010c" = 2010,
                 "acs2012" = 2008:2012, "acs2019" = 2015:2019)
pc <- rbindlist(lapply(names(bea_year), function(pp)
  merge(period_out[period == pp, .(mort_fips, period, pop_census)],
        bea[year %in% bea_year[[pp]], .(bea_pop = mean(pop)), by = mort_fips], by = "mort_fips")))
pc[, ratio := pop_census / bea_pop]
print(pc[, .(n = .N, n_na = sum(is.na(ratio)), p01 = round(quantile(ratio, .01, na.rm = TRUE), 3),
             median = round(median(ratio, na.rm = TRUE), 3), p99 = round(quantile(ratio, .99, na.rm = TRUE), 3),
             n_off10pct = sum(abs(ratio - 1) > .10, na.rm = TRUE)), by = period])
print(pc[abs(ratio - 1) > .10][order(period, mort_fips)], nrows = 60)

cat("\nPopulation-weighted national means by period:\n")
print(period_out[, lapply(.SD, function(x) round(weighted.mean(x, pop_census, na.rm = TRUE), 3)),
                 by = period, .SDcols = setdiff(vars, c("mhi_real", "value_real"))])
print(period_out[, .(mhi_real_median = round(median(mhi_real, na.rm = TRUE)),
                     value_real_median = round(median(value_real, na.rm = TRUE))), by = period])

fwrite(period_out, file.path(out_dir, "census_county_period.csv"))

# ================================================================== decade values
census_only_2010 <- c("p65_inst_share", "urban_share")
dec_map <- c("1970" = "1970s", "1980" = "1980s", "1990" = "1990s", "2000" = "2000s")
d1 <- period_out[period %in% names(dec_map)][, decade := dec_map[period]]
acs <- period_out[period %in% c("acs2012", "acs2019")]
d2 <- acs[, lapply(.SD, function(x) if (all(is.na(x))) NA_real_ else mean(x, na.rm = TRUE)),
          by = mort_fips, .SDcols = setdiff(vars, census_only_2010)]
d2 <- merge(d2, period_out[period == "2010c", c("mort_fips", census_only_2010), with = FALSE],
            by = "mort_fips", all = TRUE)
d2[, decade := "2010s"]
dec <- rbindlist(list(d1[, c("mort_fips", "decade", vars), with = FALSE],
                      d2[, c("mort_fips", "decade", vars), with = FALSE]), use.names = TRUE)
dec <- merge(CJ(mort_fips = mort_fips, decade = c("1970s", "1980s", "1990s", "2000s", "2010s")),
             dec, by = c("mort_fips", "decade"), all.x = TRUE)
stopifnot(!anyDuplicated(dec, by = c("mort_fips", "decade")))
cat("\nMissing values by decade (count of NA among", length(mort_fips), "units):\n")
print(dec[, lapply(.SD, function(x) sum(is.na(x))), by = decade, .SDcols = vars])
fwrite(dec, file.path(out_dir, "census_county_decade.csv"))
cat("saved", file.path(out_dir, "census_county_decade.csv"), "\n")
