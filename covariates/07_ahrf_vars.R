# Health resources (ARF / AHRF) by consistent county x decade.
#
# Variables (per 1,000 population; nursing beds per 1,000 aged 65+)
#   md_per1000           total active non-federal MDs (F08857)
#   hosp_beds_per1000    hospital beds, all hospitals (F08921)
#   stgh_beds_per1000    short-term general hospital beds (F08922)
#   nh_beds_per1000_65   nursing-home beds; source definition changes over time (kept for
#                        the trailing "not comparable" block): 1971-78 nursing + personal care
#                        homes (F04359); 1980/82 nursing homes (F09782); 1986 incl. board & care
#                        (F11047); 1991 excl. board & care (F12142); 1994+ CMS-certified SNF + NF
#                        beds (F13212 + F13216)
#
# Release used for each data year (one release per period, documented layouts):
#   1970-1999 ARF Feb 2000 | 2000-2009 ARF Feb 2009, else ARF 2011-12 | 2010-2019 AHRF 2019-20
# ARF 2000 uses "modified FIPS": most Virginia independent cities are folded into their
# original counties, Norfolk + Portsmouth are one record (51129), Park MT includes
# Yellowstone NP, and Baltimore / St. Louis / Carson cities carry recoded county numbers.
# Each ARF record is mapped to the real counties it covers, then to consistent counties.
# When one ARF record spans several consistent counties, the counts and populations of the
# whole group are pooled and the group rate is given to each member (flag shared_rate).
#
# Denominators: BEA population (income_panel.pq) and 65+ population from the mortality
# panel, both already on consistent counties; summed over the group when pooled.
# Decade value = mean of the annual rates available in that decade.
#
# Output: ml_meta/data/intermediate/ahrf_county_year.csv, ahrf_county_decade.csv
# Usage : Rscript 07_ahrf_vars.R

suppressPackageStartupMessages({
  library(data.table)
  library(arrow)
})

root <- "/path/to/research"
arf <- file.path(root, "ml_meta/data/raw/arf_nara")
xw_file <- file.path(root, "ml_meta/data/crosswalk/crosswalk_nhgis_county.csv")
inc_file <- file.path(root, "US_data/US/moderators/income_panel.pq")
mort_file <- file.path(root, "winter_amplification/data/monthly_exposure_matched.parquet")
out_dir <- file.path(root, "ml_meta/data/intermediate")

fields <- c(F08857 = "md", F08921 = "hosp_beds", F08922 = "stgh_beds", F04359 = "nh", F09782 = "nh",
            F11047 = "nh", F12142 = "nh", F13212 = "nh_snf", F13216 = "nh_nf")
yy <- function(s) { y <- as.integer(s); ifelse(y >= 40, 1900L + y, 2000L + y) }

# ================================================================== layouts
layout_arf2000 <- function() {
  l <- readLines(file.path(arf, "arf_2000_feb/ARF0200.TXT"), encoding = "latin1", warn = FALSE)
  m <- regmatches(l, regexec("^\\s*(F\\d{5})-(\\d\\d)\\s*\\|\\s*(\\d{5})-(\\d{5})", l))
  m <- do.call(rbind, m[lengths(m) == 5L])
  data.table(field = m[, 2], year = yy(m[, 3]), start = as.integer(m[, 4]), end = as.integer(m[, 5]))
}
layout_arf2009 <- function() {
  txt <- system2("pdftotext", c("-layout", shQuote(file.path(arf, "arf_2009_feb/ARF_2009_Tech_Doc_v2.pdf")), "-"),
                 stdout = TRUE)
  m <- regmatches(txt, regexec("^\\s*(F\\d{5})-(\\d\\d)\\s+(\\d{5})-(\\d{5})", txt))
  m <- do.call(rbind, m[lengths(m) == 5L])
  data.table(field = m[, 2], year = yy(m[, 3]), start = as.integer(m[, 4]), end = as.integer(m[, 5]))
}
layout_sas <- function(lines) {
  m <- regmatches(lines, regexec("@(\\d{5})\\s+f(\\d{5})(\\d\\d)\\s+\\$?\\s*(\\d+)\\.", lines))
  m <- do.call(rbind, m[lengths(m) == 5L])
  s <- as.integer(m[, 2])
  data.table(field = paste0("F", m[, 3]), year = yy(m[, 4]), start = s, end = s + as.integer(m[, 5]) - 1L)
}
records_zip <- function(zp) {
  inner <- unzip(zp, list = TRUE)$Name[1]
  l <- iconv(readLines(unz(zp, inner), warn = FALSE), from = "latin1", to = "UTF-8")
  l[grepl("[^[:space:]]", l)]
}

releases <- list(
  arf2000 = list(layout = layout_arf2000(),
                 recs = { l <- iconv(readLines(file.path(arf, "arf_2000_feb/ARF0200.DAT.txt"), warn = FALSE),
                                     from = "latin1", to = "UTF-8")
                          l[grepl("[^[:space:]]", l)] }),
  arf2009 = list(layout = layout_arf2009(), recs = records_zip(file.path(arf, "arf_2009_feb/arf2009_v2.asc.zip"))),
  arf2011 = list(layout = layout_sas(readLines(file.path(arf, "arf_2011_2012/arf2011.sas.txt"), warn = FALSE)),
                 recs = records_zip(file.path(arf, "arf_2011_2012/arf2011.asc.zip"))),
  ahrf2019 = list(layout = layout_sas(readLines(unz(file.path(arf, "ahrf_2019_2020/ARF_19-20C_EDOC.zip"),
                                                    "AHRF2019-2020.sas.txt"), warn = FALSE)),
                  recs = records_zip(file.path(arf, "ahrf_2019_2020/AHRF2020.asc.zip")))
)

extract <- function(rel) {
  r <- releases[[rel]]
  lay <- r$layout[field %in% names(fields)]
  fips <- substr(r$recs, 2, 6)
  rbindlist(lapply(seq_len(nrow(lay)), function(i) {
    v <- suppressWarnings(as.numeric(trimws(substr(r$recs, lay$start[i], lay$end[i]))))
    data.table(release = rel, arf_fips = fips, field = lay$field[i], year = lay$year[i], value = v)
  }))
}
long <- rbindlist(lapply(names(releases), extract))
long[, var := fields[field]]

# one release per data year (releases agree exactly on overlapping years; see check below):
# <= 2009: ARF 2000 > ARF 2009 > ARF 2011-12 > AHRF 2019-20;  >= 2010: AHRF 2019-20 > ARF 2011-12
prio <- function(rel, year) ifelse(year <= 2009,
  match(rel, c("arf2000", "arf2009", "arf2011", "ahrf2019")),
  match(rel, c("ahrf2019", "arf2011", "arf2009", "arf2000")))
avail <- unique(long[!is.na(value), .(release, field, year)])
avail[, p := prio(release, year)]
best_rel <- avail[, .(release = release[which.min(p)]), by = .(field, year)]
long[, keep := FALSE]
long[best_rel, on = .(release, field, year), keep := year >= 1969 & year <= 2019]
# 1991 nursing homes: use the definition excluding board & care (F12142), drop F11047-91
long[field == "F11047" & year == 1991, keep := FALSE]

cat("Cross-release agreement on overlapping years (national totals of CONUS records):\n")
conus <- function(f) !substr(f, 1, 2) %in% c("02", "15", "72")
ov <- long[conus(arf_fips) & var %in% c("md", "hosp_beds", "stgh_beds"),
           .(total = sum(value, na.rm = TRUE)), by = .(var, year, release)]
print(dcast(ov[, if (.N > 1) .SD, by = .(var, year)], var + year ~ release, value.var = "total"))

sel <- long[keep == TRUE & conus(arf_fips)]
sel[var %in% c("nh_snf", "nh_nf"), var := "nh"]   # SNF + NF summed below
sel <- sel[, .(value = if (all(is.na(value))) NA_real_ else sum(value, na.rm = TRUE)),
           by = .(release, arf_fips, var, year)]
# placeholder records of defunct units (e.g. Clifton Forge 51560 in AHRF 2019-20, all ".")
dead <- sel[, .(all_na = all(is.na(value))), by = .(release, arf_fips)][all_na == TRUE]
cat("\nPlaceholder records with no data in a release (dropped):\n")
print(dead)
sel <- sel[!dead, on = .(release, arf_fips)]
cat("\nYears used per variable:\n")
print(sel[, .(years = paste(sort(unique(year)), collapse = " ")), by = var])

# Virginia cities broken out in 1984: make sure they are not zero-filled in early years
va5 <- c("51510", "51550", "51650", "51700", "51810")
zf <- sel[release == "arf2000" & arf_fips %in% va5 & year <= 1984 & value == 0]
cat("\nZero-filled values for VA cities broken out in 1984:", nrow(zf), "\n")
if (nrow(zf)) print(zf)

# ================================================================== ARF record -> real counties
arf2000_members <- rbindlist(list(
  data.table(arf_fips = c("24007", "29191", "32025"), real = c("24510", "29510", "32510")),
  data.table(arf_fips = "51129", real = c("51710", "51740")),
  data.table(arf_fips = "51123", real = "51800"),
  data.table(arf_fips = "30067", real = c("30067", "30113")),
  data.table(arf_fips = c("51019", "51191", "51163", "51163", "51003", "51005", "51005", "51041", "51143",
                          "51081", "51059", "51059", "51175", "51177", "51077", "51165", "51149", "51031",
                          "51153", "51153", "51089", "51195", "51053", "51199", "51121", "51087", "51161",
                          "51161", "51083", "51015", "51015", "51095", "51069"),
             real = c("51515", "51520", "51530", "51678", "51540", "51560", "51580", "51570", "51590",
                      "51595", "51600", "51610", "51620", "51630", "51640", "51660", "51670", "51680",
                      "51683", "51685", "51690", "51720", "51730", "51735", "51750", "51760", "51770",
                      "51775", "51780", "51790", "51820", "51830", "51840"))
))
# original counties keep themselves too
orig <- unique(arf2000_members[substr(arf_fips, 1, 2) == "51" & !arf_fips %in% c("51129", "51123"), arf_fips])
arf2000_members <- unique(rbind(arf2000_members, data.table(arf_fips = orig, real = orig)))

xw <- fread(xw_file, colClasses = c(src_fips = "character", mort_fips = "character"))
fmap <- unique(xw[!is.na(mort_fips), .(real = src_fips, mort_fips)])
stopifnot(!anyDuplicated(fmap$real))

recs_all <- unique(sel[, .(release, arf_fips)])
members <- merge(recs_all, arf2000_members, by = "arf_fips", all.x = TRUE, allow.cartesian = TRUE)
members[release != "arf2000" | is.na(real), real := arf_fips]
members <- merge(members, fmap, by = "real", all.x = TRUE)
cat("\nARF records with no consistent county (dropped):\n")
print(members[is.na(mort_fips), .N, by = .(release, arf_fips)][order(release, arf_fips)], nrows = 50)
members <- unique(members[!is.na(mort_fips), .(release, arf_fips, mort_fips)])

# groups = connected components of ARF records and consistent counties (per release)
components <- function(m) {
  m <- copy(m)
  m[, g := match(arf_fips, unique(arf_fips))]
  repeat {
    m[, g := min(g), by = mort_fips]
    m[, g2 := min(g), by = arf_fips]
    if (all(m$g == m$g2)) break
    m[, g := g2]
  }
  m[, g2 := NULL]
  m[, group := paste0(release, "_", g)]
  m[, .(release, arf_fips, mort_fips, group)]
}
members <- rbindlist(lapply(split(members, by = "release"), components))
grp_size <- members[, .(n_units = uniqueN(mort_fips), n_recs = uniqueN(arf_fips)), by = group]
cat("\nPooled groups (one ARF record spanning several consistent counties, or vice versa):\n")
print(merge(members, grp_size[n_units > 1], by = "group")[, .(units = paste(sort(unique(mort_fips)), collapse = " "),
                                                               recs = paste(sort(unique(arf_fips)), collapse = " ")),
                                                           by = .(release, group)])

# ================================================================== rates
bea <- as.data.table(read_parquet(inc_file, col_select = c("year", "fips", "pop")))
bea[, mort_fips := sprintf("%05d", as.integer(fips))]
p65 <- as.data.table(read_parquet(mort_file, col_select = c("fips", "year", "pop_65plus")))
p65 <- p65[, .(pop65 = mean(pop_65plus, na.rm = TRUE)), by = .(mort_fips = sprintf("%05d", as.integer(fips)), year)]
p65[is.nan(pop65), pop65 := NA_real_]

grp_counts <- merge(sel, unique(members[, .(release, arf_fips, group)]), by = c("release", "arf_fips"))
# Independent cities absorbed by their county keep a record with "." after the merger; their
# counts are then inside the county's record, so a missing value there counts as 0.
absorbed <- data.table(arf_fips = c("51515", "51560", "51780"), from_year = c(2013L, 2001L, 1995L))
grp_counts <- merge(grp_counts, absorbed, by = "arf_fips", all.x = TRUE)
grp_counts[is.na(value) & !is.na(from_year) & year >= from_year, value := 0]
grp_counts <- grp_counts[, .(count = if (anyNA(value)) NA_real_ else sum(value)), by = .(group, var, year)]
units <- unique(members[, .(group, mort_fips)])
den <- merge(units, bea[, .(mort_fips, year, pop)], by = "mort_fips", allow.cartesian = TRUE)
den <- merge(den, p65, by = c("mort_fips", "year"), all.x = TRUE)
den_g <- den[, .(pop = sum(pop), pop65 = sum(pop65)), by = .(group, year)]
rates <- merge(grp_counts, den_g, by = c("group", "year"))
rates[, rate := fifelse(var == "nh", 1000 * count / pop65, 1000 * count / pop)]
rates <- merge(rates, units, by = "group", allow.cartesian = TRUE)
rates <- merge(rates, grp_size[, .(group, n_units)], by = "group")
rates[, shared_rate := n_units > 1]
stopifnot(!anyDuplicated(rates, by = c("mort_fips", "var", "year")))

yr <- dcast(rates, mort_fips + year ~ var, value.var = "rate")
setnames(yr, c("md", "hosp_beds", "stgh_beds", "nh"),
         c("md_per1000", "hosp_beds_per1000", "stgh_beds_per1000", "nh_beds_per1000_65"))
fwrite(yr, file.path(out_dir, "ahrf_county_year.csv"))

cat("\nNational totals by year (sanity check):\n")
print(dcast(rates[, .(tot = round(sum(count[!duplicated(group)], na.rm = TRUE))), by = .(var, year)],
            year ~ var, value.var = "tot"))

# ================================================================== decade means
decade_of <- function(y) ifelse(y <= 1979, "1970s", paste0(floor(y / 10) * 10, "s"))
rates[, decade := decade_of(year)]
dec <- rates[year %between% c(1969, 2019),
             .(rate = if (all(is.na(rate))) NA_real_ else mean(rate, na.rm = TRUE),
               n_years = sum(!is.na(rate)), shared = any(shared_rate)), by = .(mort_fips, var, decade)]
cat("\nYears averaged per decade (min-max across counties):\n")
print(dcast(dec[, .(n = paste(range(n_years), collapse = "-")), by = .(var, decade)], var ~ decade, value.var = "n"))
cat("\nUnits with a pooled (shared) rate, by decade:\n")
print(dcast(dec[shared == TRUE, .N, by = .(var, decade)], var ~ decade, value.var = "N"))

wide <- dcast(dec, mort_fips + decade ~ var, value.var = "rate")
setnames(wide, c("md", "hosp_beds", "stgh_beds", "nh"),
         c("md_per1000", "hosp_beds_per1000", "stgh_beds_per1000", "nh_beds_per1000_65"))
sh <- dcast(dec[var == "md"], mort_fips + decade ~ var, value.var = "shared")
setnames(sh, "md", "ahrf_shared_rate")
wide <- merge(wide, sh, by = c("mort_fips", "decade"), all.x = TRUE)
mort_fips <- unique(fmap$mort_fips)
wide <- merge(CJ(mort_fips = mort_fips, decade = c("1970s", "1980s", "1990s", "2000s", "2010s")),
              wide, by = c("mort_fips", "decade"), all.x = TRUE)
cat("\nMissing by decade:\n")
print(wide[, lapply(.SD, function(x) sum(is.na(x))), by = decade,
           .SDcols = c("md_per1000", "hosp_beds_per1000", "stgh_beds_per1000", "nh_beds_per1000_65")])
print(wide[, lapply(.SD, function(x) round(median(x, na.rm = TRUE), 2)), by = decade,
           .SDcols = c("md_per1000", "hosp_beds_per1000", "stgh_beds_per1000", "nh_beds_per1000_65")])
fwrite(wide, file.path(out_dir, "ahrf_county_decade.csv"))
cat("saved", file.path(out_dir, "ahrf_county_decade.csv"), "\n")
