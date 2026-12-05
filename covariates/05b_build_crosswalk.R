# Build the source-county -> mortality "consistent county" crosswalk by area overlay.
#
# Why: the mortality panel uses 3,057 CONUS "consistent counties". Most are ordinary
# counties with the same FIPS code, but ~15 units merge several real counties under
# one code (e.g. 36005 = all five NYC boroughs). The gpkg holds only the merged
# polygons, not their membership, so each source county is located by overlay.
#
# Method (per boundary vintage): intersect every source county polygon with the
# consistent-county polygons; assign the source county to the unit receiving the
# largest share of its intersected area. Shares < 0.95 are written out for review.
#
# Inputs : ml_meta/data/raw/nhgis/nhgis0002_shape.zip (NHGIS county boundaries)
#          US_data/US/CONUS_consistent_counties.gpkg (read-only)
#          winter_amplification/data/monthly_exposure_matched.parquet (fips list only)
# Outputs: ml_meta/data/crosswalk/crosswalk_nhgis_county.csv   one row per vintage x source county
#          ml_meta/data/crosswalk/crosswalk_nonidentity.csv    rows where source fips != mortality fips
#          ml_meta/data/crosswalk/crosswalk_low_share.csv      rows with max share < 0.95
#          ml_meta/data/crosswalk/consistent_county_land_km2.csv  land area (2010 ALAND10)
# Usage  : Rscript 05b_build_crosswalk.R

suppressPackageStartupMessages({
  library(sf)
  library(data.table)
  library(arrow)
})
sf_use_s2(FALSE)

root <- "/path/to/research"
shape_zip <- file.path(root, "ml_meta/data/raw/nhgis/nhgis0002_shape.zip")
gpkg <- file.path(root, "US_data/US/CONUS_consistent_counties.gpkg")
mort_file <- file.path(root, "winter_amplification/data/monthly_exposure_matched.parquet")
out_dir <- file.path(root, "ml_meta/data/crosswalk")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

vintages <- data.table(
  vintage = c("1970", "1980", "1990", "2000", "2010", "2012", "2019"),
  inner   = c("tl2008_us_county_1970", "tl2008_us_county_1980", "tl2008_us_county_1990",
              "tl2010_us_county_2000", "tl2010_us_county_2010", "tl2012_us_county_2012",
              "tl2019_us_county_2019")
)
non_conus <- c("02", "15", "72")   # Alaska, Hawaii, Puerto Rico

mort_fips <- unique(sprintf("%05d", as.integer(read_parquet(mort_file, col_select = "fips")$fips)))
cat("mortality counties:", length(mort_fips), "\n")

# ---- consistent counties ----------------------------------------------------------
cons <- st_read(gpkg, quiet = TRUE)[, c("GEOID")]
names(cons)[1] <- "mort_fips"
cons <- cons[cons$mort_fips %in% mort_fips, ]
stopifnot(nrow(cons) == length(mort_fips))

read_vintage <- function(inner) {
  path <- sprintf("/vsizip//vsizip/%s/nhgis0002_shape/nhgis0002_shapefile_%s.zip", shape_zip, inner)
  x <- st_read(path, quiet = TRUE)
  x <- x[, "GISJOIN"]
  x$src_fips <- paste0(substr(x$GISJOIN, 2, 3), substr(x$GISJOIN, 5, 7))
  x[!substr(x$src_fips, 1, 2) %in% non_conus, ]
}

overlay_one <- function(v, inner) {
  t0 <- Sys.time()
  src <- read_vintage(inner)
  src <- st_make_valid(st_simplify(src, preserveTopology = TRUE, dTolerance = 20))
  if (v == vintages$vintage[1] || !exists("cons_p", inherits = TRUE)) {
    cons_p <<- st_make_valid(st_transform(cons, st_crs(src)))
  }
  src$src_area <- as.numeric(st_area(src))
  inter <- suppressWarnings(st_intersection(src[, c("GISJOIN", "src_fips")], cons_p))
  inter$a <- as.numeric(st_area(inter))
  it <- as.data.table(st_drop_geometry(inter))
  it <- it[a > 0, .(a = sum(a)), by = .(GISJOIN, src_fips, mort_fips)]
  it[, share := a / sum(a), by = GISJOIN]
  setorder(it, GISJOIN, -share)
  best <- it[, .(mort_fips = mort_fips[1], share_max = share[1], n_units = .N,
                 second_fips = if (.N > 1) mort_fips[2] else NA_character_,
                 inter_area = sum(a)), by = .(GISJOIN, src_fips)]
  sa <- as.data.table(st_drop_geometry(src))[, .(GISJOIN, src_area)]
  best <- merge(best, sa, by = "GISJOIN", all.x = TRUE)
  best[, coverage := inter_area / src_area]
  # source counties that touch no consistent county at all
  miss <- setdiff(src$GISJOIN, best$GISJOIN)
  if (length(miss)) best <- rbind(best, data.table(GISJOIN = miss,
    src_fips = src$src_fips[match(miss, src$GISJOIN)]), fill = TRUE)
  best[, vintage := v]
  cat(sprintf("vintage %s: %d source counties, %d unassigned, %d share<0.95, %.1f min\n",
              v, nrow(best), length(miss), best[share_max < 0.95, .N],
              as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  best[]
}

xw <- rbindlist(Map(overlay_one, vintages$vintage, vintages$inner), use.names = TRUE, fill = TRUE)
setcolorder(xw, c("vintage", "GISJOIN", "src_fips", "mort_fips", "share_max", "n_units",
                  "second_fips", "coverage", "src_area", "inter_area"))

# ---- checks -------------------------------------------------------------------------
cat("\nCheck 1: every consistent county receives >= 1 source county in every vintage\n")
recv <- xw[!is.na(mort_fips), .(n_src = .N), by = .(vintage, mort_fips)]
empty <- CJ(vintage = vintages$vintage, mort_fips = mort_fips)[!recv, on = .(vintage, mort_fips)]
print(empty)

cat("\nCheck 2: area-weighted coverage of source counties by consistent counties\n")
print(xw[, .(min_cov = round(min(coverage, na.rm = TRUE), 3),
             p01_cov = round(quantile(coverage, .01, na.rm = TRUE), 3),
             n_share_lt95 = sum(share_max < .95, na.rm = TRUE),
             n_share_lt99 = sum(share_max < .99, na.rm = TRUE)), by = vintage])

cat("\nCheck 3: one fips -> one consistent county across all vintages\n")
multi <- unique(xw[!is.na(mort_fips), .(src_fips, mort_fips)])[, .N, by = src_fips][N > 1]
print(xw[src_fips %in% multi$src_fips, .(vintage, src_fips, mort_fips, share_max)])

nonid <- xw[src_fips != mort_fips | is.na(mort_fips)]
setorder(nonid, mort_fips, vintage, src_fips)
cat("\nNon-identity assignments (source fips != mortality fips):", nrow(nonid), "rows\n")
print(nonid[, .(vintages = paste(vintage, collapse = ","), share_min = round(min(share_max), 3)),
            by = .(mort_fips, src_fips)], nrows = 200)

fwrite(xw, file.path(out_dir, "crosswalk_nhgis_county.csv"))
fwrite(nonid, file.path(out_dir, "crosswalk_nonidentity.csv"))
fwrite(xw[share_max < 0.95 | is.na(share_max)], file.path(out_dir, "crosswalk_low_share.csv"))

# ---- land area of each consistent county (sum of 2010 ALAND10 over members) ---------
p2010 <- sprintf("/vsizip//vsizip/%s/nhgis0002_shape/nhgis0002_shapefile_tl2010_us_county_2010.zip", shape_zip)
a10 <- as.data.table(st_drop_geometry(st_read(p2010, quiet = TRUE)))[, .(GISJOIN, ALAND10 = as.numeric(ALAND10))]
land <- merge(xw[vintage == "2010", .(GISJOIN, mort_fips)], a10, by = "GISJOIN")[
  , .(land_km2 = sum(ALAND10) / 1e6, n_members = .N), by = mort_fips]
stopifnot(nrow(land) == length(mort_fips), all(land$land_km2 > 0))
fwrite(land, file.path(out_dir, "consistent_county_land_km2.csv"))
cat("\nSaved crosswalk files to", out_dir, "\n")
