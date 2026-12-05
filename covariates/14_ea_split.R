# Train / Dev / Test split of the 3,057 consistent counties by whole BEA Economic Areas
# (2004 definitions), balanced on the NOAA nine-climate-region composition.
#
# Rules (agreed with the user 2026-11-13):
#   1. Every county gets the BEA 2004 EA of its member counties (Penn State county file,
#      2000 counties; checked against BEA's official code list and the 2010-county file).
#   2. Each EA gets a stratum label = the NOAA9 region holding most of its 2000 census
#      population. The label is used ONLY for stratified drawing; every county keeps its
#      own NOAA9 region for analysis. DC (no NOAA9 region) follows its EA (174).
#   3. One draw: within each stratum, shuffle the EAs and fill Test to 15% and Dev to 15%
#      of the stratum's counties (an EA goes to Test if its county midpoint falls below
#      15%, to Dev below 30%), the rest to Train. EAs are never split.
#   4. 20,000 draws with set.seed(261112). Keep draws where Dev and Test each hold
#      15% +- 1 percentage point of all counties; among them choose the draw minimising
#         sum_{d in Train, Dev, Test} sum_{k = 1..9} (q_dk - q_k)^2,
#      q_dk = share of set d's counties in region k, q_k = share in all counties
#      (DC excluded from the composition, included in set sizes).
#   All five decades of a county belong to its county's set.
#
# Inputs : ml_meta/data/raw/bea_ea/{counties00_psu.csv, counties10_psu.csv, rea1104.xls}
#          ml_meta/data/crosswalk/crosswalk_nhgis_county.csv
#          ml_meta/data/county_decade_X.parquet (county list, 65+ population for diagnostics)
# Outputs: ml_meta/data/split_ea2004/
#          county_ea2004_split.csv, ea2004_split.csv, split_composition.csv, split_search_summary.csv
# Usage  : Rscript 14_ea_split.R

suppressPackageStartupMessages({
  library(data.table)
  library(arrow)
  library(readxl)
})

root <- "/path/to/research"
md <- file.path(root, "ml_meta/data")
raw <- file.path(md, "raw/bea_ea")
out_dir <- file.path(md, "split_ea2004")
dir.create(out_dir, showWarnings = FALSE)

seed <- 261112L
n_draws <- 20000L
target <- c(Test = 0.15, Dev = 0.15)
tol <- 0.01

noaa <- data.table(
  state = c("09", "10", "23", "24", "25", "33", "34", "36", "42", "44", "50",
            "19", "26", "27", "55",
            "17", "18", "21", "29", "39", "47", "54",
            "01", "12", "13", "37", "45", "51",
            "30", "31", "38", "46", "56",
            "05", "20", "22", "28", "40", "48",
            "04", "08", "35", "49",
            "16", "41", "53",
            "06", "32"),
  noaa_region = c(rep("Northeast", 11), rep("Upper Midwest", 4), rep("Ohio Valley", 7),
                  rep("Southeast", 6), rep("Northern Rockies and Plains", 5), rep("South", 6),
                  rep("Southwest", 4), rep("Northwest", 3), rep("West", 2)))
regions <- c("Northeast", "Upper Midwest", "Ohio Valley", "Southeast", "Northern Rockies and Plains",
             "South", "Southwest", "Northwest", "West")
sets <- c("Train", "Dev", "Test")

# ---- county -> EA ---------------------------------------------------------------------------
xw <- fread(file.path(md, "crosswalk/crosswalk_nhgis_county.csv"),
            colClasses = c(vintage = "character", src_fips = "character", mort_fips = "character"))
ea_units <- function(file, vint, popcol) {
  d <- fread(file.path(raw, file))
  d <- d[, .(src_fips = sprintf("%05d", FIPS), ea = BEA2004, pop = get(popcol))]
  d <- d[!substr(src_fips, 1, 2) %in% c("02", "15", "72")]
  d <- merge(d, xw[vintage == vint, .(src_fips, mort_fips)], by = "src_fips", all.x = TRUE)
  if (d[is.na(mort_fips), .N] > 0) stop(file, ": source counties without a consistent county: ",
                                         paste(d[is.na(mort_fips), src_fips], collapse = " "))
  stopifnot(!anyNA(d$ea))
  multi <- d[, uniqueN(ea), by = mort_fips][V1 > 1]
  if (nrow(multi)) stop(file, ": consistent counties split across EAs: ", paste(multi$mort_fips, collapse = " "))
  d[, .(ea = ea[1], pop2000 = sum(pop), n_src = .N), by = .(fips = mort_fips)]
}
u <- ea_units("counties00_psu.csv", "2000", "Pop00")
u10 <- ea_units("counties10_psu.csv", "2010", "Pop10")
chk10 <- merge(u[, .(fips, ea)], u10[, .(fips, ea10 = ea)], by = "fips", all = TRUE)
cat("2000-county vs 2010-county EA assignment: units", nrow(chk10), "| identical", chk10[, sum(ea == ea10, na.rm = TRUE)], "\n")
stopifnot(chk10[, all(ea == ea10)])

X <- as.data.table(read_parquet(file.path(md, "county_decade_X.parquet"), col_select = c("fips", "decade", "pop_65plus")))
stopifnot(setequal(u$fips, unique(X$fips)))
u <- merge(u, X[decade == "2000s", .(fips, pop65_2000s = pop_65plus)], by = "fips")
cat("consistent counties:", nrow(u), "| EAs:", uniqueN(u$ea), "| 2000 census population:", format(sum(u$pop2000), big.mark = ","), "\n")

# official EA names (BEA news release, Nov 2004)
nm <- as.data.table(suppressMessages(read_excel(file.path(raw, "rea1104.xls"), col_names = FALSE)))[, 1:2]
setnames(nm, c("code", "ea_name"))
nm <- nm[grepl("^[0-9]{3}$", code), .(ea = as.integer(code), ea_name = trimws(ea_name))]
stopifnot(nrow(nm) == 179L, all(u$ea %in% nm$ea))
u <- merge(u, nm, by = "ea")

u[, state_fips := substr(fips, 1, 2)]
u <- merge(u, noaa, by.x = "state_fips", by.y = "state", all.x = TRUE)
cat("counties without a NOAA9 region:", u[is.na(noaa_region), paste(fips, collapse = " ")], "\n")
stopifnot(u[is.na(noaa_region), all(fips == "11001")])

# ---- EA stratum label: NOAA9 region with the most 2000 population ----------------------------
er <- u[!is.na(noaa_region), .(pop = sum(pop2000), n = .N), by = .(ea, noaa_region)]
lab <- er[order(ea, -pop)][, .(label_region = noaa_region[1],
                               regions_spanned = paste(noaa_region[order(-pop)], collapse = "; "),
                               n_regions = .N), by = ea]
ea_t <- u[, .(n_counties = .N, pop2000 = sum(pop2000)), by = .(ea, ea_name)]
ea_t <- merge(ea_t, lab, by = "ea")[order(ea)]
u <- merge(u, lab[, .(ea, ea_label_region = label_region)], by = "ea")
cat("EAs spanning more than one NOAA9 region:", ea_t[n_regions > 1, .N],
    "| counties whose own region differs from their EA label:", u[!is.na(noaa_region) & noaa_region != ea_label_region, .N], "\n")

# ---- draws -------------------------------------------------------------------------------------
M <- as.matrix(dcast(u[!is.na(noaa_region)], ea ~ factor(noaa_region, levels = regions),
                     fun.aggregate = length, value.var = "fips", drop = FALSE)[, -1])
stopifnot(nrow(M) == nrow(ea_t))                         # rows in ea order, as ea_t
q <- colSums(M) / sum(M)
n_ea <- ea_t$n_counties
N <- sum(n_ea)
strata <- sort(unique(ea_t$label_region))
idx <- lapply(strata, function(s) which(ea_t$label_region == s))

draw <- function() {
  set <- character(nrow(ea_t))
  for (i in idx) {
    i <- i[sample.int(length(i))]
    f <- (cumsum(n_ea[i]) - n_ea[i] / 2) / sum(n_ea[i])
    set[i] <- ifelse(f < 0.15, "Test", ifelse(f < 0.30, "Dev", "Train"))
  }
  set
}
evaluate <- function(set) {
  share <- vapply(sets, function(d) sum(n_ea[set == d]) / N, 0)
  obj <- 0; maxdev <- 0
  for (d in sets) {
    x <- colSums(M[set == d, , drop = FALSE]); qd <- x / sum(x)
    obj <- obj + sum((qd - q)^2)
    if (d != "Train") maxdev <- max(maxdev, abs(qd - q))
  }
  c(share, objective = obj, max_dev_devtest = maxdev)
}

set.seed(seed)
best <- NULL; best_obj <- Inf; best_r <- NA_integer_; n_ok <- 0L
for (r in seq_len(n_draws)) {
  st <- draw()
  ev <- evaluate(st)
  ok <- abs(ev["Test"] - target["Test"]) <= tol && abs(ev["Dev"] - target["Dev"]) <= tol
  if (ok) {
    n_ok <- n_ok + 1L
    if (ev["objective"] < best_obj) { best_obj <- ev["objective"]; best <- st; best_r <- r; best_ev <- ev }
  }
}
cat(sprintf("\ndraws %d | within %.0f%% +- %.0fpp for Dev and Test: %d | chosen draw %d | objective %.6f | max |q_dk - q_k| in Dev/Test %.2f pp\n",
            n_draws, 100 * target["Test"], 100 * tol, n_ok, best_r, best_obj, 100 * best_ev["max_dev_devtest"]))
cat(sprintf("set shares (counties): Train %.3f  Dev %.3f  Test %.3f\n", best_ev["Train"], best_ev["Dev"], best_ev["Test"]))

# ---- outputs -------------------------------------------------------------------------------------
ea_t[, set := best]
u <- merge(u, ea_t[, .(ea, set)], by = "ea")
stopifnot(nrow(u) == 3057L, !anyNA(u$set), u[, uniqueN(set), by = ea][, all(V1 == 1)])

comp <- u[!is.na(noaa_region), .(n_counties = .N, pop2000 = sum(pop2000), pop65_2000s = sum(pop65_2000s)),
          by = .(set, noaa_region)]
comp <- merge(CJ(set = sets, noaa_region = regions), comp, by = c("set", "noaa_region"), all.x = TRUE)
for (v in c("n_counties", "pop2000", "pop65_2000s")) comp[is.na(get(v)), (v) := 0]
comp[, `:=`(share_counties = n_counties / sum(n_counties), share_pop2000 = pop2000 / sum(pop2000),
            share_pop65 = pop65_2000s / sum(pop65_2000s)), by = set]
all_k <- comp[, .(q_counties = sum(n_counties), q_pop2000 = sum(pop2000), q_pop65 = sum(pop65_2000s)), by = noaa_region]
all_k[, `:=`(q_counties = q_counties / sum(q_counties), q_pop2000 = q_pop2000 / sum(q_pop2000), q_pop65 = q_pop65 / sum(q_pop65))]
comp <- merge(comp, all_k, by = "noaa_region")
comp[, `:=`(diff_counties_pp = 100 * (share_counties - q_counties), diff_pop2000_pp = 100 * (share_pop2000 - q_pop2000),
            diff_pop65_pp = 100 * (share_pop65 - q_pop65))]
comp <- comp[order(match(set, sets), match(noaa_region, regions))]
stopifnot(abs(comp[, sum((share_counties - q_counties)^2)] - best_obj) < 1e-12)

size <- u[, .(n_counties = .N, n_eas = uniqueN(ea), pop2000 = sum(pop2000)), by = set][order(match(set, sets))]
size[, `:=`(share_counties = n_counties / sum(n_counties), share_pop2000 = pop2000 / sum(pop2000))]
cat("\nset sizes:\n"); print(size)
cat("\ncounty-share composition (pp difference from all counties):\n")
print(dcast(comp, noaa_region ~ factor(set, levels = sets), value.var = "diff_counties_pp")[
  order(match(noaa_region, regions))][, lapply(.SD, function(z) if (is.numeric(z)) round(z, 2) else z)])
cat("\npopulation-share composition, 2000 total population (pp difference):\n")
print(dcast(comp, noaa_region ~ factor(set, levels = sets), value.var = "diff_pop2000_pp")[
  order(match(noaa_region, regions))][, lapply(.SD, function(z) if (is.numeric(z)) round(z, 2) else z)])

county_out <- u[order(fips), .(fips, state_fips, noaa_region, ea2004 = ea, ea_name, ea_label_region,
                               pop2000, set)]
ea_out <- ea_t[order(ea), .(ea2004 = ea, ea_name, n_counties, pop2000, label_region, n_regions,
                            regions_spanned, set)]
summary_out <- data.table(
  seed = seed, n_draws = n_draws, size_rule = "Dev and Test each 15% +- 1pp of the 3,057 counties",
  n_draws_size_ok = n_ok, chosen_draw = best_r, objective = best_obj,
  max_abs_dev_devtest_pp = 100 * best_ev[["max_dev_devtest"]],
  share_train = best_ev[["Train"]], share_dev = best_ev[["Dev"]], share_test = best_ev[["Test"]],
  n_ea_train = size[set == "Train", n_eas], n_ea_dev = size[set == "Dev", n_eas], n_ea_test = size[set == "Test", n_eas],
  r_version = R.version.string, rng_kind = paste(RNGkind(), collapse = " / "))

fwrite(county_out, file.path(out_dir, "county_ea2004_split.csv"))
fwrite(ea_out, file.path(out_dir, "ea2004_split.csv"))
fwrite(comp, file.path(out_dir, "split_composition.csv"))
fwrite(summary_out, file.path(out_dir, "split_search_summary.csv"))
cat("\nsaved to", out_dir, "\n")
