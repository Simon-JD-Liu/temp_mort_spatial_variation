# Fill the missing cells of the 43 main covariates in county_decade_X.
#
# The original table is NOT modified; the filled copy is written next to it.
#
# Step 1  real data (5 cells)
#   a. DC (11001) 1970s mhi_real: Census Table S1 (state median household income 1969,
#      current dollars; same producer and method as county Table C1, which omits DC).
#   b. DC 1970s crowded_share, value_real, noplumb_share: NHGIS 1970 Count 2 STATE file
#      (the county file has no DC row; DC is its own state-level unit). Same tables,
#      columns and median interpolation as 06_census_vars.R.
#   c. Adams WI (55001) 1970s urban_share: Adams is missing from NHGIS 1970 Count 1 at
#      county and every sub-county level, so Wisconsin state total minus its 71 listed
#      counties gives Adams' total and rural population (Count 1 NT1 / NT3).
# Step 2  state-trend imputation (all remaining cells)
#   x_hat(c, t) = x(c, s) + median over other counties j of the same state of
#                 [x(j, t) - x(j, s)]            (shares)
#   on the log scale for dollar variables (mhi_real, value_real).
#   s = the county's nearest decade with an observed value; when two decades are equally
#   near (an interior gap) the two estimates are averaged (geometric mean for dollars).
#   State changes use only originally observed values. Shares are clamped to [0, 1].
#   A leave-one-out check of the rule on observed cells is written as a diagnostic.
# Step 3  flags (imputed_any, imputed_vars), a cell-by-cell log, and final checks.
#
# Inputs : ml_meta/data/county_decade_X.parquet, raw sources downloaded by 01 and 11,
#          income_panel.pq (read-only; deflator index, 2015 = 1)
# Outputs: ml_meta/data/county_decade_X_imputed.parquet (+ .csv)
#          ml_meta/data/diagnostics/county_decade_X_imputation_log.csv
#          ml_meta/data/diagnostics/county_decade_X_imputation_validation.csv
# Usage  : Rscript 12_fill_missing.R

suppressPackageStartupMessages({
  library(data.table)
  library(arrow)
})

root <- "/path/to/research"
md <- file.path(root, "ml_meta/data")
raw <- file.path(md, "raw")
z1 <- file.path(raw, "nhgis/nhgis0001_csv.zip")
z2 <- file.path(raw, "nhgis/nhgis0002_csv.zip")
z3 <- file.path(raw, "nhgis/nhgis0003_csv.zip")
z5 <- file.path(raw, "nhgis/nhgis0005_csv.zip")
z4 <- file.path(raw, "nhgis/nhgis0004_csv.zip")
z6 <- file.path(raw, "nhgis/nhgis0006_csv.zip")
s1_file <- file.path(raw, "census_hist_income/state1_median_hh_income_1969_1999.csv")
c1_file <- file.path(raw, "census_hist_income/county1_median_hh_income_1969_1999.csv")
inc_file <- file.path(root, "US_data/US/moderators/income_panel.pq")
xw_file <- file.path(md, "crosswalk/crosswalk_nhgis_county.csv")

decades <- c("1970s", "1980s", "1990s", "2000s", "2010s")
dollar_vars <- c("mhi_real", "value_real")

# ---- helpers (same as 06_census_vars.R) -----------------------------------------------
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
  x[-1]
}
read_codebook <- function(zipfile, key) {
  inner <- zip_member(zipfile, key, "codebook.txt")
  lines <- readLines(unz(zipfile, inner), encoding = "latin1", warn = FALSE)
  lines <- lines[grep("^Data Dictionary", lines)[1]:length(lines)]
  m <- regmatches(lines, regexec("^\\s+([A-Z0-9]{3,8}):\\s+(.*?)\\s*$", lines))
  m <- m[lengths(m) == 3L]
  unique(data.table(code = vapply(m, `[`, "", 2), label = vapply(m, `[`, "", 3)), by = "code")
}
cols <- function(cb, prefix, pattern = ".", n = NULL) {
  hit <- cb[startsWith(code, prefix) & grepl(pattern, label, perl = TRUE), code]
  if (!length(hit)) stop("no column for ", prefix, " / ", pattern)
  if (!is.null(n) && length(hit) != n) stop(prefix, " / ", pattern, ": expected ", n, " got ", length(hit))
  hit
}
num <- function(d, codes) {
  m <- vapply(codes, function(cc) suppressWarnings(as.numeric(d[[cc]])), numeric(nrow(d)))
  if (is.null(dim(m))) m <- matrix(m, nrow = nrow(d))
  m[m < 0] <- NA
  rowSums(m)
}
interp_median <- function(counts, lower, upper) {
  if (anyNA(counts) || sum(counts) <= 0) return(NA_real_)
  cum <- cumsum(counts) / sum(counts)
  k <- which(cum >= 0.5)[1]
  if (is.infinite(upper[k])) return(NA_real_)
  prev <- if (k == 1) 0 else cum[k - 1]
  lower[k] + (0.5 - prev) / (cum[k] - prev) * (upper[k] - lower[k])
}
to_num <- function(x) suppressWarnings(as.numeric(gsub("[$,]", "", x)))
fmt <- function(x) formatC(x, digits = 4, format = "g")

idx <- as.data.table(read_parquet(inc_file, col_select = c("year", "index")))[, .(index = index[1]), by = year]
ix <- function(y) idx[year == y, index]

# ---- input table --------------------------------------------------------------------------
X0 <- as.data.table(read_parquet(file.path(md, "county_decade_X.parquet")))
main <- names(X0)[match("pop_total", names(X0)):match("coldspell_days", names(X0))]
stopifnot(length(main) == 43L)
X <- copy(X0)
na0 <- melt(X0[, c("fips", "decade", main), with = FALSE], id.vars = c("fips", "decade"),
            variable.factor = FALSE)[is.na(value)]
cat("missing main cells before filling:", nrow(na0), "in", uniqueN(na0[, .(fips, decade)]), "rows\n")

# county names for the log (NHGIS integrated names, latest year)
nm <- read_nhgis(z1, "ts_nominal")[, .(fips = paste0(substr(GISJOIN, 2, 3), substr(GISJOIN, 5, 7)),
                                        YEAR, name = paste0(COUNTY, ", ", STATE))]
nm <- nm[order(fips, -as.integer(substr(YEAR, 1, 4)))][, .SD[1], by = fips][, .(fips, name)]

xw <- fread(xw_file, colClasses = c(vintage = "character", src_fips = "character", mort_fips = "character"))
for (u in c("11001", "55001"))
  stopifnot(xw[vintage == "1970" & mort_fips == u, .N] == 1L, xw[vintage == "1970" & mort_fips == u, src_fips] == u)

logs <- list()
add_log <- function(fips, decade, variable, value, step, method, source, donor = NA_character_,
                    donor_value = NA_character_, state_delta = NA_character_, n_state = NA_integer_,
                    clamped = FALSE, check = NA_character_) {
  logs[[length(logs) + 1L]] <<- data.table(fips, decade, variable, value_filled = value, step, method, source,
                                           donor_decades = donor, donor_values = donor_value,
                                           state_change = state_delta, n_state_counties = n_state,
                                           clamped, check)
}
setv <- function(f, d, v, val) {
  stopifnot(X[fips == f & decade == d, is.na(get(v))])
  X[fips == f & decade == d, (v) := val]
}

# ================================================================== Step 1a: DC 1969 MHI
s1 <- fread(s1_file, header = FALSE, skip = "United States", fill = TRUE, colClasses = "character")
s1 <- s1[nzchar(trimws(V1)) & !is.na(to_num(V7)),
         .(state = trimws(V1), y1999 = to_num(V2), y1989 = to_num(V3), y1979 = to_num(V5), y1969 = to_num(V7))]
c1 <- fread(c1_file, header = FALSE, colClasses = "character", fill = TRUE)
c1s <- c1[!grepl(",", V1) & !is.na(to_num(V5)),
          .(state = trimws(V1), c1999 = to_num(V2), c1989 = to_num(V3), c1979 = to_num(V4), c1969 = to_num(V5))]
chk <- merge(s1, c1s, by = "state")
cat("\nTable S1 vs C1 state rows: matched", nrow(chk), "of", nrow(s1), "S1 rows; identical 1969",
    chk[, sum(y1969 == c1969)], "| 1979", chk[, sum(y1979 == c1979)], "| 1989", chk[, sum(y1989 == c1989)], "\n")
stopifnot(chk[, all(y1969 == c1969)])
dc <- s1[state == "D.C"]
stopifnot(nrow(dc) == 1L)
dc_nom <- X0[fips == "11001", .(decade, nom = mhi_real * c("1980s" = ix(1979), "1990s" = ix(1989),
                                                          "2000s" = ix(1999))[decade])][decade %in% c("1980s", "1990s", "2000s")]
dc_chk <- sprintf("S1 DC vs table (NHGIS) nominal: 1979 %s vs %s, 1989 %s vs %s, 1999 %s vs %s",
                  dc$y1979, round(dc_nom[decade == "1980s", nom]), dc$y1989, round(dc_nom[decade == "1990s", nom]),
                  dc$y1999, round(dc_nom[decade == "2000s", nom]))
cat(dc_chk, "\n")
stopifnot(abs(dc$y1979 - dc_nom[decade == "1980s", nom]) < 1, abs(dc$y1989 - dc_nom[decade == "1990s", nom]) < 1)
val <- dc$y1969 / ix(1969)
setv("11001", "1970s", "mhi_real", val)
add_log("11001", "1970s", "mhi_real", val, "1_real_source",
        sprintf("DC 1969 median household income $%s (current) / deflator index 1969 (%.4f)", dc$y1969, ix(1969)),
        "Census Table S1 (state1.csv), row D.C",
        check = paste0("S1 = C1 for all ", nrow(chk), " matched states in 1969; ", dc_chk))

# ================================================================== Step 1b: DC 1970 housing
st95 <- read_nhgis(z3, "ds95_1970_state"); cst <- read_codebook(z3, "ds95_1970_state")
cy95 <- read_nhgis(z1, "ds95_1970"); ccy <- read_codebook(z1, "ds95_1970")
house <- function(d, cb) {
  out <- d[, .(st = substr(GISJOIN, 2, 3),
               room_den = num(.SD, cols(cb, "CFR")), room_crowded = num(.SD, cols(cb, "CFR", "^1\\.01|^1\\.51|^2\\.01", 3)),
               plumb_den = num(.SD, cols(cb, "CHL")), plumb_lack = num(.SD, cols(cb, "CHL", "^Lacking", 2)))]
  for (k in sprintf("CG7%03d", 1:11)) out[[paste0("v", k)]] <- num(d, k)
  out
}
hs <- house(st95, cst)
hc <- house(cy95, ccy)[, lapply(.SD, sum), by = st]
cmp <- merge(hs, hc, by = "st", suffixes = c("_state", "_cty"))
cnt <- setdiff(names(hs), "st")
same <- cmp[, Reduce(`&`, lapply(cnt, function(k) get(paste0(k, "_state")) == get(paste0(k, "_cty"))))]
cat("\nCount 2: states whose state row equals the sum of their county rows (all 15 counts):",
    sum(same, na.rm = TRUE), "of", nrow(cmp), "| state rows without county rows:",
    paste(setdiff(hs$st, hc$st), collapse = " "), "\n")
cat("  not equal:", cmp[!same %in% TRUE, paste(st, collapse = " ")],
    "(NA = a county row has a suppressed count)\n")
stopifnot(!any(same %in% FALSE))
h_dc <- hs[st == "11"]
stopifnot(nrow(h_dc) == 1L, !"11" %in% hc$st)
lo <- c(0, 5000, 7500, 10000, 12500, 15000, 17500, 20000, 25000, 35000, 50000)
hi <- c(lo[-1], Inf)
v_dc <- interp_median(unlist(h_dc[, sprintf("vCG7%03d", 1:11), with = FALSE]), lo, hi)
src_b <- "NHGIS extract #3, 1970 Count 2 (ds95) state file, row District of Columbia"
chk_b <- sprintf("method check: state row = sum of county rows for %d of %d states", sum(same, na.rm = TRUE), nrow(cmp))
setv("11001", "1970s", "crowded_share", h_dc$room_crowded / h_dc$room_den)
add_log("11001", "1970s", "crowded_share", h_dc$room_crowded / h_dc$room_den, "1_real_source",
        sprintf("NT35A persons per room: >1.00 = %d of %d occupied units", h_dc$room_crowded, h_dc$room_den),
        src_b, check = chk_b)
setv("11001", "1970s", "noplumb_share", h_dc$plumb_lack / h_dc$plumb_den)
add_log("11001", "1970s", "noplumb_share", h_dc$plumb_lack / h_dc$plumb_den, "1_real_source",
        sprintf("NT50A plumbing: lacking = %d of %d year-round units", h_dc$plumb_lack, h_dc$plumb_den),
        src_b, check = chk_b)
setv("11001", "1970s", "value_real", v_dc / ix(1970))
add_log("11001", "1970s", "value_real", v_dc / ix(1970), "1_real_source",
        sprintf("NT46A value distribution, linear-interpolated median $%.0f (1970) / deflator index 1970 (%.4f)",
                v_dc, ix(1970)), src_b, check = chk_b)

# ================================================================== Step 1c: Adams WI 1970 urban
c1st <- read_nhgis(z6, "ds94_1970_state")[, .(st = STATEA, tot = as.numeric(CBC001), rur = as.numeric(CCN001))]
c1cy <- read_nhgis(z3, "ds94_1970_county")[, .(GISJOIN, st = STATEA, tot = as.numeric(CBC001), rur = as.numeric(CCN001))]
# (i) the Count 1 definition reproduces D15 1970 urban for the listed counties
d15 <- read_nhgis(z2, "ts_nominal")[YEAR == "1970", .(GISJOIN, urban = as.numeric(D15AA))]
m15 <- merge(c1cy, d15, by = "GISJOIN")
cat("\nCount 1 urban (NT1 - NT3) vs D15 1970 urban: counties", nrow(m15), "| identical",
    m15[, sum(tot - rur == urban)], "\n")
stopifnot(m15[, all(tot - rur == urban)])
# (ii) state minus listed counties
gap <- merge(c1st, c1cy[, .(tot_c = sum(tot), rur_c = sum(rur), n_c = .N), by = st], by = "st", all.x = TRUE)
gap[, `:=`(d_tot = tot - tot_c, d_rur = rur - rur_c)]
cat("states with state total != sum of listed counties:\n")
print(gap[d_tot != 0 | d_rur != 0 | is.na(d_tot)])
av0 <- read_nhgis(z1, "ts_nominal")[GISJOIN == "G5500010" & YEAR == "1970", as.numeric(AV0AA)]
wi <- gap[st == "55"]
stopifnot(wi$n_c == 71L, wi$d_tot == av0, gap[st != "55", all(d_tot == 0, na.rm = TRUE)])
# the rural residual is not exact in every complete state (New Mexico: total 0, rural 7,985),
# so the state-minus-counties result is backed by place evidence below, not used alone
rur_off <- gap[st != "55" & d_rur != 0, paste(sprintf("state %s rural residual %d with total residual 0", st, d_rur),
                                               collapse = "; ")]
# (iii) supporting evidence: places in or touching Adams County
pl <- read_nhgis(z5, "ds94_1970_place")[, .(PLACE, tot = as.numeric(CBC001), rur = as.numeric(CCN001))]
pp <- read_nhgis(z4, "ds94_1970_place_070")[PLACE == "Wisconsin Dells", .(COUNTY, tot = as.numeric(CBC001))]
pl_txt <- paste(pl[PLACE %in% c("Adams", "Friendship", "Wisconsin Dells"),
                   sprintf("%s %d (rural %d)", PLACE, tot, rur)], collapse = "; ")
pp_txt <- paste(pp[, sprintf("%s part %d", COUNTY, tot)], collapse = " + ")
adams_urban <- wi$d_tot - wi$d_rur
cat(sprintf("Adams WI 1970: total %d (= AV0 %d), rural %d, urban %d\n", wi$d_tot, av0, wi$d_rur, adams_urban))
setv("55001", "1970s", "urban_share", adams_urban / wi$d_tot)
add_log("55001", "1970s", "urban_share", adams_urban / wi$d_tot, "1_real_source",
        sprintf("Wisconsin state minus its 71 listed counties: total %d, rural %d, urban %d",
                wi$d_tot, wi$d_rur, adams_urban),
        "NHGIS extracts #6 (1970 Count 1 state) and #3 (Count 1 county); Adams absent at county and sub-county level",
        check = sprintf(paste("residual total = Adams 1970 AV0 (%d); all other states total residual 0 (caveat: %s);",
                              "NT1-NT3 = D15 for %d counties; independent evidence: Adams not in an SMSA in 1970",
                              "(no urbanized area), places: %s; Wisconsin Dells = %s (no Adams part)"),
                        av0, rur_off, nrow(m15), pl_txt, pp_txt))

# ================================================================== Step 2: state-trend imputation
rest <- melt(X[, c("fips", "state_fips", "decade", main), with = FALSE],
             id.vars = c("fips", "state_fips", "decade"), variable.factor = FALSE)[is.na(value)]
cat("\nremaining cells for state-trend imputation:", nrow(rest), "\n")
share_like <- grepl("_share$|_rate$", rest$variable)
stopifnot(all(share_like | rest$variable %in% dollar_vars))

dpos <- function(d) match(d, decades)
fw <- function(x, v) if (v %in% dollar_vars) log(x) else x
bw <- function(x, v) if (v %in% dollar_vars) exp(x) else x

# state change from decade s to decade t for variable v, other counties only, observed values
state_change <- function(st, v, s, t, exclude) {
  w <- dcast(X0[state_fips == st & !fips %in% exclude, c("fips", "decade", v), with = FALSE],
             fips ~ decade, value.var = v)
  ok <- !is.na(w[[s]]) & !is.na(w[[t]])
  if (v %in% dollar_vars) ok <- ok & w[[s]] > 0 & w[[t]] > 0
  list(delta = median(fw(w[[t]][ok], v) - fw(w[[s]][ok], v)), n = sum(ok))
}

for (i in seq_len(nrow(rest))) {
  f <- rest$fips[i]; v <- rest$variable[i]; t <- rest$decade[i]; st <- rest$state_fips[i]
  own <- X0[fips == f, c("decade", v), with = FALSE]
  avail <- own[!is.na(get(v)), decade]
  dist <- abs(dpos(avail) - dpos(t))
  donors <- avail[dist == min(dist)]
  est <- numeric(0); deltas <- character(0); ns <- integer(0); dv <- character(0)
  for (s in donors) {
    sc <- state_change(st, v, s, t, exclude = f)
    stopifnot(sc$n >= 10L)
    xs <- own[decade == s, get(v)]
    est <- c(est, fw(xs, v) + sc$delta)
    deltas <- c(deltas, sprintf("%s->%s %s%s", s, t, fmt(sc$delta), if (v %in% dollar_vars) " (log)" else ""))
    ns <- c(ns, sc$n); dv <- c(dv, sprintf("%s=%s", s, fmt(xs)))
  }
  val <- bw(mean(est), v)
  clamped <- FALSE
  if (v %in% dollar_vars == FALSE && (val < 0 || val > 1)) { val <- min(max(val, 0), 1); clamped <- TRUE }
  series <- paste(own[, sprintf("%s=%s", decade, ifelse(is.na(get(v)), "NA", fmt(get(v))))], collapse = "; ")
  setv(f, t, v, val)
  add_log(f, t, v, val, "2_state_trend",
          paste0(if (length(donors) == 2) "mean of two one-sided estimates: " else "",
                 "own ", paste(donors, collapse = " & "), " value + median change of other counties in state ", st,
                 if (v %in% dollar_vars) " (log scale)" else ""),
          "county_decade_X (observed values only)",
          donor = paste(donors, collapse = " & "), donor_value = paste(dv, collapse = "; "),
          state_delta = paste(deltas, collapse = "; "), n_state = min(ns), clamped = clamped,
          check = paste("county series before filling:", series))
}

# heating-fuel shares must not sum above 1
heat <- c("heat_gas_share", "heat_elec_share", "heat_oil_share", "heat_wood_share")
hsum <- X[, .(fips, decade, s = rowSums(.SD)), .SDcols = heat]
cat("rows with the four heating-fuel shares summing above 1:", hsum[s > 1 + 1e-9, .N], "\n")
stopifnot(hsum[s > 1 + 1e-9, .N] == 0L)

log_dt <- rbindlist(logs)
log_dt <- merge(log_dt, nm, by = "fips", all.x = TRUE, sort = FALSE)
setcolorder(log_dt, c("fips", "name", "decade", "variable", "value_filled", "step"))
log_dt <- log_dt[order(step, fips, match(decade, decades), match(variable, main))]

# ================================================================== leave-one-out check of step 2
# For every observed cell of each (variable, target decade, donor decades) combination
# used above, predict it with the same rule (own donor value + leave-one-out state median
# change) and compare with two simpler rules: carry the donor value, or the state median.
combos <- unique(log_dt[step == "2_state_trend", .(variable, decade, donor_decades)])
pop70 <- X0[decade == "1970s", .(fips, pop70 = pop_total)]
val_rows <- list()
for (k in seq_len(nrow(combos))) {
  v <- combos$variable[k]; t <- combos$decade[k]; ds <- strsplit(combos$donor_decades[k], " & ")[[1]]
  w <- dcast(X0[, c("fips", "state_fips", "decade", v), with = FALSE], fips + state_fips ~ decade, value.var = v)
  ok <- Reduce(`&`, lapply(c(t, ds), function(d) !is.na(w[[d]])))
  if (v %in% dollar_vars) ok <- ok & Reduce(`&`, lapply(c(t, ds), function(d) w[[d]] > 0))
  w <- w[ok]
  pred_f <- matrix(NA_real_, nrow(w), length(ds)); carry_f <- pred_f
  for (j in seq_along(ds)) {
    dlt <- fw(w[[t]], v) - fw(w[[ds[j]]], v)
    loo <- ave(dlt, w$state_fips, FUN = function(z) vapply(seq_along(z), function(q) median(z[-q]), 0))
    pred_f[, j] <- fw(w[[ds[j]]], v) + loo
    carry_f[, j] <- fw(w[[ds[j]]], v)
  }
  pred <- bw(rowMeans(pred_f), v); carry <- bw(rowMeans(carry_f), v)
  smed <- ave(w[[t]], w$state_fips, FUN = function(z) vapply(seq_along(z), function(q) median(z[-q]), 0))
  if (!v %in% dollar_vars) pred <- pmin(pmax(pred, 0), 1)
  w[, `:=`(obs = get(t), pred = pred, carry = carry, smed = smed)]
  w <- merge(w, pop70, by = "fips")
  w <- w[!is.na(pred)]   # single-county "states" (DC) have no other county to take a change from
  for (smp in c("all", "pop70_lt_5000", "pop70_lt_1500")) {
    u <- switch(smp, all = w, pop70_lt_5000 = w[pop70 < 5000], pop70_lt_1500 = w[pop70 < 1500])
    val_rows[[length(val_rows) + 1L]] <- u[, .(
      variable = v, target_decade = t, donor_decades = combos$donor_decades[k], sample = smp, n = .N,
      mae_state_trend = mean(abs(pred - obs)), mae_carry_donor = mean(abs(carry - obs)),
      mae_state_median = mean(abs(smed - obs)), corr_state_trend = cor(pred, obs),
      obs_sd = sd(obs))]
  }
}
val_dt <- rbindlist(val_rows)
cat("\nLeave-one-out check of the state-trend rule (MAE on observed cells):\n")
print(val_dt[, lapply(.SD, function(z) if (is.numeric(z)) signif(z, 3) else z)], nrows = 50)

# ================================================================== Step 3: flags and checks
flag <- log_dt[, .(imputed_vars = paste(variable, collapse = ";")), by = .(fips, decade)]
X <- merge(X, flag, by = c("fips", "decade"), all.x = TRUE, sort = FALSE)
X[, imputed_any := !is.na(imputed_vars)]
X[is.na(imputed_vars), imputed_vars := ""]
setcolorder(X, c(names(X0), "imputed_any", "imputed_vars"))
X <- X[order(fips, match(decade, decades))]
X0o <- X0[order(fips, match(decade, decades))]

stopifnot(nrow(X) == nrow(X0), identical(X$fips, X0o$fips), identical(X$decade, X0o$decade))
stopifnot(!anyNA(X[, ..main]))
# every cell that was not filled is unchanged (including the trailing not-comparable columns)
filled <- paste(log_dt$fips, log_dt$decade, log_dt$variable)
for (v in names(X0)) {
  key <- paste(X$fips, X$decade, v)
  keep <- !key %in% filled
  stopifnot(identical(X[[v]][keep], X0o[[v]][keep]))
}
stopifnot(nrow(log_dt) == nrow(na0), setequal(filled, paste(na0$fips, na0$decade, na0$variable)))
share_cols <- grep("_share$|_rate$|^lfpr$", main, value = TRUE)
stopifnot(X[, all(sapply(.SD, function(z) all(z >= 0 & z <= 1))), .SDcols = share_cols])
cat("\nchecks passed: no NA in the", length(main), "main columns; all other cells unchanged;",
    "shares in [0,1]; filled", nrow(log_dt), "cells in", X[, sum(imputed_any)], "rows\n")
print(log_dt[, .N, by = step])
cat("clamped to [0,1]:", log_dt[, sum(clamped)], "\n")

write_parquet(X, file.path(md, "county_decade_X_imputed.parquet"))
fwrite(X, file.path(md, "county_decade_X_imputed.csv"))
fwrite(log_dt, file.path(md, "diagnostics/county_decade_X_imputation_log.csv"), bom = TRUE)
fwrite(val_dt, file.path(md, "diagnostics/county_decade_X_imputation_validation.csv"))
cat("saved county_decade_X_imputed.parquet (", nrow(X), "x", ncol(X), ") + log + validation\n")
