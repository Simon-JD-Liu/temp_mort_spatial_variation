# Data dictionary for ml_meta/data/county_decade_X.parquet
# Output: ml_meta/data/county_decade_X_dictionary.csv
# Usage : Rscript 10_dictionary.R

suppressPackageStartupMessages({ library(data.table); library(arrow) })
md <- "/path/to/research/ml_meta/data"

d <- rbindlist(list(
  list("id", "fips", "死亡数据县代码", "Mortality-panel consistent county code (CONUS_consistent_counties.gpkg GEOID). ~15 units merge several real counties (e.g. 36005 = all of NYC); all source data were aggregated to these units.", "", ""),
  list("id", "state_fips", "州代码", "First two digits of fips.", "", ""),
  list("id", "decade", "年代", "1970s, 1980s, 1990s, 2000s, 2010s.", "", "Annual series: 1970s = 1969-1979, other decades X0-X9."),

  list("scale", "pop_total", "总人口", "BEA county population, mean of annual values in the decade.", "persons", "US_data/US/moderators/income_panel.pq"),
  list("scale", "pop_65plus", "65+人口", "Mortality-panel population aged 65+, mean of annual values in the decade.", "persons", "winter_amplification/data/monthly_exposure_matched.parquet"),
  list("scale", "urban_share", "城镇人口比例", "Urban persons / total persons. 2010s = 2010 census. Urban definition revised at every census (largest change in 2000).", "0-1", "NHGIS time series D15 (census 1970-2010)"),
  list("scale", "pop_density_log", "对数人口密度", "log(pop_total / land area), land area = sum of 2010 TIGER ALAND of member counties.", "log persons per km2", "BEA population; NHGIS 2010 county boundaries"),

  list("demo", "black_share", "Black占比", "Black persons (single race; 'Black alone' from 2000) / total persons. Includes Hispanic Black (non-Hispanic Black has no 1970 value).", "0-1", "NHGIS B18 / AV0"),
  list("demo", "hisp_share", "Hispanic占比", "Persons of Hispanic origin / total persons. 1970 is a sample-based Spanish-origin count (weak); Kenedy TX (48261) 1970 exceeded 1 and is set to NA.", "0-1", "NHGIS A35 / AV0"),
  list("demo", "hh1_share", "单人户比例", "1-person households / occupied housing units.", "0-1", "NHGIS CV5"),
  list("demo", "hh_size", "平均户规模", "Persons in households / households.", "persons", "NHGIS B14 / AR5"),
  list("demo", "p65_alone_share", "65+独居比例(代理)", "Persons 65+ who are nonfamily householders / persons 65+ (living-alone proxy; same definition in every decade).", "0-1", "Census: NHGIS B04AD / B57; ACS: B09020 nonfamily householder / B09020 total"),
  list("demo", "p65_inst_share", "65+机构化比例", "Persons 65+ in institutional group quarters (mostly nursing homes) / persons 65+. 2010s = 2010 census (no ACS equivalent).", "0-1", "NHGIS AH4AE / B57"),

  list("econ", "pc_income_real", "BEA实际人均收入", "BEA per-capita personal income (already in 2015 dollars), mean of annual values.", "2015 USD", "income_panel.pq"),
  list("econ", "mhi_real", "实际家庭收入中位数", "Median household income, deflated with the BEA index (2015 = 1). Income year: 1969 (1970s), 1979, 1989, 1999; 2010s = mean of ACS 2008-12 (2012$) and 2015-19 (2019$) after deflation. Merged units: household-weighted mean of member medians. NA: DC and Loving TX in 1970s (not in C1).", "2015 USD", "1969: Census table C1 (name-matched; its 1979/1989 columns equal NHGIS exactly); later: NHGIS B79"),
  list("econ", "poverty_rate", "贫困率", "Persons below poverty / persons for whom poverty status is determined (income year as above).", "0-1", "NHGIS CL6 / AX6"),
  list("econ", "lowedu_share", "低学历比例", "Persons 25+ with less than 12th grade (1970-80) / no high-school completion (1990+) / persons 25+.", "0-1", "NHGIS BX3"),
  list("econ", "college_share", "大学学历比例", "Persons 25+ with 4+ years of college (1970-80) / bachelor's degree or higher (1990+) / persons 25+.", "0-1", "NHGIS BX3"),
  list("econ", "unemp_rate", "失业率", "Unemployed / civilian labor force, persons 16+.", "0-1", "NHGIS B84"),
  list("econ", "lfpr", "劳动参与率", "In labor force / persons 16+.", "0-1", "NHGIS B84"),
  list("econ", "emp_agmin_share", "农业+采矿就业占比", "Employed persons 16+ in agriculture, forestry, fishing (and hunting) and mining / all employed in the industry table. 2000 and ACS universe = civilian employed.", "0-1", "1970 NT62A; 1980 NT65; 1990 NP77; 2000 NP049C; ACS C24030"),
  list("econ", "emp_manuf_share", "制造业就业占比", "Employed in manufacturing / all employed in the industry table.", "0-1", "as above"),
  list("econ", "emp_constr_share", "建筑业就业占比", "Employed in construction / all employed in the industry table.", "0-1", "as above"),

  list("housing", "owner_share", "住房自有率", "Owner-occupied / occupied housing units.", "0-1", "NHGIS B37"),
  list("housing", "heat_gas_share", "供暖:管道燃气", "Occupied units heated mainly with utility gas (bottled/LP gas excluded) / occupied units.", "0-1", "1970 NT25A; 1980 NT112; 1990 NH30; 2000 NH040A; ACS B25040"),
  list("housing", "heat_elec_share", "供暖:电", "Occupied units heated mainly with electricity / occupied units.", "0-1", "as above"),
  list("housing", "heat_oil_share", "供暖:燃油/煤油", "Occupied units heated mainly with fuel oil, kerosene etc. / occupied units.", "0-1", "as above"),
  list("housing", "heat_wood_share", "供暖:木材", "Occupied units heated mainly with wood / occupied units.", "0-1", "as above"),
  list("housing", "pre1940_share", "1939年及以前住房比例", "Housing units built 1939 or earlier / housing units (1970-80: year-round units).", "0-1", "1970 NT8A; 1980 NT109A; 1990 NH25; 2000 NH034A; ACS B25034"),
  list("housing", "crowded_share", "拥挤住房比例", "Occupied units with more than 1.00 persons per room / occupied units.", "0-1", "1970 NT35A; 1980 NT37A; 1990 NH21; 2000 NH020A; ACS B25014"),
  list("housing", "mobile_share", "移动房屋比例", "Mobile homes (or trailers) / housing units (1970-80: year-round units).", "0-1", "1970 NT9A; 1980 NT102A; 1990 NH20; 2000 NH030A; ACS B25024"),
  list("housing", "value_real", "实际房价中位数", "Median value of owner-occupied units, 2015 dollars (BEA index of the census year; ACS 2012 / 2019). 1970: linear interpolation from the 11-bracket distribution (94% of counties have the median inside a $2,500 bracket); merged units: summed distribution (1970) or owner-unit-weighted mean of medians. Universe: all owner units (1970, ACS) vs specified owner units (1980-2000).", "2015 USD", "1970 NT46A; 1980 NT39; 1990 NH23B; 2000 NH076A; ACS B25077"),
  list("housing", "rent35_share", "房租负担(>=35%)", "Renter units with gross rent >= 35% of household income / renter units with a computed ratio. 35% is used because 1970 brackets (25-34, 35+) do not allow 30%. NA mostly = 1970 suppression in small counties.", "0-1", "1970 NT129A; 1980 NT132; 1990 NH50; 2000 NH069A; ACS B25070"),
  list("housing", "noveh_share", "无车家庭比例", "Occupied units with no vehicle (1970: no automobile) / occupied units.", "0-1", "1970 NT17A; 1980 NT121A; 1990 NH37; 2000 NH044A; ACS B25044"),
  list("housing", "noplumb_share", "缺完整卫浴比例", "Housing units lacking complete plumbing / housing units (1970: lacking one or more facilities, year-round units).", "0-1", "1970 NT50A; 1980 NT47A; 1990 NH64; 2000 NH047A; ACS B25047"),

  list("health", "md_per1000", "每千人医生数", "Active non-federal MDs (F08857) per 1,000 BEA population; mean of annual rates. Years: 1970-79; 1980-83, 85, 86, 88, 89; 1990, 92-99; 2000-08; 2010-18.", "per 1,000", "ARF 2000 / ARF 2009 / ARF 2011-12 / AHRF 2019-20 (NARA)"),
  list("health", "stgh_beds_per1000", "每千人短期综合医院床位", "Short-term general hospital beds (F08922) per 1,000; mean of annual rates. Years: 1970, 75; 1980-89; 1990-97; 2000-08; 2010, 15, 18.", "per 1,000", "as above"),
  list("health", "hosp_beds_per1000", "每千人医院总床位", "Hospital beds, all hospitals (F08921) per 1,000; mean of annual rates. Years: 1970, 75; 1980, 85-89; 1990-97; 2000-08; 2010, 15, 18.", "per 1,000", "as above"),

  list("climate", "tmean_summer", "夏季均温", "Mean daily temperature in Jun-Aug, averaged over the decade's summers.", "deg C", "US_data/us_temp.pq order_1 (population-weighted daily mean)"),
  list("climate", "tmean_winter", "冬季均温", "Mean daily temperature in Dec(Y-1)-Feb(Y), averaged over the decade's winters (winter labelled by the January year).", "deg C", "us_temp.pq"),
  list("climate", "tsd_summer", "夏季温度变异性", "SD of daily temperature within each summer, averaged over the decade (day-to-day, not interannual).", "deg C", "us_temp.pq"),
  list("climate", "tsd_winter", "冬季温度变异性", "SD of daily temperature within each winter, averaged over the decade.", "deg C", "us_temp.pq"),
  list("climate", "trange_annual", "年温度范围", "Warmest minus coldest calendar-month mean temperature in each year, averaged over the decade.", "deg C", "us_temp.pq"),
  list("climate", "precip_annual_mm", "年降水量", "Annual total precipitation (sum of 12 monthly totals), averaged over the decade.", "mm", "precip_d1 in the mortality panel (monthly sum, metres x 1000)"),
  list("climate", "heatwave_days", "热浪天数", "Days per year in runs of >= 3 consecutive days with daily mean temperature above the county's P95 of all Jun-Aug days 1969-2019; counted over the whole calendar year; decade mean. Local fixed threshold: between-county differences mostly reflect persistence, decade changes reflect warming.", "days/yr", "us_temp.pq"),
  list("climate", "coldspell_days", "寒潮天数", "Same with daily mean temperature below the county's P5 of all Dec-Feb days 1969-2019.", "days/yr", "us_temp.pq"),

  list("not_comparable", "commute_min_mean", "平均通勤时间", "Aggregate travel time / workers 16+ not working at home. No 1970 value.", "minutes", "NHGIS C98 / CW0"),
  list("not_comparable", "ac_share", "空调普及率", "Housing units with air conditioning (any) / units: 1970 and 1980 census (year-round units); 2010s = LACE 2023 (occupied units; Connecticut NA because LACE uses planning regions); 1990s/2000s not collected.", "0-1", "1970 NT18A; 1980 NT120; US_data/US/moderators/AC/LACE_23_County.csv"),
  list("not_comparable", "emp_ag_share", "单独农业就业占比", "Employed in agriculture, forestry, fishing (and hunting) only / all employed. 1980 cannot separate mining.", "0-1", "1970 NT62A; 1990 NP77; 2000 NP051D; ACS C24030"),
  list("not_comparable", "nhblack_share", "非西裔Black占比", "Non-Hispanic Black / total persons. No 1970 value.", "0-1", "NHGIS AE7"),
  list("not_comparable", "nh_beds_per1000_65", "每千名65+养老院床位", "Nursing-home beds per 1,000 aged 65+ (mortality-panel denominator); the bed definition changes: 1971-78 nursing + personal care homes; 1980/82 nursing homes; 1986 incl. board & care; 1991 excl. board & care; 1994 and 2000-2019 CMS-certified SNF + NF beds.", "per 1,000 65+", "ARF / AHRF"),
  list("not_comparable", "diabetes_pct", "糖尿病患病率", "Diagnosed diabetes, adults 20+, age-adjusted %; 2000s = mean 2004-2009, 2010s = mean 2010-2019. Merged units: 2010-census-population-weighted mean.", "%", "CDC US Diabetes Surveillance System"),
  list("not_comparable", "obesity_pct", "肥胖率", "Obesity, adults 20+, age-adjusted %; same periods.", "%", "CDC USDSS"),
  list("not_comparable", "inactivity_pct", "缺乏运动比例", "Physical inactivity, adults 20+, age-adjusted %; same periods.", "%", "CDC USDSS"),

  list("flags", "ahrf_shared_rate", "医疗变量为合并组比率", "TRUE where an ARF 2000 record covered several consistent counties (Norfolk+Portsmouth 51710/51740; Henrico+Richmond 51087/51760; Chesterfield+Colonial Heights 51041/51053; Grayson+Galax 51077/51035): counts and populations pooled, group rate given to each (1970s-1990s only).", "logical", "")
))
setnames(d, c("module", "column", "label_zh", "definition", "unit", "source"))

X <- read_parquet(file.path(md, "county_decade_X.parquet"))
stopifnot(identical(d$column, names(X)))
d[, n_missing := vapply(column, function(cc) sum(is.na(X[[cc]])), 0L)]
fwrite(d, file.path(md, "county_decade_X_dictionary.csv"), bom = TRUE)
cat("saved dictionary with", nrow(d), "columns described\n")
