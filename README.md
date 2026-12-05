# Uncertainty-aware neural meta-regression of county temperature–mortality curves

Code for the CS230 (Stanford) project report *Explaining Spatial Heterogeneity in
Temperature–Mortality Relationships Across 3,057 U.S. Counties*.

The project has two stages:

1. **Stage 1** estimates a temperature–mortality curve for every county and decade (four
   coefficients θ̂ and their 4×4 sampling covariance V).
2. **Stage 2** predicts those curves from county characteristics with an MLP trained on a
   random-effects likelihood that uses each curve's known V (the UA-MLP, "M3"). It also adds
   frozen Prithvi embeddings of Landsat imagery for the 1990s–2010s.

## What this repository contains

- **Code only.** It contains no data, model weights, predictions, logs or figures.
- **No mortality data.** County deaths come from restricted-use National Center for Health
  Statistics (NCHS) files and cannot be shared. Everything derived from them is also left out:
  the stage-1 curves θ̂ and covariances V, out-of-fold and test predictions, and residual
  covariances.
- **No notebook outputs.** All outputs were cleared for the same reason.
- **Paths are placeholders.** Scripts assume the original folder layout under
  `/path/to/research`; replace that prefix with your own root.
- **Scratch files** go to `$UAMR_WORK_DIR` (default `/tmp/uamr_work`).
- **Earth Engine** scripts need your own project ID in place of `YOUR-GEE-PROJECT-ID`.

## Pipeline

| Step | Folder | Main scripts | What it does |
|---|---|---|---|
| 1 | `upstream/` | `build_us_fullyear_absolute_poly4_lag020_sum.R` | Builds the temperature cross-basis: daily county temperature, z = (T − 15)/10, degree-4 polynomial × natural-spline lag 0–20 days, summed to months. |
| 1 | `upstream/` | `00_common.R` | Helpers sourced by stage 1: reads the monthly outcome panel and computes the age-standardized rate. |
| 2 | `covariates/` | `01`–`14` | Downloads and builds the 43 county × decade covariates (NHGIS, BEA, AHRF, ERA5-Land climate); harmonizes county boundaries; imputes 31 missing cells; makes the Economic-Area train/test split. |
| 3 | `uamr/stage0/` | `s0a_stage1_nw.R` | Stage 1: per county–decade OLS with Newey–West covariance. |
| 3 | `uamr/stage0/` | `s0c_temp_support.R` | Temperature support of each county–decade. |
| 3 | `uamr/stage0/` | `s0b_theta_er.R` | Conversion to excess risk (ER%). |
| 3 | `uamr/stage0/` | `s0d_pool_folds.R` | Five spatial folds. |
| 4 | `uamr/` | `uamr/` package; notebooks `00`–`05`; `run_tuning.py`; `stage2_candidates.py` | Stage 2: models M0, M1, M1-ridge, M3-linear, M2 and M3; tuning, out-of-fold calibration, final fits. `05_test_evaluation.ipynb` is the only place the test set is loaded (report Table 1). See `uamr/README.md`. |
| 5 | `info_complexity/` | `ic_00`–`ic_04` | Climate-only versus all-covariate inputs for ridge and M3. |
| 6 | `imagery/` | `b01`–`b05`, `b30`, `slurm/` | Satellite features, run on a Slurm cluster. Samples patch locations from population rasters, fetches Landsat seasonal composites from Earth Engine, encodes them with frozen Prithvi-EO-1.0-100M and aggregates to county–decade–season. |
| 6 | `imagery/local/` | `rs_01`–`rs_04` | Four-arm imagery experiment (report Table 2 and appendix figure) and the image–tabular redundancy analysis. |
| 6 | `imagery/` | `local/f1_candidate_pairs.py`, `f2_example_patches.py` | Report Figure 1. |

Run the stage-1 scripts in the order `s0a → s0c → s0b → s0d`.

## Data sources (obtain separately)

- **Mortality:** NCHS restricted-use multiple-cause-of-death files with county identifiers,
  available under an NCHS data use agreement. These are aggregated upstream to a county-month
  panel of deaths and population by age group.
- **Weather:** ERA5-Land daily temperature and precipitation, aggregated upstream to
  population-weighted county values.
- **County characteristics:**
  - IPUMS NHGIS. The API key is read from `IPUMS_API_KEY` or `~/.config/ipums/api_key`.
  - BEA county personal income and the 2004 Economic Areas.
  - HRSA Area Health Resources Files.
- **Satellite imagery:**
  - Landsat Collection 2 Level-2 surface reflectance, accessed through Google Earth Engine.
  - USGS block-level population density rasters (doi:10.5066/F74J0C6M).
  - Prithvi-EO-1.0-100M weights and `prithvi_mae.py` from Hugging Face
    (`ibm-nasa-geospatial/Prithvi-EO-1.0-100M`).

## Software

- **Python 3.12:** numpy, pandas, pyarrow, scipy, scikit-learn, torch (a CPU is enough for
  stage 2) and matplotlib. The imagery scripts also need earthengine-api, rasterio,
  geopandas, pyproj, timm and huggingface_hub.
- **R ≥ 4.3:** arrow, data.table, dplyr, sandwich, mixmeta, dlnm, splines, sf and readxl.
