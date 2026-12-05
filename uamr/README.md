# Uncertainty-aware neural meta-regression (uamr) — code

Two-stage analysis of US county × decade temperature–mortality curves:
stage 1 (R) estimates each county-decade's excess-risk curve θ̂ and its covariance V;
stage 2 (Python) learns θ from 43 county covariates with Models 0–3.

## Layout

```
notebook/
├── stage0/                 R, run once, in this order (big reads are serialized)
│   ├── s0a_stage1_nw.R      first stage by decade, Newey–West V (lag 4), daily baseline A_bar
│   ├── s0c_temp_support.R   county × decade P1/P99, decade pooled P1/P99, coverage cov_d(T)
│   ├── s0b_theta_er.R       ER conversion -> data/uamr/stage0/uamr_theta_er.parquet (main file)
│   └── s0d_pool_folds.R     5 EA-blocked folds of the development pool (seed 261113)
├── uamr/                   Python package (docstrings explain each module)
├── run_tuning.py           full hyper-parameter grid, parallel, resumable
├── 00_data_checks.ipynb    stage-0 checks, distributions, code self-tests
├── 01_model0_mmt.ipynb     Model 0, MMT_d, parity with R mixmeta, CV round caches
├── 02_model1_linear.ipynb  Model 1 by decade, parity with R, 5-fold CV vs Model 0, OOF
├── 02b_model1_ridge.ipynb  M1-ridge: lambda by 5-fold CV per decade, final M1 / M1-ridge fits, OOF
├── 03_tuning.ipynb         train / dev curves, speed benchmark
├── 03b_tuning_results.ipynb (after stage 1) rankings, stage-2 candidates, diagnostics
├── 03c_dev_heterogeneity.ipynb      preliminary dev-pool OOF R2_curve / tau(T) (stage-1 configs)
├── 04_final_and_calibration.ipynb   locked models: OOF (5 seeds), Psi_cal, final fits, dev results
├── 05_test_evaluation.ipynb         (last step) the ONLY place the test set is loaded
├── report_samples.py       dev-pool example rows/figure for the report (figs/uamr_report_sample_*)
├── report_results_figure.py milestone results figure from SAVED test summaries (report/uamr_milestone_summary*)
├── stage2_candidates.py    pre-specified stage-2 rule -> runs/tuning/<grid>/stage2_candidates.txt
└── uamr/final.py           final fits on the whole pool, seed ensembles
```

Environment: conda env `uamr` (`/opt/miniconda3/envs/uamr`, Python 3.12, torch CPU).
In VS Code choose the kernel **Python (uamr)**.

## Data roles (no leakage)

| data | used for |
|---|---|
| all counties | stage 1 (each county's own data); temperature support / coverage (no outcomes) |
| CV training folds | network weights, Psi_train, feature scaling, the round's Model 0 / MMT |
| CV validation fold | hyper-parameter selection; out-of-fold (OOF) predictions |
| whole pool | OOF residuals -> Psi_cal; final refit; final MMT_d |
| test (27 EAs, 471 counties) | final evaluation only, once (`io_data.load_test(allow_test=True)`) |

## Key definitions

* θ_ER = k θ_raw, V_ER = k² V_raw, k = 100 / A_bar, A_bar = Σ_m ASMR_m / Σ_m days_m.
* ER(T) = [c(T) − c(MMT_d)]′ θ, c(T) = (z, z², z³, z⁴), z = (T − 15)/10.
* MMT_d = minimum of the Model 0 pooled curve inside the decade pooled P1–P99 (0.1 °C grid).
* Model 2 loss: mean ER-curve squared error over each county's own P1–P99 (`basis.curve_metric`).
* Model 3 loss: Gaussian NLL with V_i + Psi_d; Psi warm-up at Psi_null for 25 epochs.

## Models compared (all fixed before the test set is opened)

| id | model |
|---|---|
| m0 | null: decade mean curve + Psi_d |
| m1 | linear by decade, 43 covariates, ML (no penalty) |
| m1r | m1 + ridge on slopes in the curve metric, lambda_d by 5-fold CV |
| m2 | MLP, unweighted curve MSE (ignores V) |
| m3lin | decade-specific linear (form of m1) trained with the m3 pipeline (`depth = 0`) |
| m3 | UA-MLP, Gaussian NLL with V + Psi |

## Training and tuning protocol (agreed 2026-11-13)

* Full batch, Adam, cosine annealing 1e-3/3e-3 -> 1e-5 over a fixed 1000 epochs; the model of the
  LAST epoch is always the reported one. The best validation epoch is recorded as a diagnostic only.
* Model 2's training objective is its curve MSE divided by the MSE of the median-curve predictor
  on the same training rows, so its L2 grid has the same meaning as Model 3's (otherwise the raw
  MSE, ~2e4, makes L2 inactive). Reported Model 2 losses stay in raw ER points².
* Histories record, every 5 epochs up to 100 then every 10: training and validation losses of the
  model's own objective, and the validation NLL with the round's fixed Psi_null (common yardstick).
* Two-stage tuning: stage 1 = 144 configurations × 5 folds × seed 0; stage 2 = top 8 + best of each
  depth × width architecture, seeds 1 and 2; choice = lowest mean validation loss over 5 folds × 3
  seeds. Fold SD (regions) and seed SD (initialisation) are reported separately.
* `run_tuning.py`: 4 worker processes (8 were no faster on this M4 in the benchmark).
* One-time grid extensions after stage 1 (`--grid m3ext`, `--grid m2ext`), results ranked together
  with stage 1; no further extensions.

## Locked models (2026-11-13)

| id | configuration | use |
|---|---|---|
| m3 | `d2_w64_p0.3_l2-1e-03_lr3e-03_e1000` | 5-seed ensemble (seeds 0–4) = main; single networks as a distribution |
| m2 | `d2_w32_p0.3_l2-3e-02_lr3e-04_e1000` | 5-seed ensemble; single networks as a distribution |
| m3lin | `d0_w0_p0_l2-1e-02_lr1e-03_e1000` | control, seed 0 |

* Ensemble: mean of the networks' predicted theta. Psi_cal of an ensemble from the ensemble's OOF
  residuals (not the mean of single-network Psi). Psi_train (sensitivity) post hoc for ensembles.
* Fixed 1000 epochs confirmed: the honest leave-one-fold-out early-stopping diagnostic gains ~0.

## Test evaluation (done once, 2026-11-13 17:25)

* `05_test_evaluation.ipynb` was executed ONCE with `DRY_RUN = False` after a full rehearsal on dev
  fold 1 (`data/uamr/runs/dryrun/`). `data/uamr/test/OPENED.txt` records it and blocks re-runs.
* Main table: paired NLL differences with Psi_cal and EA-clustered SEs (CR1, t with 26 df).
* Pre-test deviation: pooled P5 / P95 were never computed in stage 0, so the key-temperature table
  uses the 90%-coverage edges instead (decided before opening the test set).
* `redraw_test_paired_nll.py` re-draws figure 1 from the saved summary tables only (legend fix).

## Implementation notes

* Psi is parametrised scale-free (Psi = D^½ L̃ L̃′ D^½, D fixed at the initial diagonal) so
  that Adam steps are relative changes; otherwise Psi would barely move at lr = 1e-3.
* The MLP body runs in float32 (2.7× faster than float64 GELU); residuals, V + Psi,
  Cholesky and all losses are float64. Models 0–1 are float64 throughout.
* Model 0/1 are exact ML (profile likelihood, GLS mean); they match R mixmeta(method = "ml")
  to ~1e-7 (see notebooks 01, 02). mixmeta orders coefficients predictor-major.
