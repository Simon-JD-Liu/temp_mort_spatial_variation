#!/usr/bin/env python
"""Evaluate the 3 x 3 matrix (input set x model) on the development pool, OOF, with notebook 04's metrics.

Models (OOF mean predictions, every row predicted by the round that did not train on it):
    M0                         oof_m0_m1.parquet (locked)
    ridge_all, m3_all          oof_m1r.parquet, oof_m3_final.parquet (locked; M3 = 5-seed ensemble)
    ridge / spline / m3 x set  info_complexity/oof_<model>_<set>.parquet (new; M3 = 5-seed ensemble)

Metrics (identical to notebook 04)
    Psi_cal,d          from each model's OOF residuals, r_i ~ N(0, V_i + Psi_d)
    NLL                per row with the model's own Psi_cal; paired differences with EA-clustered CR1 SEs
                       (150 EAs, t with 149 df)  <- primary
    H, RMS tau         coverage-weighted mean of tau^2(T) = c~' Psi_cal c~ over the decade pooled P1-P99,
                       MMT_d reference (whole-pool Model 0); cold side T < MMT_d, hot side T > MMT_d
    R2_curve           1 - H_model / H_M0;  sd_explained = sqrt(H_M0 - H_model)
    R2_cov90           (supplementary) the same on temperatures with coverage >= 90% only
    chi2 calibration   share of rows with Mahalanobis distance above the chi2_4 95% quantile
Averages over decades are simple means of the five decade values (as in notebook 04).

Outputs (ml_meta/data/uamr/info_complexity/):
    ic_psi_cal.npz        Psi_cal of every model (incl. the single M3 networks)
    ic_summary.csv        one row per model: Delta NLL vs M0 (+ CI), R2 / RMS tau means, seed ranges
    ic_by_decade.csv      model x decade x side: H, RMS tau, R2_curve, R2_cov90; Delta NLL by decade
    ic_paired_ea.csv      paired NLL differences (complexity within input set, input set within model,
                          every model vs M0), overall and by decade
Run: /opt/miniconda3/envs/uamr/bin/python -I ic_03_evaluate.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ic_common as I  # noqa: E402
from ic_common import C, cv, io_data, metareg  # noqa: E402
from uamr import evaluate as E  # noqa: E402

MODELS = ("ridge", "spline", "m3")
LABEL = {"ridge": "M1-ridge", "spline": "M1-spline-ridge", "m3": "M3"}
SEEDS = C.FINAL_SEEDS
MU = [f"mu{j}" for j in range(1, 5)]


def load_oof(pool):
    key = pd.DataFrame({"fips": pool.fips, "decade": pool.decade})

    def merged(path, cols):
        df = key.merge(pd.read_parquet(path), on=["fips", "decade"], how="left", validate="one_to_one")
        out = df[cols].to_numpy()
        assert np.isfinite(out).all(), path
        return out

    def seeds(path):
        o = pd.read_parquet(path)
        S = np.stack([o[o.seed == s].sort_values("row")[MU].to_numpy() for s in SEEDS])
        assert S.shape == (len(SEEDS), len(pool), 4)
        rows = o[o.seed == SEEDS[0]].sort_values("row")
        assert (rows["fips"].to_numpy() == pool.fips).all() and (rows["decade"].to_numpy() == pool.decade).all()
        return S

    mu, single = {}, {}
    mu["m0"] = merged(C.RUNS_DIR / "oof" / "oof_m0_m1.parquet", [f"m0_mu{j}" for j in range(1, 5)])
    mu["ridge_all"] = merged(C.RUNS_DIR / "oof" / "oof_m1r.parquet", [f"m1r_mu{j}" for j in range(1, 5)])
    single["m3_all"] = seeds(C.RUNS_DIR / "oof" / "oof_m3_final.parquet")
    for s in ("climate", "nonclimate"):
        mu[f"ridge_{s}"] = merged(I.OUT_DIR / f"oof_ridge_{s}.parquet", MU)
        single[f"m3_{s}"] = seeds(I.OUT_DIR / f"oof_m3_{s}.parquet")
    for s in I.INPUT_SETS:
        mu[f"spline_{s}"] = merged(I.OUT_DIR / f"oof_spline_{s}.parquet", MU)
    for m, S in single.items():
        mu[m] = S.mean(axis=0)                                   # ensemble
        for i, s in enumerate(SEEDS):
            mu[f"{m}_s{s}"] = S[i]
    return mu


def main():
    pool = io_data.load_pool()
    r0 = cv.build_round(pool, 0, use_cache=True)
    MMT = r0.mmt
    cov, pq = io_data.read_coverage(), io_data.read_pooled_quantiles()
    GRID = {d: E.decade_grid_and_weights(cov, pq, dec) for d, dec in enumerate(C.DECADES)}
    ea = io_data.read_folds().set_index("fips").loc[pool.fips, "ea2004"].to_numpy()
    mu = load_oof(pool)
    MAIN = [f"{m}_{s}" for s in I.INPUT_SETS for m in MODELS]
    resid = {m: pool.theta - v for m, v in mu.items()}

    # ---- Psi_cal ------------------------------------------------------------------------
    psi_cal = {m: metareg.fit_psi_fixed_mean(resid[m], pool.V, pool.decade) for m in mu}
    saved = np.load(C.RUNS_DIR / "final" / "psi_cal.npz")
    for new, old in (("m0", "m0"), ("ridge_all", "m1r"), ("m3_all", "m3")):
        dev = max(abs(np.trace(a) / np.trace(b) - 1) for a, b in zip(psi_cal[new], saved[old]))
        print(f"Psi_cal {new} vs notebook 04 '{old}': max relative trace difference {dev:.1e}")
        assert dev < 1e-4
    np.savez(I.OUT_DIR / "ic_psi_cal.npz", **psi_cal)

    # ---- NLL --------------------------------------------------------------------------------
    nll = {m: metareg.nll_rows(pool.theta, mu[m], pool.V, psi_cal[m], pool.decade) for m in mu}

    def paired(a, b, dec="all"):
        k = np.ones(len(pool), bool) if dec == "all" else pool.decade == C.DECADES.index(dec)
        return E.paired_diff_clustered(nll[a][k] - nll[b][k], ea[k])

    pairs = []
    for s in I.INPUT_SETS:
        pairs += [(f"spline_{s}", f"ridge_{s}", "RQ2 additive nonlinearity"),
                  (f"m3_{s}", f"spline_{s}", "RQ3 beyond additive"),
                  (f"m3_{s}", f"ridge_{s}", "M3 vs ridge")]
    for m in MODELS:
        pairs += [(f"{m}_climate", f"{m}_nonclimate", "RQ1 climate vs nonclimate"),
                  (f"{m}_all", f"{m}_climate", "RQ1 adding nonclimate to climate"),
                  (f"{m}_all", f"{m}_nonclimate", "RQ1 adding climate to nonclimate")]
    pairs += [(m, "m0", "vs M0") for m in MAIN]
    rows = []
    for a, b, q in pairs:
        for dec in ("all", *C.DECADES):
            rows.append({"question": q, "a": a, "b": b, "decade": dec, **paired(a, b, dec)})
    pe = pd.DataFrame(rows)
    pe.to_csv(I.OUT_DIR / "ic_paired_ea.csv", index=False)

    # ---- heterogeneity -----------------------------------------------------------------------
    rows = []
    for d, dec in enumerate(C.DECADES):
        T, w = GRID[d]
        hi = w >= 0.9
        H = {m: E.heterogeneity_by_side(psi_cal[m][d], MMT[d], T, w) for m in mu}
        H90 = {m: E.heterogeneity_H(psi_cal[m][d], MMT[d], T[hi], w[hi]) for m in mu}
        for m in mu:
            for side in ("all", "cold", "hot"):
                rows.append({"model": m, "decade": dec, "side": side, "H": H[m][side],
                             "rms_tau": np.sqrt(H[m][side]),
                             "R2_curve": 1 - H[m][side] / H["m0"][side],
                             "sd_explained": np.sqrt(max(H["m0"][side] - H[m][side], 0.0)),
                             "R2_cov90": (1 - H90[m] / H90["m0"]) if side == "all" else np.nan,
                             "delta_nll_vs_m0": (nll[m] - nll["m0"])[pool.decade == d].mean()})
    bd = pd.DataFrame(rows)
    bd.to_csv(I.OUT_DIR / "ic_by_decade.csv", index=False)

    # ---- summary --------------------------------------------------------------------------
    calib = {m: E.chi2_calibration(resid[m], pool.V, psi_cal[m], pool.decade)["share_above_95"] for m in mu}
    mean = bd.groupby(["model", "side"])[["rms_tau", "R2_curve", "sd_explained", "R2_cov90"]].mean()
    rows = []
    for m in ["m0", *MAIN]:
        r = {"model": m, "input_set": "-" if m == "m0" else m.split("_", 1)[1],
             "model_family": "M0" if m == "m0" else LABEL[m.split("_")[0]]}
        p = paired(m, "m0") if m != "m0" else {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
        r.update(dnll=p["mean"], dnll_lo=p["ci_lo"], dnll_hi=p["ci_hi"])
        for side in ("all", "cold", "hot"):
            r[f"R2_{side}"] = mean.loc[(m, side), "R2_curve"]
            r[f"rms_tau_{side}"] = mean.loc[(m, side), "rms_tau"]
        r["sd_explained"] = mean.loc[(m, "all"), "sd_explained"]
        r["R2_cov90"] = mean.loc[(m, "all"), "R2_cov90"]
        r["chi2_share_above_95"] = calib[m]
        if m.startswith("m3_"):
            s = [mean.loc[(f"{m}_s{x}", "all"), "R2_curve"] for x in SEEDS]
            r.update(R2_single_min=min(s), R2_single_max=max(s))
        rows.append(r)
    sm = pd.DataFrame(rows)
    sm.to_csv(I.OUT_DIR / "ic_summary.csv", index=False)

    # ---- printout ---------------------------------------------------------------------------
    pd.set_option("display.width", 200)
    print("\nSummary (dev pool OOF; R2 and RMS tau = mean over the 5 decades; dNLL vs M0 with 95% EA CI)")
    show = sm.copy()
    for c in [c for c in show if c.startswith("R2")]:
        show[c] = 100 * show[c]
    print(show.round(4).to_string(index=False))
    for metric, scale in (("R2_all", 100), ("dnll", 1)):
        t = sm[sm.model != "m0"].pivot(index="input_set", columns="model_family", values=metric)
        print(f"\n{metric} (x{scale})\n", (scale * t.loc[list(I.INPUT_SETS), [LABEL[m] for m in MODELS]]).round(3))
    print("\nPaired NLL differences (a - b, negative = a better), all decades:")
    print(pe[(pe.decade == "all") & (pe.question != "vs M0")][["question", "a", "b", "mean", "ci_lo", "ci_hi"]]
          .round(4).to_string(index=False))
    t = bd[(bd.side == "all") & bd.model.isin(["m0", *MAIN])].pivot(index="model", columns="decade", values="R2_curve")
    print("\nR2_curve by decade (%)\n", (100 * t.loc[MAIN, list(C.DECADES)]).round(1))


if __name__ == "__main__":
    main()
