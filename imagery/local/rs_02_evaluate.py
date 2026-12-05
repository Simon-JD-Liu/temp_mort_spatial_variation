#!/usr/bin/env python
"""Evaluate the remote-sensing round (development pool OOF, 1990s-2010s, image-eligible rows).

Models: M0 (decade mean + Psi, refitted in each round on the analysis rows of its training folds)
        and the four M3 arms (5-seed ensembles): climate, climate_rs, all, all_rs.
Metrics (same definitions as notebook 04 / info_complexity):
    Psi_cal,d   from each model's OOF residuals over the analysis rows, r_i ~ N(0, V_i + Psi_d)
    NLL         per row with the model's own Psi_cal; paired differences, EA-clustered CR1 95% CI
    H, RMS tau  coverage-weighted tau^2(T) over the decade pooled P1-P99, MMT_d reference; cold / hot side
    R2_curve    1 - H_model / H_M0
    dH_share    (H_tabular - H_tabular+RS) / H_M0: extra between-county variance explained by imagery,
                with a 95% EA-cluster bootstrap interval (B = 200, Psi_cal refitted in every replicate)
    by precision quartile of trace(V): paired dNLL of the two RS pairings
Outputs (ml_meta/images/data/): rs_summary.csv, rs_by_decade.csv, rs_paired_ea.csv, rs_dH_boot.csv,
    rs_by_precision.csv. Only aggregates are printed.
Run: /opt/miniconda3/envs/uamr/bin/python -I rs_02_evaluate.py [--allrows]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rs_common as R  # noqa: E402
from rs_common import C, cv, io_data, metareg  # noqa: E402
from uamr import evaluate as E  # noqa: E402

MU = [f"mu{j}" for j in range(1, 5)]
PAIRS = [("climate_rs", "climate", "imagery added to climate"),
         ("all_rs", "all", "imagery added to all 43"),
         ("all", "climate", "non-climate added to climate"),
         ("all_rs", "climate_rs", "non-climate added to climate+imagery")]
B_BOOT = 200


def main(allrows: bool, arms):
    tag = "_allrows" if allrows else ""
    pool = io_data.load_pool()
    rows_df = pd.read_csv(R.OUT_DIR / f"rs_rows{tag}.csv", dtype={"fips": str})
    key = pd.Series(np.arange(len(pool)), index=pd.MultiIndex.from_arrays([pool.fips, np.asarray(C.DECADES)[pool.decade]]))
    rows = np.sort(key.loc[list(zip(rows_df.fips, rows_df.decade))].to_numpy())
    n = len(rows)
    dec = pool.decade[rows]
    dmap = {d: i for i, d in enumerate(R.KEEP_DECADES)}
    dloc = np.array([dmap[d] for d in dec])
    theta, V = pool.theta[rows], pool.V[rows]
    ea = io_data.read_folds().set_index("fips").loc[pool.fips[rows], "ea2004"].to_numpy()

    # ---- M0 OOF on the analysis rows (refitted per round on its training analysis rows) ----------
    mu = {"m0": np.full((n, 4), np.nan)}
    in_rows = np.zeros(len(pool), bool)
    in_rows[rows] = True
    pos = -np.ones(len(pool), int)
    pos[rows] = np.arange(n)
    for k in range(1, C.N_FOLDS + 1):
        tr = np.flatnonzero((pool.fold != k) & in_rows)
        va = np.flatnonzero((pool.fold == k) & in_rows)
        sub = pool.subset(tr)
        sub_dec = np.array([dmap[d] for d in sub.decade])
        fits = metareg.fit_by_decade(sub.theta, sub.V, sub_dec, Z=np.ones((len(sub), 1)), n_decades=3)
        mu0 = np.stack([f.B[0] for f in fits])
        mu["m0"][pos[va]] = mu0[np.array([dmap[d] for d in pool.decade[va]])]
    for a in arms:
        o = pd.read_parquet(R.OUT_DIR / f"rs_oof_{a}{tag}.parquet")
        S = np.stack([o[o.seed == s].sort_values("row")[MU].to_numpy() for s in C.FINAL_SEEDS])
        assert (np.sort(o[o.seed == 0].row.to_numpy()) == rows).all(), a
        mu[a] = S.mean(0)
    assert all(np.isfinite(v).all() for v in mu.values())

    resid = {m: theta - v for m, v in mu.items()}
    psi = {m: metareg.fit_psi_fixed_mean(resid[m], V, dloc, n_decades=3) for m in mu}
    nll = {m: metareg.nll_rows(theta, mu[m], V, psi[m], dloc) for m in mu}

    # ---- paired NLL -----------------------------------------------------------------------
    pr = []
    for a, b, q in PAIRS + [(m, "m0", "vs M0") for m in arms]:
        if a in mu and b in mu:
            for dd in ("all", *[C.DECADES[d] for d in R.KEEP_DECADES]):
                k = np.ones(n, bool) if dd == "all" else dec == C.DECADES.index(dd)
                pr.append({"question": q, "a": a, "b": b, "decade": dd, **E.paired_diff_clustered(nll[a][k] - nll[b][k], ea[k])})
    pe = pd.DataFrame(pr)
    pe.to_csv(R.OUT_DIR / f"rs_paired_ea{tag}.csv", index=False)

    # ---- heterogeneity ------------------------------------------------------------------------
    r0 = cv.build_round(pool, 0, use_cache=True)
    cov, pq = io_data.read_coverage(), io_data.read_pooled_quantiles()
    G = {i: E.decade_grid_and_weights(cov, pq, C.DECADES[d]) for i, d in enumerate(R.KEEP_DECADES)}

    def H_all(psis):
        return {i: E.heterogeneity_by_side(psis[i], r0.mmt[d], *G[i]) for i, d in enumerate(R.KEEP_DECADES)}

    H = {m: H_all(psi[m]) for m in mu}
    bd = []
    for i, d in enumerate(R.KEEP_DECADES):
        for m in mu:
            for side in ("all", "cold", "hot"):
                h, h0 = H[m][i][side], H["m0"][i][side]
                bd.append({"model": m, "decade": C.DECADES[d], "side": side, "H": h, "rms_tau": np.sqrt(h),
                           "R2_curve": 1 - h / h0, "delta_nll_vs_m0": (nll[m] - nll["m0"])[dloc == i].mean()})
    bd = pd.DataFrame(bd)
    bd.to_csv(R.OUT_DIR / f"rs_by_decade{tag}.csv", index=False)

    # ---- dH share + EA bootstrap ---------------------------------------------------------------
    pairs_rs = [(a, b) for a, b, _ in PAIRS[:2] if a in mu and b in mu]

    def dh(psi_a, psi_b, psi_0):
        Ha, Hb, H0 = H_all(psi_a), H_all(psi_b), H_all(psi_0)
        return {side: np.mean([(Hb[i][side] - Ha[i][side]) / H0[i][side] for i in range(3)]) for side in ("all", "cold", "hot")}

    boot = []
    if pairs_rs:
        uniq = np.unique(ea)
        members = {e: np.flatnonzero(ea == e) for e in uniq}
        rng = np.random.default_rng(20261203)
        for b_i in range(B_BOOT):
            take = np.concatenate([members[e] for e in rng.choice(uniq, len(uniq), replace=True)])
            fit = lambda m: metareg.fit_psi_fixed_mean(resid[m][take], V[take], dloc[take], n_decades=3)
            p0 = fit("m0")
            for a, b in pairs_rs:
                boot.append({"rep": b_i, "a": a, "b": b, **dh(fit(a), fit(b), p0)})
    boot = pd.DataFrame(boot)
    boot.to_csv(R.OUT_DIR / f"rs_dH_boot{tag}.csv", index=False)

    # ---- by first-stage precision ----------------------------------------------------------------
    trV = np.trace(V, axis1=1, axis2=2)
    q = pd.qcut(trV, 4, labels=["Q1 most precise", "Q2", "Q3", "Q4 least precise"])
    bp = []
    for a, b in pairs_rs:
        for lev in q.categories:
            k = np.asarray(q == lev)
            bp.append({"a": a, "b": b, "precision_quartile": lev, "n": int(k.sum()),
                       **E.paired_diff_clustered(nll[a][k] - nll[b][k], ea[k])})
    pd.DataFrame(bp).to_csv(R.OUT_DIR / f"rs_by_precision{tag}.csv", index=False)

    # ---- summary -------------------------------------------------------------------------------
    mean = bd.groupby(["model", "side"])[["R2_curve", "rms_tau"]].mean()
    sm = []
    for m in mu:
        r = {"model": m}
        if m != "m0":
            p = E.paired_diff_clustered(nll[m] - nll["m0"], ea)
            r.update(dnll_vs_m0=p["mean"], lo=p["ci_lo"], hi=p["ci_hi"])
        for side in ("all", "cold", "hot"):
            r[f"R2_{side}"] = mean.loc[(m, side), "R2_curve"]
            r[f"rms_tau_{side}"] = mean.loc[(m, side), "rms_tau"]
        sm.append(r)
    sm = pd.DataFrame(sm)
    for a, b in pairs_rs:
        est = dh(psi[a], psi[b], psi["m0"])
        for side in ("all", "cold", "hot"):
            bb = boot[(boot.a == a) & (boot.b == b)][side]
            sm.loc[sm.model == a, f"dH_share_{side}"] = est[side]
            sm.loc[sm.model == a, f"dH_share_{side}_lo"] = bb.quantile(0.025)
            sm.loc[sm.model == a, f"dH_share_{side}_hi"] = bb.quantile(0.975)
            sm.loc[sm.model == a, f"rms_tau_drop_{side}"] = mean.loc[(b, side), "rms_tau"] - mean.loc[(a, side), "rms_tau"]
    sm.to_csv(R.OUT_DIR / f"rs_summary{tag}.csv", index=False)

    pd.set_option("display.width", 220)
    print(f"analysis rows {n}; decades {[C.DECADES[d] for d in R.KEEP_DECADES]}")
    show = sm.copy()
    for c in [c for c in show if c.startswith(("R2", "dH_share"))]:
        show[c] = 100 * show[c]
    print(show.round(3).to_string(index=False))
    print("\nPaired NLL (a - b; negative = a better):")
    print(pe[pe.question != "vs M0"][["question", "decade", "mean", "ci_lo", "ci_hi"]].round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--allrows", action="store_true")
    ap.add_argument("--arms", default=",".join(R.ARMS))
    a = ap.parse_args()
    main(a.allrows, a.arms.split(","))
