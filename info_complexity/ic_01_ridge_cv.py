#!/usr/bin/env python
"""M1-ridge and M1-spline-ridge for the input sets, lambda_d by 5-fold CV (= notebook 02b protocol).

Designs run here (M1-ridge on all 43 covariates is the locked oof_m1r.parquet, reproduced exactly by
this code path, so it is not re-run):
    ridge  x climate, nonclimate
    spline x climate, nonclimate, all

Protocol, identical to 02b for every design:
  * round k: scaler, Model 0 (Psi start value psi_null), MMT_d and Gbar_d from the training folds
  * decade-specific penalised ML fit for every lambda in LAMBDAS (0 = unpenalised)
  * lambda_d = argmin over the grid of the 5-fold mean validation NLL (the fit's own Psi)
  * OOF prediction of every pool row at its decade's chosen lambda_d

Outputs (ml_meta/data/uamr/info_complexity/):
    ridge_cv_nll.csv            design x fold x decade x lambda: validation NLL, delta vs M0, fit diagnostics
    ridge_lambda_chosen.csv     chosen lambda_d per design (+ grid-edge flag, folds improved vs M0)
    oof_<model>_<set>.parquet   fips, decade, fold, mu1..mu4 at the chosen lambda_d
Per-task files go to _work/ridge/ (resumable) and are deleted after consolidation.

Run: /opt/miniconda3/envs/uamr/bin/python -I ic_01_ridge_cv.py --workers 4
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ic_common as I  # noqa: E402
from ic_common import C, cv, metareg  # noqa: E402

DESIGNS = [("spline", "all"), ("spline", "nonclimate"), ("ridge", "nonclimate"),
           ("spline", "climate"), ("ridge", "climate")]          # slowest first
TASK_DIR = I.WORK_DIR / "ridge"

_W = {}


def _init():
    import torch
    torch.set_num_threads(1)
    pool, rounds = I.load_pool_and_rounds()
    _W.update(pool=pool, rounds=rounds, cache={},
              gbar={k: cv.decade_curve_metrics(r.mmt) for k, r in rounds.items()})


def _design(model, iset, k, d):
    key = (model, iset, k, d)
    if key not in _W["cache"]:
        pool, rnd = _W["pool"], _W["rounds"][k]
        cols = I.set_columns(pool.feature_names, iset)
        tr, va = I.decade_rows(rnd, pool, d)
        if model == "ridge":
            Ztr, Zva, info = I.linear_design(pool, rnd, cols, tr), I.linear_design(pool, rnd, cols, va), {"linear": []}
        else:
            Ztr, Zva, info = I.spline_design(pool, cols, tr, va)
        _W["cache"] = {key: (tr, va, Ztr, Zva, info)}          # one design at a time per worker
    return _W["cache"][key]


def task_path(model, iset, k, d, li) -> Path:
    return TASK_DIR / f"{model}_{iset}_k{k}_d{d}_l{li:02d}.npz"


def _task(t):
    model, iset, k, d, li = t
    pool, rnd = _W["pool"], _W["rounds"][k]
    tr, va, Ztr, Zva, info = _design(model, iset, k, d)
    lam = float(I.LAMBDAS[li])
    t0 = time.perf_counter()
    f = metareg.fit_decade(pool.theta[tr], pool.V[tr], Ztr, psi_init=rnd.psi_null[d], ridge=lam,
                           Gbar=_W["gbar"][k][d])
    sec = time.perf_counter() - t0
    mu = Zva @ f.B
    z = np.zeros(len(va), dtype=int)
    v = metareg.nll_rows(pool.theta[va], mu, pool.V[va], f.Psi[None], z)
    v0 = metareg.nll_rows(pool.theta[va], np.repeat(rnd.mu0[d][None], len(va), 0), pool.V[va],
                          rnd.psi_null[d][None], z)
    np.savez(task_path(*t), va=va, mu=mu, val_nll=v.mean(), delta_vs_m0=(v - v0).mean(),
             n_iter=f.n_iter, grad_norm=f.grad_norm, seconds=sec, n_cols=Ztr.shape[1] - 1,
             n_linear_kept=len(info["linear"]))
    return t, sec


def run_tasks(workers: int):
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [(m, s, k, d, li) for m, s in DESIGNS for k in range(1, C.N_FOLDS + 1) for d in range(C.N_DECADES)
             for li in range(len(I.LAMBDAS))]
    todo = [t for t in tasks if not task_path(*t).exists()]
    print(f"{time.ctime()} ridge CV: {len(tasks)} fits, {len(todo)} to do, {workers} workers", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers, initializer=_init) as p:
        for i, (t, sec) in enumerate(p.imap_unordered(_task, todo, chunksize=1), 1):
            if i % 50 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"{time.ctime()} {i}/{len(todo)} last={t} ({sec:.1f}s) elapsed {el / 60:.1f} min, "
                      f"ETA {el / i * (len(todo) - i) / 60:.1f} min", flush=True)
    return tasks


def consolidate(tasks):
    pool = I.io_data.load_pool()
    rows, mus = [], {}
    for t in tasks:
        z = np.load(task_path(*t))
        model, iset, k, d, li = t
        rows.append({"model": model, "input_set": iset, "fold": k, "decade": C.DECADES[d],
                     "lambda": I.LAMBDAS[li], "val_nll": float(z["val_nll"]),
                     "delta_vs_m0": float(z["delta_vs_m0"]), "n_iter": int(z["n_iter"]),
                     "grad_norm": float(z["grad_norm"]), "seconds": float(z["seconds"]),
                     "n_cols": int(z["n_cols"]), "n_linear_kept": int(z["n_linear_kept"])})
        mus[t] = (z["va"], z["mu"])
    cvr = pd.DataFrame(rows)
    print("covariates kept linear in the spline designs (max over fits):",
          cvr.groupby(["model", "input_set"])["n_linear_kept"].max().to_dict())
    cvr.to_csv(I.OUT_DIR / "ridge_cv_nll.csv", index=False)

    curve = cvr.groupby(["model", "input_set", "decade", "lambda"], as_index=False)[["val_nll", "delta_vs_m0"]].mean()
    chosen = curve.loc[curve.groupby(["model", "input_set", "decade"])["val_nll"].idxmin()].copy()
    folds_better = (cvr.merge(chosen[["model", "input_set", "decade", "lambda"]])
                    .groupby(["model", "input_set", "decade"])["delta_vs_m0"].apply(lambda s: int((s < 0).sum()))
                    .rename("folds_better_than_m0_of_5").reset_index())
    chosen = chosen.merge(folds_better)
    chosen["grid_edge"] = chosen["lambda"].isin([I.LAMBDAS.min(), I.LAMBDAS.max()])
    chosen.to_csv(I.OUT_DIR / "ridge_lambda_chosen.csv", index=False)
    print(chosen.round(4).to_string(index=False))

    for model, iset in DESIGNS:
        mu_oof = np.full((len(pool), C.DIM), np.nan)
        for d, dec in enumerate(C.DECADES):
            lam = chosen.query("model == @model and input_set == @iset and decade == @dec")["lambda"].item()
            li = int(np.flatnonzero(I.LAMBDAS == lam)[0])
            for k in range(1, C.N_FOLDS + 1):
                va, mu = mus[(model, iset, k, d, li)]
                mu_oof[va] = mu
        assert not np.isnan(mu_oof).any()
        out = pd.DataFrame({"fips": pool.fips, "decade": pool.decade, "fold": pool.fold,
                            **{f"mu{j + 1}": mu_oof[:, j] for j in range(C.DIM)}})
        out.to_parquet(I.OUT_DIR / f"oof_{model}_{iset}.parquet", index=False)
    shutil.rmtree(TASK_DIR)
    print(f"{time.ctime()} saved ridge_cv_nll.csv, ridge_lambda_chosen.csv, oof_<model>_<set>.parquet; "
          f"removed {TASK_DIR}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    I.OUT_DIR.mkdir(parents=True, exist_ok=True)
    consolidate(run_tasks(args.workers))
