#!/usr/bin/env python
"""How much of the Landsat-Prithvi information is already in the 43 county covariates (and vice versa)?

No mortality outcome, theta or V is used: only the public covariate table (read_X), the EA folds and the
county-decade-season embeddings, on the same 7,707 analysis rows (rs_rows.csv) and the same 5 folds.
Everything is out-of-fold: preprocessing (within-decade centring, scaling, PCA) and the regressions are
fitted on the 4 training folds and applied to the held-out fold.

Direction 1 (tabular -> image; "does the imagery contain information the covariates do not?")
    targets : the first 32 PCA scores per season (and all 768 standardized dimensions per season)
    inputs  : 43 covariates (uamr log/z-scaling, centred within decade)
    models  : ridge (linear, LOO-chosen penalty) and, for the first 8 PCs per season, a small MLP (nonlinear)
    summary : variance-weighted OOF R2 over PCs 1-8 (what the chosen M3 arms used), PCs 1-32, all 768
Direction 2 (image -> tabular; "which county characteristics can the imagery see?")
    targets : each of the 43 covariates (centred within decade)
    inputs  : PCA scores, k = 8 or 32 per season (both seasons)
    model   : ridge; OOF R2 per covariate, summarized by dictionary module
Outputs (ml_meta/images/data/): rs_redundancy_tab2img.csv, rs_redundancy_img2tab.csv, rs_redundancy_summary.csv
Run: /opt/miniconda3/envs/uamr/bin/python -I rs_04_redundancy.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rs_common as R  # noqa: E402
from rs_common import C, io_data  # noqa: E402
from uamr.features import FeatureScaler  # noqa: E402

ALPHAS = np.logspace(-3, 4, 15)
K_MAX = 32


class RidgeLOO:
    """Ridge with intercept; one penalty for all outputs chosen by exact leave-one-out error
    (the closed form sklearn's RidgeCV uses by default). numpy only (the locked uamr env has no sklearn)."""

    def fit(self, X, Y):
        self.xm, self.ym = X.mean(0), Y.mean(0)
        Xc, Yc = X - self.xm, Y - self.ym
        U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        UtY = U.T @ Yc
        best = None
        for a in ALPHAS:
            f = s ** 2 / (s ** 2 + a)
            fit = U @ (f[:, None] * UtY)
            h = (U ** 2) @ f
            loo = (((Yc - fit) / (1 - h)[:, None]) ** 2).sum()
            if best is None or loo < best[0]:
                best = (loo, a)
        self.alpha = best[1]
        self.coef = Vt.T @ ((s / (s ** 2 + self.alpha))[:, None] * UtY)
        return self

    def predict(self, X):
        return (X - self.xm) @ self.coef + self.ym


def mlp_fit_predict(Xtr, Ytr, Xva, seed=0, epochs=600):
    """Small nonlinear regressor (43 -> 64 -> 64 -> m, GELU, dropout 0.1, weight decay 1e-4), full batch."""
    torch.manual_seed(seed)
    xt, yt = torch.as_tensor(Xtr, dtype=torch.float32), torch.as_tensor(Ytr, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(xt.shape[1], 64), torch.nn.GELU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(64, 64), torch.nn.GELU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(64, yt.shape[1]))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((net(xt) - yt) ** 2).mean()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        return net(torch.as_tensor(Xva, dtype=torch.float32)).numpy()


def within_decade(Xtr, Xva, dtr, dva):
    """Centre by the training rows' decade means, scale by the training SD (of the centred data)."""
    mu = {d: Xtr[dtr == d].mean(0) for d in np.unique(dtr)}
    Ctr = Xtr - np.stack([mu[d] for d in dtr])
    Cva = Xva - np.stack([mu[d] for d in dva])
    sd = Ctr.std(0)
    sd[sd == 0] = 1.0
    return Ctr / sd, Cva / sd


def r2(y, yhat, w=None):
    """Variance-weighted OOF R2 over the columns of y (single column -> ordinary R2)."""
    y, yhat = np.atleast_2d(y.T).T, np.atleast_2d(yhat.T).T
    return 1 - ((y - yhat) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()


def main():
    rows = pd.read_csv(R.OUT_DIR / "rs_rows.csv", dtype={"fips": str})
    names = io_data.feature_names()
    X = rows.merge(io_data.read_X(), on=["fips", "decade"], how="left", validate="one_to_one")
    assert len(X) == len(rows) == 7707 and not X[names].isna().any().any()
    emb = pd.read_parquet(R.EMB_PATH)
    cols = [c for c in emb.columns if c.startswith("e") and c[1:].isdigit()]
    E = {s: rows.merge(emb[emb.season == s], on=["fips", "decade"], how="left", validate="one_to_one")[cols]
         .to_numpy(np.float64) for s in R.SEASONS}
    assert all(np.isfinite(v).all() for v in E.values())
    dec = rows.decade.to_numpy()
    fold = rows.fold.to_numpy()
    module = pd.read_csv(C.DICT_PATH).set_index("column").loc[names, "module"].to_numpy()

    n = len(rows)
    oof_pc = {s: np.zeros((n, K_MAX)) for s in R.SEASONS}          # held-out PC scores (targets)
    hat_lin = {s: np.zeros((n, K_MAX)) for s in R.SEASONS}         # predicted from tabular, ridge
    hat_gbm = {s: np.zeros((n, 8)) for s in R.SEASONS}             # predicted from tabular, boosting
    full_sse = {s: 0.0 for s in R.SEASONS}
    full_sst = {s: 0.0 for s in R.SEASONS}
    oof_x = np.zeros((n, len(names)))
    hat_x = {k: np.zeros((n, len(names))) for k in (8, 32)}

    for k in range(1, C.N_FOLDS + 1):
        tr, va = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        sc = FeatureScaler(names).fit(X.loc[tr, names].to_numpy())
        Ztr, Zva = within_decade(sc.transform_covariates(X.loc[tr, names].to_numpy()),
                                 sc.transform_covariates(X.loc[va, names].to_numpy()), dec[tr], dec[va])
        oof_x[va] = Zva
        P_tr, P_va = [], []
        for s in R.SEASONS:
            Etr, Eva = within_decade(E[s][tr], E[s][va], dec[tr], dec[va])
            _, _, Vt = np.linalg.svd(Etr, full_matrices=False)
            W = Vt[:K_MAX].T
            Str, Sva = Etr @ W, Eva @ W
            ssd = Str.std(0)
            Str, Sva = Str / ssd, Sva / ssd
            P_tr.append(Str); P_va.append(Sva)
            oof_pc[s][va] = Sva
            # direction 1: tabular -> PCs (ridge) and -> PCs 1-8 (boosting); -> all 768 dims (ridge)
            m = RidgeLOO().fit(Ztr, Str)
            hat_lin[s][va] = m.predict(Zva)
            hat_gbm[s][va] = mlp_fit_predict(Ztr, Str[:, :8], Zva)
            mf = RidgeLOO().fit(Ztr, Etr)
            full_sse[s] += float(((Eva - mf.predict(Zva)) ** 2).sum())
            full_sst[s] += float(((Eva - Eva.mean(0)) ** 2).sum())
        # direction 2: image PCs -> each covariate
        for kk in (8, 32):
            Itr = np.hstack([p[:, :kk] for p in P_tr])
            Iva = np.hstack([p[:, :kk] for p in P_va])
            hat_x[kk][va] = np.column_stack([RidgeLOO().fit(Itr, Ztr[:, [i]]).predict(Iva)[:, 0]
                                             for i in range(Ztr.shape[1])])
        print(f"fold {k} done", flush=True)

    # ---- tables ------------------------------------------------------------------------------
    t1 = []
    for s in R.SEASONS:
        for j in range(K_MAX):
            t1.append({"season": s, "pc": j + 1, "r2_ridge": r2(oof_pc[s][:, j], hat_lin[s][:, j]),
                       "r2_mlp": r2(oof_pc[s][:, j], hat_gbm[s][:, j]) if j < 8 else np.nan})
    t1 = pd.DataFrame(t1)
    t1.to_csv(R.OUT_DIR / "rs_redundancy_tab2img.csv", index=False)
    t2 = pd.DataFrame({"covariate": names, "module": module,
                       "r2_img_k8": [r2(oof_x[:, i], hat_x[8][:, i]) for i in range(len(names))],
                       "r2_img_k32": [r2(oof_x[:, i], hat_x[32][:, i]) for i in range(len(names))]})
    t2.to_csv(R.OUT_DIR / "rs_redundancy_img2tab.csv", index=False)

    summ = []
    for s in R.SEASONS:
        summ += [{"direction": "tabular -> image", "season": s, "target": "PCs 1-8 (variance-weighted)",
                  "model": "ridge", "r2": r2(oof_pc[s][:, :8], hat_lin[s][:, :8])},
                 {"direction": "tabular -> image", "season": s, "target": "PCs 1-8 (variance-weighted)",
                  "model": "MLP (nonlinear)", "r2": r2(oof_pc[s][:, :8], hat_gbm[s])},
                 {"direction": "tabular -> image", "season": s, "target": "PCs 1-32 (variance-weighted)",
                  "model": "ridge", "r2": r2(oof_pc[s], hat_lin[s])},
                 {"direction": "tabular -> image", "season": s, "target": "all 768 dims (total variance)",
                  "model": "ridge", "r2": 1 - full_sse[s] / full_sst[s]}]
    for kk in (8, 32):
        g = t2.groupby("module")[f"r2_img_k{kk}"].median()
        for mod, v in g.items():
            summ.append({"direction": "image -> tabular", "season": "both", "target": f"median over module '{mod}'",
                         "model": f"ridge, k={kk}/season", "r2": v})
    summ = pd.DataFrame(summ)
    summ.to_csv(R.OUT_DIR / "rs_redundancy_summary.csv", index=False)

    pd.set_option("display.width", 200)
    print(summ.round(3).to_string(index=False))
    print("\nTabular -> image, first 8 PCs:")
    print(t1[t1.pc <= 8].round(3).to_string(index=False))
    print("\nImage -> tabular, per covariate (sorted):")
    print(t2.sort_values("r2_img_k32", ascending=False).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
