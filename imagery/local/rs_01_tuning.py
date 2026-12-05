#!/usr/bin/env python
"""M3 tuning + OOF for the four remote-sensing arms (development pool, 1990s-2010s, image-eligible rows).

Selection rule (the locked two-stage rule, applied per arm):
    stage 1 : every (config, k) x 5 folds x seed 0, rank by mean validation NLL (last epoch)
    stage 2 : top 8 x seeds 1, 2; choice = lowest mean validation NLL over 5 folds x 3 seeds
    final   : choice with seeds 3, 4 added -> 5-seed ensemble OOF (mean of predicted theta)
Same grid, same rows, same folds and same training protocol for tabular and RS arms; RS arms
additionally tune k (PCA components per season).

Outputs (ml_meta/images/data/):
    rs_tuning_runs.csv      one row per (arm, config, k, fold, seed): losses, seconds, n_inputs
    rs_tuning_summary.csv   per arm x (config, k): stage-1 rank / NLL, stage-2 NLL, chosen flag
    rs_oof_<arm>.parquet    row, fips, decade, fold, seed, mu1..mu4 of the chosen config (5 seeds)
    rs_rows.csv             the analysis rows (fips, decade, fold) and the eligibility counts
Per-run files: WORK_DIR/runs (resumable), deleted after consolidation.

Run: /opt/miniconda3/envs/uamr/bin/python -I rs_01_tuning.py --arms climate,all --workers 4
     (--no-eligibility runs the tabular arms on all kept-decade rows before the embeddings exist)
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
import rs_common as R  # noqa: E402
from rs_common import C, cv  # noqa: E402

RUN_DIR = R.WORK_DIR / "runs"          # runs_allrows under --no-eligibility (set_run_dir)
GRID = R.grid()
_W = {}


def set_run_dir(use_elig):
    """Eligibility-restricted and all-row runs never share a folder (also set in spawned workers)."""
    global RUN_DIR
    RUN_DIR = R.WORK_DIR / ("runs" if use_elig else "runs_allrows")


def _init(use_elig):
    import torch
    set_run_dir(use_elig)
    torch.set_num_threads(1)
    pool = R.io_data.load_pool()
    rounds = cv.build_all_rounds(pool, use_cache=True)
    E, elig = (R.load_embeddings(pool) if use_elig else (None, None))
    _W.update(pool=pool, rounds=rounds, E=E, rows=R.analysis_rows(pool, elig), cache={})


def _round(arm, k_pca, fold):
    key = (arm, k_pca, fold)
    if key not in _W["cache"]:
        _W["cache"][key] = R.round_for_arm(_W["rounds"][fold], _W["pool"], arm, _W["rows"],
                                           _W["E"], k_pca if R.uses_rs(arm) else None)
    return _W["cache"][key]


def run_path(arm, cid, k_pca, fold, seed) -> Path:
    return RUN_DIR / arm / f"{cid}__k{k_pca}__f{fold}_s{seed}.npz"


def _task(t):
    from uamr.train import predict, train_mlp
    arm, cid, k_pca, fold, seed = t
    rnd, cfg = _round(arm, k_pca, fold), GRID[cid]
    model, psi, hist, sec = train_mlp("uamlp", cfg, rnd.train, rnd.val, psi_init=rnd.psi_null,
                                      psi_common=rnd.psi_null, seed=seed)
    last = hist.iloc[-1]
    p = run_path(*t)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, val_idx=rnd.val_idx, mu=predict(model, rnd.val), train_loss=last["train_loss"],
             val_loss=last["val_loss"], val_nll_common=last["val_nll_common"], seconds=sec,
             n_inputs=rnd.train.x.shape[1], n_train=len(rnd.train_idx), n_val=len(rnd.val_idx))
    return t, sec


def run_batch(tasks, workers, label, use_elig):
    todo = [t for t in tasks if not run_path(*t).exists()]
    print(f"{time.ctime()} [{label}] {len(tasks)} runs, {len(todo)} to do", flush=True)
    if not todo:
        return
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(workers, len(todo)), initializer=_init, initargs=(use_elig,)) as p:
        for i, (t, sec) in enumerate(p.imap_unordered(_task, todo, chunksize=1), 1):
            if i % 20 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"{time.ctime()} [{label}] {i}/{len(todo)} ({sec:.0f}s/run) "
                      f"ETA {el / i * (len(todo) - i) / 60:.1f} min", flush=True)


def results(arm) -> pd.DataFrame:
    rows = []
    for f in sorted((RUN_DIR / arm).glob("*.npz")):
        cid, kk, fs = f.stem.split("__")
        fold, seed = int(fs.split("_")[0][1:]), int(fs.split("_")[1][1:])
        z = np.load(f)
        cfg = GRID[cid]
        rows.append({"arm": arm, "config_id": cid, "k_pca": int(kk[1:]), "cfg_key": f"{cid}|{kk}",
                     "depth": cfg.depth, "width": cfg.width, "dropout": cfg.dropout, "l2": cfg.l2,
                     "fold": fold, "seed": seed, **{c: float(z[c]) for c in
                     ("train_loss", "val_loss", "val_nll_common", "seconds")},
                     "n_inputs": int(z["n_inputs"]), "n_train": int(z["n_train"]), "n_val": int(z["n_val"])})
    return pd.DataFrame(rows)


def summarize(res):
    g = res.groupby("cfg_key")
    s = pd.DataFrame({"val_loss": g["val_loss"].mean(), "n_runs": g.size(),
                      "val_loss_sd_folds": res.groupby(["cfg_key", "fold"])["val_loss"].mean()
                      .groupby("cfg_key").std()}).reset_index()
    return s.sort_values("val_loss").reset_index(drop=True).assign(rank=lambda d: np.arange(1, len(d) + 1))


def stage1(res, arm):
    """Locked rule: stage-2 candidates = top 8 + the best configuration of each depth x width."""
    s1 = summarize(res[res.seed == 0])
    n_cfg = len(R.configs_for(arm))
    assert len(s1) == n_cfg and (s1.n_runs == C.N_FOLDS).all(), f"{arm}: stage 1 incomplete"
    arch = s1.cfg_key.map(lambda k: (GRID[k.split("|")[0]].depth, GRID[k.split("|")[0]].width))
    best_arch = s1.groupby(arch, sort=False).head(1).cfg_key
    cand = list(dict.fromkeys(list(s1.cfg_key.head(C.STAGE2_TOP_N)) + list(best_arch)))
    return s1, cand


def choose(res, arm):
    s1, cand = stage1(res, arm)
    s2 = summarize(res[res.cfg_key.isin(cand) & res.seed.isin([0, 1, 2])])
    assert (s2.n_runs == 3 * C.N_FOLDS).all(), f"{arm}: stage 2 incomplete"
    return s1, cand, s2, s2.cfg_key.iloc[0]


def tasks_for(arm, keys, seeds):
    return [(arm, k.split("|")[0], int(k.split("|")[1][1:]), f, s)
            for k in keys for f in range(1, C.N_FOLDS + 1) for s in seeds]


def main(arms, workers, use_elig):
    all_keys = {a: [f"{c}|k{k}" for c, k in R.configs_for(a)] for a in arms}
    run_batch([t for a in arms for t in tasks_for(a, all_keys[a], (0,))], workers, "stage 1", use_elig)
    run_batch([t for a in arms for t in tasks_for(a, stage1(results(a), a)[1], (1, 2))], workers, "stage 2", use_elig)
    choice = {a: choose(results(a), a)[3] for a in arms}
    run_batch([t for a in arms for t in tasks_for(a, [choice[a]], (3, 4))], workers, "final seeds", use_elig)
    consolidate(arms, choice, use_elig)


def consolidate(arms, choice, use_elig):
    pool = R.io_data.load_pool()
    E, elig = (R.load_embeddings(pool) if use_elig else (None, None))
    rows = R.analysis_rows(pool, elig)
    tag = "" if use_elig else "_allrows"
    R.OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"fips": pool.fips[rows], "decade": np.asarray(C.DECADES)[pool.decade[rows]],
                  "fold": pool.fold[rows]}).to_csv(R.OUT_DIR / f"rs_rows{tag}.csv", index=False)
    runs, summ = [], []
    for a in arms:
        res = results(a)
        runs.append(res)
        s1, cand, s2, ch = choose(res, a)
        t = s1.rename(columns={"rank": "stage1_rank", "val_loss": "stage1_val_nll", "val_loss_sd_folds": "stage1_sd_folds"})
        t = t.merge(s2[["cfg_key", "val_loss"]].rename(columns={"val_loss": "stage2_val_nll"}), how="left")
        summ.append(t.assign(arm=a, stage2_candidate=t.cfg_key.isin(cand), chosen=t.cfg_key.eq(ch)))
        parts = []
        cid, kk = ch.split("|")
        for f in range(1, C.N_FOLDS + 1):
            for seed in C.FINAL_SEEDS:
                z = np.load(run_path(a, cid, int(kk[1:]), f, seed))
                idx = z["val_idx"]
                parts.append(pd.DataFrame({"row": idx, "fips": pool.fips[idx], "decade": pool.decade[idx],
                                           "fold": f, "seed": seed,
                                           **{f"mu{j + 1}": z["mu"][:, j] for j in range(C.DIM)}}))
        oof = pd.concat(parts, ignore_index=True).sort_values(["seed", "row"]).reset_index(drop=True)
        n_rows = int(rows.sum())
        assert (oof.groupby("seed")["row"].apply(lambda r: r.is_unique and len(r) == n_rows)).all()
        oof.assign(config_id=cid, k_pca=int(kk[1:])).to_parquet(R.OUT_DIR / f"rs_oof_{a}{tag}.parquet", index=False)
    pd.concat(runs, ignore_index=True).to_csv(R.OUT_DIR / f"rs_tuning_runs{tag}_{'_'.join(arms)}.csv", index=False)
    summ = pd.concat(summ, ignore_index=True)
    summ.to_csv(R.OUT_DIR / f"rs_tuning_summary{tag}_{'_'.join(arms)}.csv", index=False)
    print(summ[summ.stage2_candidate][["arm", "cfg_key", "stage1_rank", "stage1_val_nll", "stage2_val_nll",
                                       "chosen"]].round(4).to_string(index=False))
    print(f"analysis rows: {int(rows.sum())} (decades {[C.DECADES[d] for d in R.KEEP_DECADES]})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(R.ARMS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-eligibility", action="store_true")
    ap.add_argument("--keep-runs", action="store_true")
    a = ap.parse_args()
    arms = a.arms.split(",")
    if a.no_eligibility:
        assert not any(R.uses_rs(x) for x in arms), "RS arms need the embeddings"
    set_run_dir(not a.no_eligibility)
    main(arms, a.workers, not a.no_eligibility)
