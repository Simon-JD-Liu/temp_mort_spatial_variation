#!/usr/bin/env python
"""M3 (UA-MLP, architecture fixed at 2 x 64, GELU, uncertainty-aware NLL, decade one-hot input)
for the climate and nonclimate input sets, tuned with the locked two-stage rule restricted to 2 x 64.

Grid = every 2 x 64 configuration the locked M3 tuning used: main grid (dropout 0/0.1/0.2 x L2
1e-5..1e-2 x lr 1e-3/3e-3 = 24) + the one-time extension (dropout 0.3/0.4 x L2 1e-4/1e-3, lr 3e-3 = 4).
    stage 1 : 28 configs x 5 folds x seed 0, rank by mean validation NLL (last epoch)
    stage 2 : top 8 x seeds 1, 2; choice = lowest mean validation NLL over 5 folds x 3 seeds
    final   : the choice with seeds 0-4 (seeds 0-2 reused from tuning, training is deterministic);
              OOF ensemble = mean of the 5 networks (as the locked M3)

Consistency check for the locked 43-covariate M3 (no new model is reported for it):
    the 5 top-8 configs of the 2 x 64 stage-1 ranking that never got seeds 1, 2 are run now, and
    the restricted rule is applied to the locked tuning results + these runs; one locked run
    (fold 1, seed 0) is repeated through this code path and must give the identical loss.

Outputs (ml_meta/data/uamr/info_complexity/):
    m3_tuning_runs.csv        one row per (input set, config, fold, seed): losses, diagnostics, seconds
    m3_tuning_summary.csv     per input set x config: stage-1 rank, stage-2 mean, chosen flag
    oof_m3_<set>.parquet      row, fips, decade, fold, seed, mu1..mu4 (5 seeds; ensemble = mean)
Per-run files go to _work/m3/ (resumable) and are deleted after consolidation.

Run: /opt/miniconda3/envs/uamr/bin/python -I ic_02_m3_tuning.py --workers 4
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
from ic_common import C, cv  # noqa: E402

NEW_SETS = ("climate", "nonclimate")
RUN_DIR = I.WORK_DIR / "m3"
KEYS = ["config_id", "depth", "width", "dropout", "l2", "lr_max", "epochs"]


def grid_2x64() -> dict[str, C.MLPConfig]:
    cfgs = [c for c in C.make_grid() + C.make_m3_extension() if (c.depth, c.width) == (2, 64)]
    assert len(cfgs) == 28
    return {c.config_id: c for c in cfgs}


GRID = grid_2x64()
_W = {}


def _init():
    import torch
    torch.set_num_threads(1)
    pool, rounds = I.load_pool_and_rounds()
    _W.update(pool=pool, rounds=rounds, sub={})


def _round(iset, k):
    if (iset, k) not in _W["sub"]:
        cols = I.set_columns(_W["pool"].feature_names, iset)
        _W["sub"][(iset, k)] = I.subset_round(_W["rounds"][k], cols)
    return _W["sub"][(iset, k)]


def run_path(iset, cid, k, seed) -> Path:
    return RUN_DIR / iset / f"{cid}__k{k}_s{seed}.npz"


def _task(t):
    from uamr.train import predict, train_mlp
    iset, cid, k, seed = t
    rnd, cfg = _round(iset, k), GRID[cid]
    model, psi, hist, sec = train_mlp("uamlp", cfg, rnd.train, rnd.val, psi_init=rnd.psi_null,
                                      psi_common=rnd.psi_null, seed=seed)
    last, best = hist.iloc[-1], hist.loc[hist["val_loss"].idxmin()]
    p = run_path(*t)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, val_idx=rnd.val_idx, mu=predict(model, rnd.val), psi=psi().detach().numpy(),
             train_loss=last["train_loss"], val_loss=last["val_loss"], val_nll_common=last["val_nll_common"],
             diag_best_epoch=int(best["epoch"]), diag_best_val_loss=best["val_loss"], seconds=sec,
             n_inputs=rnd.train.x.shape[1])
    return t, sec


def run_batch(tasks, workers, label):
    todo = [t for t in tasks if not run_path(*t).exists()]
    print(f"{time.ctime()} [{label}] {len(tasks)} runs, {len(todo)} to do", flush=True)
    if not todo:
        return
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(workers, len(todo)), initializer=_init) as p:
        for i, (t, sec) in enumerate(p.imap_unordered(_task, todo, chunksize=1), 1):
            if i % 10 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"{time.ctime()} [{label}] {i}/{len(todo)} last={t[0]} {t[1]} k{t[2]} s{t[3]} "
                      f"({sec:.0f}s) ETA {el / i * (len(todo) - i) / 60:.1f} min", flush=True)


def results(iset) -> pd.DataFrame:
    rows = []
    for f in sorted((RUN_DIR / iset).glob("*.npz")):
        cid, rest = f.stem.split("__")
        k, s = int(rest.split("_")[0][1:]), int(rest.split("_")[1][1:])
        z = np.load(f)
        cfg = GRID[cid]
        rows.append({"input_set": iset, "config_id": cid, "depth": cfg.depth, "width": cfg.width,
                     "dropout": cfg.dropout, "l2": cfg.l2, "lr_max": cfg.lr_max, "epochs": cfg.epochs,
                     "fold": k, "seed": s, **{c: float(z[c]) for c in
                     ("train_loss", "val_loss", "val_nll_common", "diag_best_epoch", "diag_best_val_loss",
                      "seconds")}, "n_inputs": int(z["n_inputs"])})
    return pd.DataFrame(rows)


def folds_seeds(cids, seeds, iset):
    return [(iset, c, k, s) for c in cids for k in range(1, C.N_FOLDS + 1) for s in seeds]


def candidates(res: pd.DataFrame):
    """Stage-1 summary (seed 0) and the stage-2 candidates (one architecture: just the top 8)."""
    s1 = cv.summarize_tuning(res[res.seed == 0])
    assert len(s1) == len(GRID), f"stage 1 incomplete: {len(s1)} of {len(GRID)} configs"
    return s1, cv.stage2_candidates(s1)


def choose(res: pd.DataFrame):
    """Restricted two-stage rule -> (stage-1 summary, stage-2 candidates, stage-2 summary, choice)."""
    s1, cand = candidates(res)
    s2 = cv.summarize_tuning(res[res.config_id.isin(cand) & res.seed.isin([0, 1, 2])])
    assert len(s2) == len(cand) and (s2["n_seeds"] == 3).all(), "stage 2 incomplete"
    return s1, cand, s2, s2["config_id"].iloc[0]


def main(workers):
    # ---- stage 1 for the new input sets ---------------------------------------------------
    run_batch([t for s in NEW_SETS for t in folds_seeds(GRID, (0,), s)], workers, "stage 1")

    # ---- stage 2 (+ the consistency runs for the locked 43-covariate M3) -------------------
    locked = cv.load_tuning_results("uamlp")
    locked = locked[(locked.depth == 2) & (locked.width == 64)].assign(input_set="all")
    s1_all = cv.summarize_tuning(locked[locked.seed == 0])
    top_all = cv.stage2_candidates(s1_all)
    have = set(locked.loc[locked.seed.isin([1, 2]), "config_id"])
    missing_all = [c for c in top_all if c not in have]
    tasks = folds_seeds(missing_all, (1, 2), "all") + [("all", C.FINAL_M3, 1, 0)]   # last = reproduction
    for s in NEW_SETS:
        _, cand = candidates(results(s))
        tasks += folds_seeds(cand, (1, 2), s)
    run_batch(tasks, workers, "stage 2")

    # ---- reproduction + restricted rule for the locked M3 ----------------------------------
    rep = results("all")
    is_rep = (rep.config_id == C.FINAL_M3) & (rep.fold == 1) & (rep.seed == 0)
    is_ref = (locked.config_id == C.FINAL_M3) & (locked.fold == 1) & (locked.seed == 0)
    r, ref = rep.loc[is_rep, "val_loss"].item(), locked.loc[is_ref, "val_loss"].item()
    print(f"reproduction of the locked M3 (fold 1, seed 0): |diff| = {abs(r - ref):.2e}", flush=True)
    assert abs(r - ref) < 1e-8
    all_res = pd.concat([locked, rep[~is_rep]], ignore_index=True)
    _, _, s2_all, choice_all = choose(all_res)
    print(f"restricted 2 x 64 rule on the locked 43-covariate tuning -> {choice_all} "
          f"(locked: {C.FINAL_M3}; {'SAME' if choice_all == C.FINAL_M3 else 'DIFFERENT'})", flush=True)

    # ---- final seeds 3, 4 of each choice -------------------------------------------------
    choice = {"all": choice_all}
    for s in NEW_SETS:
        choice[s] = choose(results(s))[3]
    run_batch([t for s in NEW_SETS for t in folds_seeds([choice[s]], (3, 4), s)], workers, "final seeds")
    consolidate(choice, all_res)


def consolidate(choice, all_res):
    pool = I.io_data.load_pool()
    runs, summ = [], []
    for s in (*NEW_SETS, "all"):
        res = all_res if s == "all" else results(s)
        runs.append(res)
        s1, cand, s2, ch = choose(res)
        t = s1[KEYS + ["rank", "val_loss", "val_loss_sd_folds", "diag_best_epoch_median"]].rename(
            columns={"rank": "stage1_rank", "val_loss": "stage1_val_nll", "val_loss_sd_folds": "stage1_sd_folds"})
        t = t.merge(s2[["config_id", "val_loss", "val_loss_sd_seeds"]].rename(
            columns={"val_loss": "stage2_val_nll", "val_loss_sd_seeds": "stage2_sd_seeds"}), how="left")
        summ.append(t.assign(input_set=s, stage2_candidate=t.config_id.isin(cand), chosen=t.config_id.eq(ch)))
    pd.concat(runs, ignore_index=True).to_csv(I.OUT_DIR / "m3_tuning_runs.csv", index=False)
    summ = pd.concat(summ, ignore_index=True)
    summ.to_csv(I.OUT_DIR / "m3_tuning_summary.csv", index=False)
    print(summ[summ.stage2_candidate][["input_set", "config_id", "stage1_rank", "stage1_val_nll",
                                        "stage2_val_nll", "chosen"]].round(4).to_string(index=False))

    for s in NEW_SETS:
        parts = []
        for k in range(1, C.N_FOLDS + 1):
            for seed in C.FINAL_SEEDS:
                z = np.load(run_path(s, choice[s], k, seed))
                idx = z["val_idx"]
                parts.append(pd.DataFrame({"row": idx, "fips": pool.fips[idx], "decade": pool.decade[idx],
                                           "fold": k, "seed": seed,
                                           **{f"mu{j + 1}": z["mu"][:, j] for j in range(C.DIM)}}))
        oof = pd.concat(parts, ignore_index=True).sort_values(["seed", "row"]).reset_index(drop=True)
        assert (oof.groupby("seed")["row"].apply(lambda r: r.is_unique and len(r) == len(pool))).all()
        oof.assign(config_id=choice[s]).to_parquet(I.OUT_DIR / f"oof_m3_{s}.parquet", index=False)
    shutil.rmtree(RUN_DIR)
    print(f"{time.ctime()} saved m3_tuning_runs.csv, m3_tuning_summary.csv, oof_m3_<set>.parquet; "
          f"removed {RUN_DIR}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    I.OUT_DIR.mkdir(parents=True, exist_ok=True)
    main(args.workers)
