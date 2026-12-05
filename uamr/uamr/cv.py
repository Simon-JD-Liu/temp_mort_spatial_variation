"""Cross-validation rounds inside the development pool, tuning runs and benchmarks.

A *round* k (k = 1..5) trains on the 4 folds != k and validates on fold k.
Round k = 0 is the FINAL fit on the whole development pool (no validation rows).

Everything that is estimated from data in a round is estimated on that round's
training rows only (no leakage into the validation fold):
    * FeatureScaler (log + z-score statistics)
    * Model 0 by decade  ->  mu_d, Psi_null_d, and the round's MMT_d
      (MMT_d is searched inside the decade pooled P1-P99, which uses temperature only)
    * the curve metric G_i of Model 2 uses that round's MMT_d
Rounds are cached in RUNS_DIR/rounds/round{k}.npz so that parallel workers and
later notebooks reuse exactly the same objects.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C
from .basis import curve_metric, mmt_of
from .features import FeatureScaler
from .io_data import MetaData, load_pool, read_pooled_quantiles
from .metareg import fit_by_decade, psi_stack
from .train import TensorData, predict, to_tensors, train_mlp

ROUND_DIR = C.RUNS_DIR / "rounds"


@dataclass
class Round:
    k: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    scaler: FeatureScaler
    mu0: np.ndarray          # (5, 4) Model 0 decade means (training rows)
    psi_null: np.ndarray     # (5, 4, 4) Model 0 Psi (training rows)
    m0_nll: np.ndarray       # (5,) Model 0 mean NLL per decade (training rows)
    mmt: np.ndarray          # (5,) this round's MMT_d
    train: TensorData
    val: TensorData | None


def _tensors(pool: MetaData, idx, scaler, mmt) -> TensorData:
    sub = pool.subset(idx)
    G = curve_metric(sub.p01, sub.p99, mmt[sub.decade])
    return to_tensors(scaler.transform(sub.X, sub.decade), sub.decade, sub.theta, sub.V, G)


def fit_model0(pool: MetaData, idx):
    """Model 0 (decade mean + Psi) on rows idx -> (mu0 (5,4), psi (5,4,4), nll (5,), fits)."""
    sub = pool.subset(idx)
    fits = fit_by_decade(sub.theta, sub.V, sub.decade, Z=np.ones((len(sub), 1)))
    mu0 = np.stack([f.B[0] for f in fits])
    return mu0, psi_stack(fits), np.array([f.nll_mean for f in fits]), fits


def decade_mmt(mu0: np.ndarray) -> np.ndarray:
    """MMT_d = argmin of the Model 0 pooled ER curve inside the decade pooled P1-P99."""
    q = read_pooled_quantiles()
    return np.array([mmt_of(mu0[d], q.loc[dec, "pooled_p01_c"], q.loc[dec, "pooled_p99_c"])
                     for d, dec in enumerate(C.DECADES)])


def build_round(pool: MetaData, k: int, use_cache: bool = True) -> Round:
    """Prepare (or load from cache) round k. k = 0 means the whole pool, no validation."""
    ROUND_DIR.mkdir(parents=True, exist_ok=True)
    path = ROUND_DIR / f"round{k}.npz"
    train_idx = np.flatnonzero(pool.fold != k) if k > 0 else np.arange(len(pool))
    val_idx = np.flatnonzero(pool.fold == k) if k > 0 else np.array([], dtype=int)
    scaler = FeatureScaler(pool.feature_names).fit(pool.X[train_idx])
    if use_cache and path.exists():
        z = np.load(path)
        assert np.array_equal(z["train_idx"], train_idx), f"cached round {k} does not match the folds"
        mu0, psi_null, m0_nll, mmt = z["mu0"], z["psi_null"], z["m0_nll"], z["mmt"]
    else:
        mu0, psi_null, m0_nll, _ = fit_model0(pool, train_idx)
        mmt = decade_mmt(mu0)
        np.savez(path, train_idx=train_idx, val_idx=val_idx, mu0=mu0, psi_null=psi_null,
                 m0_nll=m0_nll, mmt=mmt)
    train = _tensors(pool, train_idx, scaler, mmt)
    val = _tensors(pool, val_idx, scaler, mmt) if len(val_idx) else None
    return Round(k, train_idx, val_idx, scaler, mu0, psi_null, m0_nll, mmt, train, val)


def decade_curve_metrics(mmt: np.ndarray) -> np.ndarray:
    """Gbar_d (5, 4, 4): coverage-weighted mean of c~(T) c~(T)' over the decade pooled P1-P99,
    c~ relative to MMT_d. Used as the ridge penalty metric of M1-ridge (temperature only)."""
    from .basis import centered_basis
    from .evaluate import decade_grid_and_weights
    from .io_data import read_coverage
    cov, pq = read_coverage(), read_pooled_quantiles()
    out = []
    for d, dec in enumerate(C.DECADES):
        T, w = decade_grid_and_weights(cov, pq, dec)
        B = centered_basis(T, mmt[d])
        out.append(np.einsum("t,ti,tj->ij", w, B, B) / w.sum())
    return np.stack(out)


def build_all_rounds(pool: MetaData | None = None, use_cache: bool = True) -> dict[int, Round]:
    pool = load_pool() if pool is None else pool
    return {k: build_round(pool, k, use_cache) for k in range(1, C.N_FOLDS + 1)}


# --------------------------------------------------------------------------------------
# Tuning runs
# --------------------------------------------------------------------------------------
def run_one(kind: str, cfg: C.MLPConfig, rnd: Round, seed: int, n_threads: int | None = None):
    """Train one (config, round, seed). Returns (result dict, history DataFrame).

    The reported losses are those of the LAST epoch (the model we keep). The best validation
    epoch is stored only as a diagnostic (how much an early stop would have changed).
    """
    _, _, hist, sec = train_mlp(kind, cfg, rnd.train, rnd.val,
                                psi_init=rnd.psi_null if kind == "uamlp" else None,
                                psi_common=rnd.psi_null, seed=seed, n_threads=n_threads)
    last = hist.iloc[-1]
    best = hist.loc[hist["val_loss"].idxmin()]
    res = {"kind": kind, "config_id": cfg.config_id, **cfg.__dict__, "fold": rnd.k, "seed": seed,
           "train_loss": last["train_loss"], "val_loss": last["val_loss"],
           "val_nll_common": last.get("val_nll_common", np.nan),
           "diag_best_epoch": int(best["epoch"]), "diag_best_val_loss": best["val_loss"],
           "diag_best_val_nll_common": hist["val_nll_common"].min() if "val_nll_common" in hist else np.nan,
           "seconds": sec}
    hist = hist.assign(kind=kind, config_id=cfg.config_id, fold=rnd.k, seed=seed)
    return res, hist


def run_config(kind: str, cfg: C.MLPConfig, rounds: dict[int, Round], seeds=(0, 1, 2),
               n_threads: int | None = None):
    """All rounds x seeds for one configuration -> (results DataFrame, histories DataFrame)."""
    out, hists = [], []
    for k, rnd in rounds.items():
        for s in seeds:
            r, h = run_one(kind, cfg, rnd, s, n_threads)
            out.append(r)
            hists.append(h)
    return pd.DataFrame(out), pd.concat(hists, ignore_index=True)


# --------------------------------------------------------------------------------------
# Parallel execution (used by the benchmark and by run_tuning.py)
# --------------------------------------------------------------------------------------
_WORKER_ROUNDS: dict[int, Round] | None = None


def _worker_init(n_threads: int = 1):
    """Each worker process: 1 torch thread, rounds rebuilt once from the cache."""
    import torch
    torch.set_num_threads(n_threads)
    global _WORKER_ROUNDS
    _WORKER_ROUNDS = build_all_rounds(use_cache=True)


def _worker_task(task):
    kind, cfg, k, seed = task
    return run_one(kind, cfg, _WORKER_ROUNDS[k], seed)


def run_parallel(tasks, n_workers: int):
    """tasks = [(kind, cfg, fold, seed), ...]  ->  list of (result, history)."""
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_workers, initializer=_worker_init) as pool:
        return pool.map(_worker_task, tasks, chunksize=1)


# --------------------------------------------------------------------------------------
# Out-of-fold (OOF) predictions of one network configuration
# --------------------------------------------------------------------------------------
OOF_DIR = C.RUNS_DIR / "oof"


def run_one_predict(kind: str, cfg: C.MLPConfig, rnd: Round, seed: int, n_threads: int | None = None) -> dict:
    """Same training as run_one, but also returns the validation-fold predictions of the
    epoch-1000 model. Its val_loss must equal the tuning run of the same (config, fold, seed)."""
    model, psi, hist, sec = train_mlp(kind, cfg, rnd.train, rnd.val,
                                      psi_init=rnd.psi_null if kind == "uamlp" else None,
                                      psi_common=rnd.psi_null, seed=seed, n_threads=n_threads)
    return {"fold": rnd.k, "seed": seed, "val_idx": rnd.val_idx, "mu": predict(model, rnd.val),
            "psi": None if psi is None else psi().detach().numpy(),
            "val_loss": float(hist["val_loss"].iloc[-1]), "seconds": sec}


def _worker_task_predict(task):
    kind, cfg, k, seed = task
    return run_one_predict(kind, cfg, _WORKER_ROUNDS[k], seed)


def oof_predictions(kind: str, cfg: C.MLPConfig, pool: MetaData, name: str, seeds=(0,),
                    n_workers: int = 2, use_cache: bool = True):
    """OOF mean predictions for every development-pool row: each row is predicted by the round
    whose training folds did not contain it (epoch-1000 model).

    Returns (oof, runs):
      oof  : one row per (pool row, seed) with fips, decade, fold, seed, mu1..mu4
      runs : one row per (fold, seed) with the validation loss and seconds (reproduction check)
    Cached as RUNS_DIR/oof/oof_<name>.parquet and oof_<name>_runs.csv; the cache is used only if
    it was produced by the same configuration and seeds.
    """
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    f_oof, f_runs = OOF_DIR / f"oof_{name}.parquet", OOF_DIR / f"oof_{name}_runs.csv"
    if use_cache and f_oof.exists() and f_runs.exists():
        runs = pd.read_csv(f_runs)
        if (runs["config_id"] == cfg.config_id).all() and set(runs["seed"]) == set(seeds):
            return pd.read_parquet(f_oof), runs

    import multiprocessing as mp
    tasks = [(kind, cfg, k, s) for k in range(1, C.N_FOLDS + 1) for s in seeds]
    with mp.get_context("spawn").Pool(n_workers, initializer=_worker_init) as p:
        out = p.map(_worker_task_predict, tasks, chunksize=1)

    parts, runs = [], []
    for o in out:
        idx = o["val_idx"]
        parts.append(pd.DataFrame({"row": idx, "fips": pool.fips[idx], "decade": pool.decade[idx],
                                   "fold": o["fold"], "seed": o["seed"],
                                   **{f"mu{j + 1}": o["mu"][:, j] for j in range(C.DIM)}}))
        runs.append({"kind": kind, "config_id": cfg.config_id, "fold": o["fold"], "seed": o["seed"],
                     "val_loss": o["val_loss"], "seconds": o["seconds"]})
    oof = pd.concat(parts, ignore_index=True).sort_values(["seed", "row"]).reset_index(drop=True)
    runs = pd.DataFrame(runs).sort_values(["seed", "fold"]).reset_index(drop=True)
    # every pool row exactly once per seed
    assert (oof.groupby("seed")["row"].apply(lambda r: r.is_unique and len(r) == len(pool))).all()
    oof.to_parquet(f_oof, index=False)
    runs.to_csv(f_runs, index=False)
    return oof, runs


def benchmark_serial(kind: str, cfgs, rnd: Round, seed: int = 0, n_threads=(1,)) -> pd.DataFrame:
    """Seconds per single training run for each config and torch thread count."""
    rows = []
    for nt in n_threads:
        for cfg in cfgs:
            res, _ = run_one(kind, cfg, rnd, seed, n_threads=nt)
            rows.append({"kind": kind, "config_id": cfg.config_id, "depth": cfg.depth,
                         "width": cfg.width, "epochs": cfg.epochs, "torch_threads": nt,
                         "seconds": res["seconds"], "val_loss": res["val_loss"]})
    return pd.DataFrame(rows)


def benchmark_parallel(kind: str, cfg: C.MLPConfig, n_runs: int, n_workers: int) -> dict:
    """Wall-clock for n_runs identical-size runs spread over n_workers processes."""
    tasks = [(kind, cfg, 1 + (i % C.N_FOLDS), i) for i in range(n_runs)]
    t0 = time.perf_counter()
    out = run_parallel(tasks, n_workers)
    wall = time.perf_counter() - t0
    per_run = np.mean([r["seconds"] for r, _ in out])
    return {"kind": kind, "config_id": cfg.config_id, "n_runs": n_runs, "n_workers": n_workers,
            "wall_seconds": wall, "mean_run_seconds_in_worker": per_run,
            "runs_per_minute": 60 * n_runs / wall}


def tuning_folder(grid_name: str) -> "Path":
    """Output folder of run_tuning.py: 'mlp' (M2), 'uamlp' (M3), 'uamlp_linear' (M3-linear)."""
    return C.RUNS_DIR / "tuning" / grid_name


def load_tuning_results(grid_name: str) -> pd.DataFrame:
    """All finished per-configuration result files of run_tuning.py (empty if none)."""
    folder = tuning_folder(grid_name)
    files = sorted(folder.glob("*.csv")) if folder.exists() else []
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def load_tuning_histories(grid_name: str, config_ids=None) -> pd.DataFrame:
    folder = tuning_folder(grid_name)
    files = sorted(folder.glob("*_history.parquet"))
    if config_ids is not None:
        files = [f for f in files if f.name.split("__seeds")[0] in set(config_ids)]
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def summarize_tuning(res: pd.DataFrame) -> pd.DataFrame:
    """Per configuration (losses of the LAST epoch):

    val_loss           mean over folds of the seed-averaged validation loss  <- ranking criterion
    val_loss_sd_folds  SD across the 5 folds of the seed-averaged loss  (regional variation)
    val_loss_sd_seeds  mean over folds of the SD across seeds           (initialisation variation)
    diag_*             best-epoch diagnostics (not used for selection)
    Only configurations with all 5 folds are ranked.
    """
    keys = ["config_id", "depth", "width", "dropout", "l2", "lr_max", "epochs"]
    cols = ["train_loss", "val_loss", "val_nll_common", "diag_best_epoch", "diag_best_val_loss"]
    by_fold = res.groupby(keys + ["fold"]).agg(
        **{c: (c, "mean") for c in cols}, seed_sd=("val_loss", "std"), n_seeds=("seed", "nunique")).reset_index()
    out = by_fold.groupby(keys).agg(
        n_folds=("fold", "nunique"), n_seeds=("n_seeds", "min"),
        train_loss=("train_loss", "mean"), val_loss=("val_loss", "mean"),
        val_loss_sd_folds=("val_loss", "std"), val_loss_sd_seeds=("seed_sd", "mean"),
        val_nll_common=("val_nll_common", "mean"),
        diag_best_epoch_median=("diag_best_epoch", "median"),
        diag_best_val_loss=("diag_best_val_loss", "mean")).reset_index()
    out = out[out["n_folds"] == C.N_FOLDS].sort_values("val_loss").reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def stage2_candidates(summary_stage1: pd.DataFrame, top_n: int = C.STAGE2_TOP_N) -> list[str]:
    """Pre-specified stage-2 rule: the top_n configurations by mean validation loss, plus the best
    configuration of every architecture (depth x width) not already among them."""
    top = summary_stage1.head(top_n)["config_id"].tolist()
    best_arch = summary_stage1.sort_values("val_loss").groupby(["depth", "width"]).head(1)["config_id"].tolist()
    return top + [c for c in best_arch if c not in top]


def cpu_counts() -> dict:
    out = {"logical": os.cpu_count()}
    try:
        import subprocess
        for key in ("hw.perflevel0.physicalcpu", "hw.perflevel1.physicalcpu"):
            out[key] = int(subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout)
    except Exception:
        pass
    return out
