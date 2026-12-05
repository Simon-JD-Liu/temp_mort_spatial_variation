#!/usr/bin/env python
"""Run a hyper-parameter grid for Model 2 ('mlp'), Model 3 ('uamlp') or M3-linear in parallel.

Each task is ONE configuration: 5 CV rounds x the given seeds, executed in one worker process
with 1 torch thread. Every run trains the full 1000 epochs and reports the LAST epoch
(best epoch = diagnostic only). Results are written per configuration and seed set, so the job
can be stopped and restarted at any time; finished (configuration, seed set) pairs are skipped.

Two-stage tuning (agreed 2026-11-13):
  stage 1 : all configurations, seed 0                     -> --seeds 0
  stage 2 : candidates (cv.stage2_candidates), seeds 1 2   -> --seeds 1 2 --configs <ids>

Outputs (ml_meta/data/uamr/runs/tuning/<grid name>/, grid name = mlp | uamlp | uamlp_linear):
    <config_id>__seeds<s>.csv               one row per (fold, seed): last-epoch losses, diagnostics
    <config_id>__seeds<s>_history.parquet   train / validation losses along the epochs
    progress.log                            progress and ETA

Usage (from ml_meta/code/notebook):
    PY=/opt/miniconda3/envs/uamr/bin/python
    $PY run_tuning.py --kind uamlp --grid linear --seeds 0 1 2 --workers 4   # M3-linear
    $PY run_tuning.py --kind uamlp --seeds 0 --workers 4                      # M3, stage 1
    $PY run_tuning.py --kind mlp   --seeds 0 --workers 4                      # M2, stage 1
    $PY run_tuning.py --kind uamlp --seeds 1 2 --configs id1,id2,...          # stage 2
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from pathlib import Path

from uamr import config as C
from uamr import cv


def _task(args):
    kind, cfg, seeds, out = args
    res, hist = cv.run_config(kind, cfg, cv._WORKER_ROUNDS, seeds=seeds)
    tag = f"{cfg.config_id}__seeds{'-'.join(map(str, seeds))}"
    hist.to_parquet(out / f"{tag}_history.parquet", index=False)
    res.to_csv(out / f"{tag}.csv", index=False)            # written last = completion marker
    return cfg.config_id, float(res["seconds"].sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["mlp", "uamlp"], required=True)
    ap.add_argument("--grid", choices=["main", "linear", "m3ext", "m2ext"], default="main",
                    help="main = 144-config grid; linear = M3-linear; m3ext / m2ext = one-time extensions")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--configs", default=None, help="comma-separated config_ids to run (stage 2)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N configurations")
    ap.add_argument("--epochs", type=int, default=1000, help="override ONLY for smoke tests")
    ap.add_argument("--out", default=None, help="override the output folder (smoke tests)")
    args = ap.parse_args()

    if args.grid in ("linear", "m3ext") and args.kind != "uamlp":
        raise SystemExit(f"the {args.grid} grid belongs to Model 3: use --kind uamlp")
    if args.grid == "m2ext" and args.kind != "mlp":
        raise SystemExit("the m2ext grid belongs to Model 2: use --kind mlp")
    # the extensions are written to the SAME folder as stage 1, so both are ranked together
    grid_name = args.kind + ("_linear" if args.grid == "linear" else "")
    out = Path(args.out) if args.out else cv.tuning_folder(grid_name)
    out.mkdir(parents=True, exist_ok=True)

    cv.build_all_rounds(use_cache=True)                      # all round caches must exist
    if args.grid == "linear":
        grid = C.make_linear_grid(epochs=args.epochs)
    elif args.grid == "m3ext":
        grid = C.make_m3_extension(epochs=args.epochs)
    elif args.grid == "m2ext":
        grid = C.make_m2_extension(epochs=args.epochs)
    else:
        grid = C.make_grid(epochs=args.epochs)
    if args.configs:
        # stage 2: candidates may come from the main grid or from the model's extension
        if args.grid == "main":
            ext = C.make_m3_extension if args.kind == "uamlp" else C.make_m2_extension
            grid = grid + ext(epochs=args.epochs)
        wanted = set(args.configs.split(","))
        grid = [c for c in grid if c.config_id in wanted]
        missing = wanted - {c.config_id for c in grid}
        if missing:
            raise SystemExit(f"unknown config ids: {sorted(missing)}")
    if args.limit:
        grid = grid[: args.limit]
    seeds = tuple(args.seeds)
    tag = "__seeds" + "-".join(map(str, seeds))
    todo = [c for c in grid if not (out / f"{c.config_id}{tag}.csv").exists()]

    log = open(out / "progress.log", "a")
    msg = (f"{time.ctime()} grid={grid_name} configs={len(grid)} todo={len(todo)} "
           f"workers={args.workers} seeds={seeds} epochs={args.epochs}")
    print(msg, file=log, flush=True)
    print(msg, flush=True)
    t0, done = time.time(), 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=cv._worker_init) as pool:
        for cid, sec in pool.imap_unordered(_task, [(args.kind, c, seeds, out) for c in todo]):
            done += 1
            elapsed = time.time() - t0
            eta = elapsed / done * (len(todo) - done)
            line = (f"{time.ctime()} done {done}/{len(todo)} {cid} ({sec:.0f}s cpu) "
                    f"elapsed {elapsed / 60:.1f} min, ETA {eta / 60:.1f} min")
            print(line, file=log, flush=True)
            print(line, flush=True)
    print(f"{time.ctime()} finished {grid_name} seeds={seeds}", file=log, flush=True)
    log.close()


if __name__ == "__main__":
    main()
