#!/usr/bin/env python
"""Write the stage-2 candidate list of a tuning grid (pre-specified rule, cv.stage2_candidates):
the top 8 configurations by mean validation loss (seed 0, stage 1 incl. its one-time extension)
plus the best configuration of every depth x width architecture not already among them.

usage:  python stage2_candidates.py mlp|uamlp
Writes runs/tuning/<grid>/stage2_candidates.txt (one id per line) and prints a comma-separated list.
"""
import sys

from uamr import cv

grid = sys.argv[1]
res = cv.load_tuning_results(grid)
res = res[res["seed"] == 0]                       # stage-1 ranking uses seed 0 only
summary = cv.summarize_tuning(res)
cand = cv.stage2_candidates(summary)
(cv.tuning_folder(grid) / "stage2_candidates.txt").write_text("\n".join(cand) + "\n")
print(",".join(cand))
