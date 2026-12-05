"""Central configuration for the uncertainty-aware meta-regression (uamr) project.

Everything a notebook or script needs to know about *where* things live and
*which* fixed choices were agreed is defined here once:

* paths (inputs are read-only; outputs go to ml_meta/data/uamr and ml_meta/figs)
* the five decades, the 43 covariates' modules and the log-transformed ones
* the temperature basis constants  c(T) = (z, z^2, z^3, z^4),  z = (T - 15) / 10
* the MLP hyper-parameter container and the tuning grid

Change hyper-parameters through ``MLPConfig``; do not hard-code them elsewhere.
"""
from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
RESEARCH = Path("/path/to/research")
ML_META = RESEARCH / "ml_meta"

DATA_DIR = ML_META / "data" / "uamr"          # all saved data of this project
STAGE0_DIR = DATA_DIR / "stage0"               # first-stage outputs (R, stage0/*.R)
SPLIT_DIR = DATA_DIR / "splits"                # 5-fold assignment of the development pool
RUNS_DIR = DATA_DIR / "runs"                   # model fits, tuning results, OOF, Psi_cal
TEST_DIR = DATA_DIR / "test"                   # written ONLY by 05_test_evaluation.ipynb
FIG_DIR = ML_META / "figs"                     # figures and result tables (prefix uamr_)

THETA_ER_PATH = STAGE0_DIR / "uamr_theta_er.parquet"            # main analysis file
NW_VS_CLUSTER_PATH = STAGE0_DIR / "uamr_stage1_nw_vs_cluster_V.csv"
COVERAGE_PATH = STAGE0_DIR / "uamr_temp_coverage_decade.parquet"
POOLED_PATH = STAGE0_DIR / "uamr_temp_pooled_decade.csv"
FOLDS_PATH = SPLIT_DIR / "uamr_pool_folds.csv"
FOLD_COMPOSITION_PATH = SPLIT_DIR / "uamr_pool_fold_composition.csv"
X_PATH = ML_META / "data" / "county_decade_X_imputed.parquet"
DICT_PATH = ML_META / "data" / "county_decade_X_dictionary.csv"

# --------------------------------------------------------------------------------------
# Fixed analysis choices
# --------------------------------------------------------------------------------------
DECADES = ("1970s", "1980s", "1990s", "2000s", "2010s")
DECADE_PERIODS = ("1969-1979", "1980-1989", "1990-1999", "2000-2009", "2010-2019")
N_DECADES = len(DECADES)
N_FOLDS = 5

# The 43 covariates are the dictionary columns of these modules (same rule as R script 19).
FEATURE_MODULES = ("scale", "demo", "econ", "housing", "health", "climate")
# Strongly right-skewed level variables, natural log before standardization (as in R).
LOG_VARS = ("pop_total", "pop_65plus", "pc_income_real", "mhi_real", "value_real")

# Temperature basis: identical in every county and decade.
T_CENTER = 15.0
T_SCALE = 10.0
DIM = 4                                         # theta has 4 components
VECH = ("v11", "v21", "v31", "v41", "v22", "v32", "v42", "v33", "v43", "v44")
THETA_COLS = ("theta1", "theta2", "theta3", "theta4")

# MMT of the ABSOLUTE-scale figure (year-clustered V, all counties, search [-10, 30] C).
# Used only as a comparison for the ER-scale Model 0 MMT.
FIGURE_MMT_ABSOLUTE = {"1970s": 22.2, "1980s": 22.8, "1990s": 24.6, "2000s": 26.4, "2010s": 24.0}

# Numerical types (CPU only; MPS has no float64): the MLP body runs in float32 (2.7x faster
# in the benchmark), residuals / V + Psi / Cholesky / all losses and Models 0-1 in float64.

# --------------------------------------------------------------------------------------
# MLP hyper-parameters and the tuning grid
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MLPConfig:
    """Hyper-parameters of one MLP run (Model 2 or Model 3).

    depth, width : number of hidden layers and units per layer (GELU activations);
                   depth = 0 means M3-linear (decade-specific linear layer, width unused)
    dropout      : dropout rate after every hidden layer (training mode only)
    l2           : weight of the explicit L2 penalty on weight matrices (not biases, not Psi)
    lr_max/min   : cosine annealing from lr_max to lr_min over ``epochs``
    epochs       : fixed number of full-batch epochs (no early stopping)
    warmup       : Model 3 only - first ``warmup`` epochs keep Psi frozen at Psi_null
    eval_every   : record train / validation loss every this many epochs
    """

    depth: int = 2
    width: int = 64
    dropout: float = 0.1
    l2: float = 1e-4
    lr_max: float = 1e-3
    lr_min: float = 1e-5
    epochs: int = 1000
    warmup: int = 25
    eval_every: int = 10

    @property
    def config_id(self) -> str:
        """Short stable identifier, e.g. 'd2_w64_p0.1_l2-1e-04_lr1e-03'."""
        return (f"d{self.depth}_w{self.width}_p{self.dropout:g}_l2-{self.l2:.0e}"
                f"_lr{self.lr_max:.0e}_e{self.epochs}")

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


# The agreed grid: 2 x 3 x 3 x 4 x 2 = 144 configurations (epochs fixed at 1000).
GRID = {
    "depth": (2, 3),
    "width": (32, 64, 128),
    "dropout": (0.0, 0.1, 0.2),
    "l2": (1e-5, 1e-4, 1e-3, 1e-2),
    "lr_max": (1e-3, 3e-3),
}


def make_grid(epochs: int = 1000, warmup: int = 25) -> list[MLPConfig]:
    """Return every combination of ``GRID`` as an ``MLPConfig`` (144 by default)."""
    keys = list(GRID)
    return [MLPConfig(**dict(zip(keys, values)), epochs=epochs, warmup=warmup)
            for values in itertools.product(*(GRID[k] for k in keys))]


# M3-linear (depth = 0): mu = b_d + B_d' x with decade-specific slopes (the functional form of
# Model 1), trained with exactly the Model 3 pipeline. Only L2 and the learning rate apply.
LINEAR_GRID = {"l2": (1e-5, 1e-4, 1e-3, 1e-2), "lr_max": (1e-3, 3e-3)}


def make_linear_grid(epochs: int = 1000, warmup: int = 25) -> list[MLPConfig]:
    """The 8 M3-linear configurations (depth 0; width / dropout unused and set to 0)."""
    return [MLPConfig(depth=0, width=0, dropout=0.0, l2=l2, lr_max=lr, epochs=epochs, warmup=warmup)
            for l2, lr in itertools.product(LINEAR_GRID["l2"], LINEAR_GRID["lr_max"])]


# One-time extension of the Model 3 grid (agreed with the user 2026-11-13, after stage 1).
# Stage-1 evidence: the best configuration had dropout 0.2 (= grid maximum, still improving for 5 of
# 6 architectures) and lr 3e-3 (= grid maximum); dropout and L2 substitute (best L2 = 1e-2 without
# dropout, 1e-3 with it), so dropout is raised together with a lower L2. Architectures: the two best
# 2-layer ones and the best 3-layer one (3 x 32 already peaked at dropout 0.1). Plus one learning-rate
# check on the stage-1 best. Seed 0; results go to the same folder as stage 1 and join its ranking.
# This is the LAST extension of the Model 3 grid.
M3_EXTENSION = {"arch": ((2, 32), (2, 64), (3, 64)), "dropout": (0.3, 0.4), "l2": (1e-4, 1e-3),
                "lr_max": (3e-3,)}
M3_EXTENSION_LR_CHECK = {"depth": 2, "width": 32, "dropout": 0.2, "l2": 1e-3, "lr_max": 1e-2}


def make_m3_extension(epochs: int = 1000, warmup: int = 25) -> list[MLPConfig]:
    """The 12 + 1 extension configurations of Model 3 (see M3_EXTENSION)."""
    e = M3_EXTENSION
    cfgs = [MLPConfig(depth=d, width=w, dropout=p, l2=l2, lr_max=lr, epochs=epochs, warmup=warmup)
            for (d, w), p, l2, lr in itertools.product(e["arch"], e["dropout"], e["l2"], e["lr_max"])]
    return cfgs + [MLPConfig(**M3_EXTENSION_LR_CHECK, epochs=epochs, warmup=warmup)]


# One-time extension of the Model 2 grid (agreed with the user 2026-11-13, after its stage 1).
# The stage-1 best (3 x 32, dropout 0.2, L2 1e-2, lr 1e-3) had ALL hyper-parameters at grid edges,
# all pointing to stronger regularisation (L2 = 1e-2 chosen in 17 of 18 architecture x dropout
# cells; best epochs 15-270). Same treatment as Model 3: one extension in the indicated direction on
# the two best architectures, fixed 1000 epochs (a lower lr is just another grid value, no special
# early stopping). Seed 0; results join the M2 stage-1 ranking. LAST extension of the M2 grid.
M2_EXTENSION = {"arch": ((3, 32), (2, 32)), "dropout": (0.2, 0.3), "l2": (3e-2, 1e-1),
                "lr_max": (1e-3, 3e-4)}


def make_m2_extension(epochs: int = 1000, warmup: int = 25) -> list[MLPConfig]:
    """The 16 extension configurations of Model 2 (see M2_EXTENSION)."""
    e = M2_EXTENSION
    return [MLPConfig(depth=d, width=w, dropout=p, l2=l2, lr_max=lr, epochs=epochs, warmup=warmup)
            for (d, w), p, l2, lr in itertools.product(e["arch"], e["dropout"], e["l2"], e["lr_max"])]


# Final models (locked 2026-11-13). Model 3 = the stage-2 winner; the main result is the ENSEMBLE
# of FINAL_SEEDS networks (mean of their predicted theta; Psi_cal from the ensemble's OOF residuals);
# the single networks are reported as a distribution over the same seeds (seed 0 if one is needed).
FINAL_SEEDS = (0, 1, 2, 3, 4)
FINAL_M3 = "d2_w64_p0.3_l2-1e-03_lr3e-03_e1000"
FINAL_M3LIN = "d0_w0_p0_l2-1e-02_lr1e-03_e1000"      # control, single seed (0)
FINAL_M2 = "d2_w32_p0.3_l2-3e-02_lr3e-04_e1000"     # stage-2 winner after the one-time extension


# Stage 2 of the two-stage tuning (pre-specified): the 8 best stage-1 configurations by mean
# validation loss, plus the best configuration of every architecture (depth x width) not already
# included; each candidate gets seeds 1 and 2. Final choice = lowest mean validation loss over
# 5 folds x 3 seeds. Epoch 1000 is always the reported model (best epoch = diagnostic only).
STAGE2_TOP_N = 8
STAGE2_SEEDS = (1, 2)


# --------------------------------------------------------------------------------------
# Plot style (reference categorical palette, fixed slot order; recessive axes)
# --------------------------------------------------------------------------------------
SERIES_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"
GRID_COLOR = "#e4e3df"
MODEL_LABELS = {"m0": "M0 null", "m1": "M1 linear", "m1r": "M1 ridge", "m2": "M2 MLP",
                "m3lin": "M3-linear", "m3": "M3 UA-MLP"}
MODEL_COLORS = {"m0": SERIES_COLORS[0], "m1": SERIES_COLORS[1], "m1r": SERIES_COLORS[2], "m2": SERIES_COLORS[3],
                "m3lin": SERIES_COLORS[4], "m3": SERIES_COLORS[6]}   # m3 purple: green slot 5 is too close to m1r
DECADE_COLORS = dict(zip(DECADES, SERIES_COLORS[:5]))


def ensure_dirs() -> None:
    """Create every output directory (idempotent)."""
    for p in (DATA_DIR, STAGE0_DIR, SPLIT_DIR, RUNS_DIR, FIG_DIR):
        p.mkdir(parents=True, exist_ok=True)
