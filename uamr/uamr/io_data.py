"""Loading and assembling the county x decade analysis data.

The central object is ``MetaData``: one row per county x decade with
    theta  (n, 4)    ER-scale first-stage coefficients (theta_ER)
    V      (n, 4, 4) their Newey-West covariance (V_ER)
    X      (n, 43)   raw covariates (NOT yet log-transformed or standardized)
    decade (n,)      0..4 index into config.DECADES
    fold   (n,)      1..5 for the development pool, -1 for the test set
    p01, p99 (n,)    the county-decade's own temperature support (deg C)

Test-set protection
-------------------
``load_pool()`` never returns test rows. The test rows can only be obtained via
``load_test(allow_test=True)``, which is called exactly once, in
05_test_evaluation.ipynb.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C


# --------------------------------------------------------------------------------------
# iCloud guard
# --------------------------------------------------------------------------------------
def ensure_local(path) -> None:
    """Make sure an iCloud file is materialized before reading it.

    A dataless placeholder has st_blocks == 0. ``brctl download`` is unreliable on this
    machine, so a full sequential read is used instead; it forces the download.
    """
    path = os.fspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    if os.stat(path).st_blocks > 0:
        return
    with open(path, "rb") as fh:                      # full read => download
        while fh.read(64 * 1024 * 1024):
            pass
    if os.stat(path).st_blocks == 0:
        raise OSError(f"iCloud file still not local after a full read: {path}")


# --------------------------------------------------------------------------------------
# Raw tables
# --------------------------------------------------------------------------------------
def feature_names() -> list[str]:
    """The 43 covariates: dictionary columns of the six substantive modules."""
    ensure_local(C.DICT_PATH)
    dic = pd.read_csv(C.DICT_PATH)
    names = dic.loc[dic["module"].isin(C.FEATURE_MODULES), "column"].tolist()
    assert len(names) == 43, f"expected 43 covariates, got {len(names)}"
    return names


def read_theta_er() -> pd.DataFrame:
    ensure_local(C.THETA_ER_PATH)
    df = pd.read_parquet(C.THETA_ER_PATH)
    df["fips"] = df["fips"].astype(str).str.zfill(5)
    assert len(df) == 15285 and not df.duplicated(["fips", "decade"]).any()
    return df


def read_X() -> pd.DataFrame:
    ensure_local(C.X_PATH)
    names = feature_names()
    X = pd.read_parquet(C.X_PATH, columns=["fips", "decade", *names])
    X["fips"] = X["fips"].astype(str).str.zfill(5)
    assert len(X) == 15285 and not X.duplicated(["fips", "decade"]).any()
    assert not X[names].isna().any().any(), "imputed X must be complete"
    return X


def read_folds() -> pd.DataFrame:
    ensure_local(C.FOLDS_PATH)
    f = pd.read_csv(C.FOLDS_PATH, dtype={"fips": str})
    f["fips"] = f["fips"].str.zfill(5)
    assert len(f) == 3057 and set(f["set"]) == {"pool", "test"}
    f["fold"] = f["fold"].fillna(-1).astype(int)
    return f


def read_coverage() -> pd.DataFrame:
    """Decade coverage function cov_d(T) on a 0.1 C grid (temperature only, all counties)."""
    ensure_local(C.COVERAGE_PATH)
    return pd.read_parquet(C.COVERAGE_PATH)


def read_pooled_quantiles() -> pd.DataFrame:
    """Decade pooled county-day P1 / P99 (temperature only, all counties)."""
    ensure_local(C.POOLED_PATH)
    return pd.read_csv(C.POOLED_PATH).set_index("decade").loc[list(C.DECADES)]


# --------------------------------------------------------------------------------------
# The assembled arrays
# --------------------------------------------------------------------------------------
@dataclass
class MetaData:
    fips: np.ndarray
    decade: np.ndarray
    fold: np.ndarray
    theta: np.ndarray
    V: np.ndarray
    X: np.ndarray
    p01: np.ndarray
    p99: np.ndarray
    k: np.ndarray                      # 100 / A_bar (kept for diagnostics / back-conversion)
    feature_names: list

    def __len__(self) -> int:
        return len(self.fips)

    def subset(self, mask) -> "MetaData":
        """Row subset (boolean mask or integer index)."""
        return MetaData(self.fips[mask], self.decade[mask], self.fold[mask], self.theta[mask],
                        self.V[mask], self.X[mask], self.p01[mask], self.p99[mask], self.k[mask],
                        self.feature_names)


def vech_to_full(vech: np.ndarray) -> np.ndarray:
    """(n, 10) column-major lower triangle [v11 v21 v31 v41 v22 v32 v42 v33 v43 v44] -> (n, 4, 4)."""
    n = vech.shape[0]
    V = np.zeros((n, 4, 4))
    rows, cols = [], []
    for c in range(4):                     # column-major order of R's lower.tri()
        for r in range(c, 4):
            rows.append(r)
            cols.append(c)
    V[:, rows, cols] = vech
    V[:, cols, rows] = vech
    return V


def _assemble() -> MetaData:
    th = read_theta_er()
    X = read_X()
    folds = read_folds()
    names = feature_names()
    df = th.merge(X, on=["fips", "decade"], how="inner", validate="one_to_one")
    df = df.merge(folds[["fips", "set", "fold"]], on="fips", how="left", validate="many_to_one")
    assert len(df) == 15285 and df["set"].notna().all()
    df = df.sort_values(["fips", "decade"]).reset_index(drop=True)
    decade_idx = df["decade"].map({d: i for i, d in enumerate(C.DECADES)}).to_numpy()
    assert not np.isnan(decade_idx.astype(float)).any()
    V = vech_to_full(df[list(C.VECH)].to_numpy(dtype=float))
    # every V must be positive definite (checked in R as well)
    assert np.linalg.eigvalsh(V).min() > 0
    return MetaData(
        fips=df["fips"].to_numpy(), decade=decade_idx.astype(int),
        fold=np.where(df["set"].eq("test"), -1, df["fold"]).astype(int),
        theta=df[list(C.THETA_COLS)].to_numpy(dtype=float), V=V,
        X=df[names].to_numpy(dtype=float), p01=df["p01_c"].to_numpy(float),
        p99=df["p99_c"].to_numpy(float), k=df["k"].to_numpy(float), feature_names=names)


def load_pool() -> MetaData:
    """Development pool only (2,586 counties x 5 decades = 12,930 rows)."""
    data = _assemble()
    pool = data.subset(data.fold > 0)
    assert len(pool) == 12930
    return pool


def load_test(allow_test: bool = False) -> MetaData:
    """Test set (471 counties x 5 decades). Only 05_test_evaluation.ipynb may call this."""
    if not allow_test:
        raise PermissionError("The test set is locked. Only 05_test_evaluation.ipynb loads it "
                              "(call load_test(allow_test=True) there, once).")
    data = _assemble()
    test = data.subset(data.fold < 0)
    assert len(test) == 2355
    return test
