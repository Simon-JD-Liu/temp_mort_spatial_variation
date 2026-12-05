"""Feature preprocessing without leakage.

``FeatureScaler.fit`` is called on TRAINING rows only (the 4 training folds of a CV
round, or the whole development pool for the final model). The same fitted object
then transforms training, validation and (later) test rows.

Output layout (48 columns):
    43 covariates: log for config.LOG_VARS, then z-score with training mean / SD
     5 decade one-hot columns (0/1, not standardized)
"""
from __future__ import annotations

import numpy as np

from . import config as C


class FeatureScaler:
    def __init__(self, feature_names):
        self.names = list(feature_names)
        self.log_idx = [self.names.index(v) for v in C.LOG_VARS]
        self.mean_ = None
        self.sd_ = None

    def _log(self, X: np.ndarray) -> np.ndarray:
        X = np.array(X, dtype=float, copy=True)
        if np.any(X[:, self.log_idx] <= 0):
            raise ValueError("log-transformed covariates must be positive")
        X[:, self.log_idx] = np.log(X[:, self.log_idx])
        return X

    def fit(self, X_train: np.ndarray) -> "FeatureScaler":
        Z = self._log(X_train)
        self.mean_ = Z.mean(axis=0)
        self.sd_ = Z.std(axis=0, ddof=1)
        if np.any(self.sd_ <= 0):
            bad = [n for n, s in zip(self.names, self.sd_) if s <= 0]
            raise ValueError(f"zero variance in training rows: {bad}")
        return self

    def transform_covariates(self, X: np.ndarray) -> np.ndarray:
        """43 standardized covariates (used by the linear Model 1)."""
        return (self._log(X) - self.mean_) / self.sd_

    def transform(self, X: np.ndarray, decade: np.ndarray) -> np.ndarray:
        """48 network inputs: 43 standardized covariates + 5 decade one-hot columns."""
        onehot = np.eye(C.N_DECADES)[decade]
        return np.hstack([self.transform_covariates(X), onehot])

    @property
    def n_inputs(self) -> int:
        return len(self.names) + C.N_DECADES
