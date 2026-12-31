"""
Two-stage zero-one inflated LGD challenger.

Realised LGD on this book is inflated at the boundaries: many defaults recover
the full principal (LGD = 0) and many recover nothing (LGD = 1). A single
regressor treats that as one continuous target. This challenger follows the
zero-one inflated beta construction used for LGD (Ospina and Ferrari; Calabrese;
Ribeiro de Oliveira et al.):

* Stage 1: multiclass CatBoost for the regime {full recovery, partial, total loss}
* Stage 2: CatBoost regressor of logit(LGD) on the interior defaults
* Combination: E[LGD] = P(LGD=1) + P(0<LGD<1) * E[LGD | 0<LGD<1]

Thresholds are exact 0 and 1. The target is already clipped to [0, 1], so LGD = 0
is full principal recovery and LGD = 1 is zero principal recovery. Partial
recoveries that land near a boundary stay in the interior stage: they are
economically distinct from a completed workout at 0 or 1, and folding them in
would mix a continuous remainder into the atoms the inflated model is meant to
isolate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from prefect import task
from scipy.special import expit, logit

# Exact atoms of the clipped realised-LGD target.
LGD_ZERO = 0.0
LGD_ONE = 1.0

REGIME_ZERO = 0
REGIME_INTERIOR = 1
REGIME_ONE = 2
REGIME_NAMES = {
    REGIME_ZERO: "full_recovery",
    REGIME_INTERIOR: "partial",
    REGIME_ONE: "total_loss",
}

# Keep logit / inverse-logit away from the open-unit endpoints.
_INTERIOR_EPS = 1e-6

# Shared CatBoost settings. Early stopping uses a time-based slice of the
# training period so the out-of-time test set is never used for fitting.
_CATBOOST_COMMON = {
    "iterations": 800,
    "learning_rate": 0.05,
    "depth": 6,
    "random_state": 42,
    "verbose": False,
    "early_stopping_rounds": 50,
}


def assign_lgd_regime(y: pd.Series | np.ndarray) -> np.ndarray:
    """Maps realised LGD to {0: full recovery, 1: interior, 2: total loss}."""
    values = np.asarray(y, dtype=float)
    regime = np.full(values.shape, REGIME_INTERIOR, dtype=int)
    regime[values <= LGD_ZERO] = REGIME_ZERO
    regime[values >= LGD_ONE] = REGIME_ONE
    return regime


def logit_interior(y: pd.Series | np.ndarray) -> np.ndarray:
    """Logit of interior LGD, clipped so the transform stays finite."""
    clipped = np.clip(np.asarray(y, dtype=float), _INTERIOR_EPS, 1.0 - _INTERIOR_EPS)
    return logit(clipped)


def inverse_logit(z: pd.Series | np.ndarray) -> np.ndarray:
    """Maps a logit-scale prediction back to (0, 1)."""
    return np.clip(expit(np.asarray(z, dtype=float)), _INTERIOR_EPS, 1.0 - _INTERIOR_EPS)


def combine_expected_lgd(
    p_zero: np.ndarray,
    p_interior: np.ndarray,
    p_one: np.ndarray,
    interior_mean: np.ndarray,
    zero_level: float = LGD_ZERO,
    one_level: float = LGD_ONE,
) -> np.ndarray:
    """
    Mixture mean of the two-stage model.

    E[LGD] = P(zero)*zero_level + P(interior)*interior_mean + P(one)*one_level
    """
    expected = (
        np.asarray(p_zero, dtype=float) * zero_level
        + np.asarray(p_interior, dtype=float) * np.asarray(interior_mean, dtype=float)
        + np.asarray(p_one, dtype=float) * one_level
    )
    return np.clip(expected, 0.0, 1.0)


def _time_validation_masks(dates: pd.Series, val_size: float = 0.10) -> tuple[np.ndarray, np.ndarray]:
    """Latest `val_size` of the training period is the early-stopping slice."""
    cutoff = dates.quantile(1 - val_size)
    train_mask = np.asarray(dates < cutoff)
    val_mask = np.asarray(dates >= cutoff)
    if train_mask.sum() == 0 or val_mask.sum() == 0:
        n = len(dates)
        split = max(int(n * (1 - val_size)), 1)
        train_mask = np.zeros(n, dtype=bool)
        train_mask[:split] = True
        val_mask = ~train_mask
    return train_mask, val_mask


class TwoStageLGDModel:
    """Zero-one inflated two-stage LGD model with a CatBoost classifier and regressor."""

    def __init__(self, cat_features: list[str] | None = None):
        self.cat_features = list(cat_features or [])
        self.classifier: CatBoostClassifier | None = None
        self.interior_regressor: CatBoostRegressor | None = None
        self.feature_names_: list[str] | None = None
        self.zero_level_ = LGD_ZERO
        self.one_level_ = LGD_ONE
        self.interior_fallback_ = 0.5

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        dates: pd.Series | None = None,
    ) -> TwoStageLGDModel:
        X = X.reset_index(drop=True)
        y = pd.Series(y).reset_index(drop=True)
        self.feature_names_ = list(X.columns)
        regime = assign_lgd_regime(y)

        if dates is None:
            dates = pd.Series(np.arange(len(X)))
        else:
            dates = pd.Series(dates).reset_index(drop=True)
        train_mask, val_mask = _time_validation_masks(dates)

        self.classifier = CatBoostClassifier(
            loss_function="MultiClass",
            cat_features=self.cat_features,
            **_CATBOOST_COMMON,
        )
        self.classifier.fit(
            X.loc[train_mask],
            regime[train_mask],
            eval_set=(X.loc[val_mask], regime[val_mask]),
            use_best_model=True,
        )

        interior = regime == REGIME_INTERIOR
        if interior.sum() < 10:
            raise ValueError("Not enough interior LGD observations to fit the second stage")

        interior_train = interior & train_mask
        interior_val = interior & val_mask
        if interior_train.sum() < 10:
            interior_train = interior
            interior_val = interior

        self.interior_fallback_ = float(y[interior].mean())
        y_logit = logit_interior(y[interior_train])
        eval_set = None
        if interior_val.sum() >= 5:
            eval_set = (X.loc[interior_val], logit_interior(y[interior_val]))

        self.interior_regressor = CatBoostRegressor(
            loss_function="RMSE",
            cat_features=self.cat_features,
            **_CATBOOST_COMMON,
        )
        fit_kwargs = {"use_best_model": True} if eval_set is not None else {}
        self.interior_regressor.fit(
            X.loc[interior_train],
            y_logit,
            eval_set=eval_set,
            **fit_kwargs,
        )
        return self

    def _check_fitted(self) -> None:
        if self.classifier is None or self.interior_regressor is None:
            raise RuntimeError("TwoStageLGDModel is not fitted")

    def predict_components(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        """Returns regime probabilities, interior mean and expected LGD."""
        self._check_fitted()
        X = X.loc[:, self.feature_names_]
        proba = np.asarray(self.classifier.predict_proba(X), dtype=float)
        class_index = {int(c): i for i, c in enumerate(self.classifier.classes_)}
        p_zero = proba[:, class_index[REGIME_ZERO]] if REGIME_ZERO in class_index else np.zeros(len(X))
        p_interior = (
            proba[:, class_index[REGIME_INTERIOR]] if REGIME_INTERIOR in class_index else np.zeros(len(X))
        )
        p_one = proba[:, class_index[REGIME_ONE]] if REGIME_ONE in class_index else np.zeros(len(X))
        interior_mean = inverse_logit(self.interior_regressor.predict(X))
        expected = combine_expected_lgd(
            p_zero,
            p_interior,
            p_one,
            interior_mean,
            zero_level=self.zero_level_,
            one_level=self.one_level_,
        )
        return {
            "p_zero": p_zero,
            "p_interior": p_interior,
            "p_one": p_one,
            "interior_mean": interior_mean,
            "expected_lgd": expected,
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_components(X)["expected_lgd"]


@task
def train_two_stage_lgd_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cat_features: list[str],
    dates: pd.Series | None = None,
) -> TwoStageLGDModel:
    """Fits the two-stage LGD challenger on the training split."""
    model = TwoStageLGDModel(cat_features=cat_features)
    model.fit(X_train, y_train, dates=dates)
    return model
