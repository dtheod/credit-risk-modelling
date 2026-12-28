"""
Interpretable PD challenger: OptBinning BinningProcess + Scorecard (logistic regression).

Uses the same application-time features and the same out-of-time split as the XGBoost
PD model. Numeric variables with a known risk direction get a monotonic binning trend.
"""

from __future__ import annotations

import json
import os

import joblib
import mlflow
import numpy as np
import pandas as pd
from optbinning import BinningProcess, Scorecard
from prefect import task
from sklearn.linear_model import LogisticRegression

# Event = default within 12 months. Ascending: higher value -> higher PD.
MONOTONIC_TRENDS = {
    "Interest": "ascending",
    "Amount": "ascending",
    "LoanDuration": "ascending",
    "MonthlyPayment": "ascending",
    "LiabilitiesTotal": "ascending",
    "ExistingLiabilities": "ascending",
    "Dti": "ascending",
    "LoanToIncomeRatio": "ascending",
    "PaymentToIncomeRatio": "ascending",
    "CreditScoreEsMicroLEnc": "ascending",
    "IncomeTotal": "descending",
    "IncomeFromPrincipalEmployer": "descending",
    "PreviousEarlyRepaymentsCountBeforeLoan": "descending",
    "PreviousRepaymentsBeforeLoan": "descending",
    "AmountOfPreviousLoansBeforeLoan": "descending",
    "NoOfPreviousLoansBeforeLoan": "descending",
}

SCORECARD_DROP_COLUMNS = ["LoanId", "Gender"]


def categorical_feature_names(X: pd.DataFrame) -> list[str]:
    return X.select_dtypes(include=["category", "object", "string"]).columns.tolist()


def monotonic_fit_params(variable_names: list[str]) -> dict:
    return {
        name: {"monotonic_trend": trend}
        for name, trend in MONOTONIC_TRENDS.items()
        if name in variable_names
    }


def build_pd_scorecard(X_train: pd.DataFrame) -> Scorecard:
    """Unfitted OptBinning scorecard with logistic regression, matching the tutorial."""
    variable_names = list(X_train.columns)
    categorical = categorical_feature_names(X_train)
    binning_process = BinningProcess(
        variable_names=variable_names,
        categorical_variables=categorical or None,
        binning_fit_params=monotonic_fit_params(variable_names),
        n_jobs=-1,
    )
    estimator = LogisticRegression(solver="lbfgs", max_iter=1000)
    return Scorecard(
        binning_process=binning_process,
        estimator=estimator,
        scaling_method="min_max",
        scaling_method_params={"min": 300, "max": 850},
        reverse_scorecard=True,
    )


@task
def train_pd_scorecard(X_train: pd.DataFrame, y_train: pd.Series) -> Scorecard:
    """Fit BinningProcess + logistic Scorecard on the training split only."""
    if any(col in X_train.columns for col in SCORECARD_DROP_COLUMNS):
        X_train = X_train.drop(columns=SCORECARD_DROP_COLUMNS, errors="ignore")
    scorecard = build_pd_scorecard(X_train)
    y = np.asarray(y_train).astype(int)
    scorecard.fit(X_train, y)
    if mlflow.active_run() is not None:
        mlflow.log_param("scorecard_features", list(X_train.columns))
        mlflow.log_param("monotonic_trends", json.dumps(monotonic_fit_params(list(X_train.columns))))
        selected = getattr(scorecard.binning_process_, "get_support", lambda: None)()
        if selected is not None:
            mlflow.log_metric("scorecard_n_selected", int(np.sum(selected)))
    return scorecard


def export_scorecard_points_table(scorecard: Scorecard, path: str) -> pd.DataFrame:
    """Write the scorecard points table (detailed style, includes Points)."""
    table = scorecard.table(style="detailed")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    table.to_csv(path, index=False)
    print(f"Scorecard points table saved to {path}")
    return table


def save_scorecard_artifact(preprocessor, scorecard: Scorecard, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    joblib.dump({"preprocessor": preprocessor, "scorecard": scorecard}, path)
    print(f"Scorecard artifact saved to {path}")


def predict_pd_scorecard(artifact: dict, raw: pd.DataFrame) -> np.ndarray:
    features = artifact["preprocessor"].transform(raw)
    return artifact["scorecard"].predict_proba(features)[:, 1]


def write_pd_comparison(
    xgboost_metrics: dict,
    scorecard_metrics: dict,
    path: str,
    *,
    xgboost_source: str,
) -> dict:
    """Write a side-by-side of the project's PD metrics for XGBoost vs the scorecard."""
    keys = [
        "test_roc_auc",
        "test_gini",
        "test_ks",
        "test_brier",
        "test_default_rate",
        "test_mean_predicted_pd",
        "test_n",
    ]
    comparison = {
        "xgboost_source": xgboost_source,
        "xgboost": {k: xgboost_metrics.get(k) for k in keys},
        "scorecard": {k: scorecard_metrics.get(k) for k in keys},
        "xgboost_roc_auc_by_country": xgboost_metrics.get("test_roc_auc_by_country", {}),
        "scorecard_roc_auc_by_country": scorecard_metrics.get("test_roc_auc_by_country", {}),
        "delta_scorecard_minus_xgboost": {
            k: (
                None
                if xgboost_metrics.get(k) is None or scorecard_metrics.get(k) is None
                else round(float(scorecard_metrics[k]) - float(xgboost_metrics[k]), 4)
            )
            for k in ["test_roc_auc", "test_gini", "test_ks", "test_brier"]
        },
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as handle:
        json.dump(comparison, handle, indent=2)
    print(f"PD comparison saved to {path}")
    return comparison
