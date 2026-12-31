"""
Out-of-time test-set evaluation for the PD and LGD models.

Metrics are logged to MLflow and written to JSON so the numbers quoted in the README can be
traced back to a pipeline run.
"""

import json
import os

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from prefect import task
from scipy.stats import pearsonr, spearmanr
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    roc_curve,
)


def _save_metrics(metrics: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {path}")


@task
def evaluate_pd_model(y_true: pd.Series, y_proba: np.ndarray, country: pd.Series,
                      metrics_path: str, plot_path: str) -> dict:
    """
    Scores the PD model on the out-of-time test set: AUC, Gini, KS, Brier score, and AUC
    within each country (to show how much of the ranking power is the country effect).
    """
    y_true = np.asarray(y_true)
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)

    auc_by_country = {}
    for c in sorted(pd.unique(country)):
        mask = np.asarray(country == c)
        if len(np.unique(y_true[mask])) == 2:
            auc_by_country[c] = round(float(roc_auc_score(y_true[mask], y_proba[mask])), 4)

    metrics = {
        "test_roc_auc": round(float(auc), 4),
        "test_gini": round(float(2 * auc - 1), 4),
        "test_ks": round(float(np.max(tpr - fpr)), 4),
        "test_brier": round(float(brier_score_loss(y_true, y_proba)), 4),
        "test_default_rate": round(float(y_true.mean()), 4),
        "test_mean_predicted_pd": round(float(np.mean(y_proba)), 4),
        "test_n": int(len(y_true)),
    }
    mlflow.log_metrics(metrics)
    mlflow.log_metrics({f"test_roc_auc_{c}": v for c, v in auc_by_country.items()})
    metrics["test_roc_auc_by_country"] = auc_by_country
    _save_metrics(metrics, metrics_path)

    # ROC + calibration plot
    prob_true, prob_pred = calibration_curve(y_true, y_proba, n_bins=10, strategy="quantile")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(fpr, tpr, lw=2, label=f"ROC curve (AUC = {auc:.3f})")
    ax1.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random")
    ax1.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC (out-of-time test set)")
    ax1.legend(loc="lower right")
    ax2.plot(prob_pred, prob_true, marker="o", lw=2, label="Model (deciles)")
    lim = max(prob_pred.max(), prob_true.max()) * 1.05
    ax2.plot([0, lim], [0, lim], linestyle="--", color="grey", label="Perfect calibration")
    ax2.set(xlabel="Mean predicted PD", ylabel="Observed default rate", title="Calibration (out-of-time test set)")
    ax2.legend(loc="lower right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(plot_path), exist_ok=True)
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Test ROC AUC: {auc:.4f} | by country: {auc_by_country}")
    return metrics


def lgd_point_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray, train_mean: float) -> dict:
    """MAE, RMSE, R², Spearman, Pearson and the train-mean baseline MAE."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "test_mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "test_rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "test_r2": round(float(r2_score(y_true, y_pred)), 4),
        "test_spearman": round(float(spearmanr(y_true, y_pred).statistic), 4),
        "test_pearson": round(float(pearsonr(y_true, y_pred).statistic), 4),
        "test_baseline_mae": round(float(mean_absolute_error(y_true, np.full(len(y_true), train_mean))), 4),
        "test_mean_lgd": round(float(np.mean(y_true)), 4),
        "test_mean_predicted_lgd": round(float(np.mean(y_pred)), 4),
        "test_n": int(len(y_true)),
    }


def calibration_by_decile(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> list[dict]:
    """Mean predicted vs mean realised LGD in predicted-LGD deciles."""
    frame = pd.DataFrame({"y_true": np.asarray(y_true, dtype=float), "y_pred": np.asarray(y_pred, dtype=float)})
    frame["decile"] = pd.qcut(frame["y_pred"], 10, labels=False, duplicates="drop") + 1
    rows = []
    for decile, group in frame.groupby("decile", sort=True):
        rows.append({
            "decile": int(decile),
            "n": int(len(group)),
            "mean_predicted": round(float(group["y_pred"].mean()), 4),
            "mean_realised": round(float(group["y_true"].mean()), 4),
            "mae": round(float(mean_absolute_error(group["y_true"], group["y_pred"])), 4),
        })
    return rows


def distribution_reproduction(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    near: float = 0.05,
    challenger_components: dict | None = None,
) -> dict:
    """
    How well point predictions, and optionally the two-stage regime probabilities,
    reproduce the realised LGD atoms and the mass near 0 and 1.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    summary = {
        "realised_share_exact_0": round(float(np.mean(y_true <= 0.0)), 4),
        "realised_share_exact_1": round(float(np.mean(y_true >= 1.0)), 4),
        "realised_share_near_0": round(float(np.mean(y_true <= near)), 4),
        "realised_share_near_1": round(float(np.mean(y_true >= 1.0 - near)), 4),
        "predicted_share_exact_0": round(float(np.mean(y_pred <= 0.0)), 4),
        "predicted_share_exact_1": round(float(np.mean(y_pred >= 1.0)), 4),
        "predicted_share_near_0": round(float(np.mean(y_pred <= near)), 4),
        "predicted_share_near_1": round(float(np.mean(y_pred >= 1.0 - near)), 4),
        "near_threshold": near,
        "histogram_bins": [round(x, 2) for x in np.linspace(0.0, 1.0, 11)],
        "realised_histogram": [int(v) for v in np.histogram(y_true, bins=10, range=(0.0, 1.0))[0]],
        "predicted_histogram": [int(v) for v in np.histogram(y_pred, bins=10, range=(0.0, 1.0))[0]],
    }
    if challenger_components is not None:
        summary["mean_p_full_recovery"] = round(float(np.mean(challenger_components["p_zero"])), 4)
        summary["mean_p_partial"] = round(float(np.mean(challenger_components["p_interior"])), 4)
        summary["mean_p_total_loss"] = round(float(np.mean(challenger_components["p_one"])), 4)
        map_regime = np.argmax(
            np.column_stack([
                challenger_components["p_zero"],
                challenger_components["p_interior"],
                challenger_components["p_one"],
            ]),
            axis=1,
        )
        summary["map_share_full_recovery"] = round(float(np.mean(map_regime == 0)), 4)
        summary["map_share_partial"] = round(float(np.mean(map_regime == 1)), 4)
        summary["map_share_total_loss"] = round(float(np.mean(map_regime == 2)), 4)
    return summary


def plot_lgd_comparison(
    y_true: np.ndarray,
    baseline_pred: np.ndarray,
    challenger_pred: np.ndarray,
    plot_path: str,
    baseline_calibration: list[dict],
    challenger_calibration: list[dict],
) -> None:
    """Histogram of realised vs predicted LGD, plus calibration by predicted decile."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    bins = np.linspace(0.0, 1.0, 21)
    axes[0].hist(y_true, bins=bins, density=True, alpha=0.45, label="Realised LGD")
    axes[0].hist(baseline_pred, bins=bins, density=True, histtype="step", lw=2, label="CatBoost")
    axes[0].hist(challenger_pred, bins=bins, density=True, histtype="step", lw=2, label="Two-stage")
    axes[0].set(xlabel="LGD", ylabel="Density", title="Out-of-time LGD distribution")
    axes[0].legend()

    axes[1].plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect calibration")
    axes[1].plot(
        [row["mean_predicted"] for row in baseline_calibration],
        [row["mean_realised"] for row in baseline_calibration],
        marker="o",
        lw=2,
        label="CatBoost",
    )
    axes[1].plot(
        [row["mean_predicted"] for row in challenger_calibration],
        [row["mean_realised"] for row in challenger_calibration],
        marker="o",
        lw=2,
        label="Two-stage",
    )
    axes[1].set(
        xlabel="Mean predicted LGD",
        ylabel="Mean realised LGD",
        title="Calibration by predicted decile",
    )
    axes[1].legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(plot_path), exist_ok=True)
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@task
def evaluate_lgd_model(y_true: pd.Series, y_pred: np.ndarray, train_mean: float, metrics_path: str) -> dict:
    """
    Scores the LGD model on the out-of-time test set. `baseline_mae` is the MAE of always
    predicting the training-set mean LGD, as a reference point.
    """
    metrics = lgd_point_metrics(y_true, y_pred, train_mean)
    mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
    _save_metrics(metrics, metrics_path)
    print(f"LGD test metrics: {metrics}")
    return metrics


@task
def evaluate_lgd_comparison(
    y_true: pd.Series,
    baseline_pred: np.ndarray,
    challenger_pred: np.ndarray,
    train_mean: float,
    comparison_path: str,
    plot_path: str,
    calibration_path: str,
    snapshot_date: str | None = None,
    split_cutoff: str | None = None,
    challenger_components: dict | None = None,
    baseline_metrics_path: str | None = None,
    challenger_metrics_path: str | None = None,
) -> dict:
    """Writes side-by-side metrics, calibration tables and a distribution plot."""
    y_true_arr = np.asarray(y_true, dtype=float)
    baseline_pred = np.asarray(baseline_pred, dtype=float)
    challenger_pred = np.asarray(challenger_pred, dtype=float)

    baseline_metrics = lgd_point_metrics(y_true_arr, baseline_pred, train_mean)
    challenger_metrics = lgd_point_metrics(y_true_arr, challenger_pred, train_mean)
    baseline_cal = calibration_by_decile(y_true_arr, baseline_pred)
    challenger_cal = calibration_by_decile(y_true_arr, challenger_pred)

    comparison = {
        "snapshot_date": snapshot_date,
        "split_cutoff": split_cutoff,
        "train_mean_lgd": round(float(train_mean), 4),
        "catboost": {
            **baseline_metrics,
            "calibration_by_decile": baseline_cal,
            "distribution": distribution_reproduction(y_true_arr, baseline_pred),
        },
        "two_stage": {
            **challenger_metrics,
            "calibration_by_decile": challenger_cal,
            "distribution": distribution_reproduction(
                y_true_arr, challenger_pred, challenger_components=challenger_components
            ),
        },
    }
    if baseline_metrics_path:
        _save_metrics(baseline_metrics, baseline_metrics_path)
    if challenger_metrics_path:
        _save_metrics(challenger_metrics, challenger_metrics_path)
    _save_metrics(comparison, comparison_path)

    cal_rows = (
        [{"model": "catboost", **row} for row in baseline_cal]
        + [{"model": "two_stage", **row} for row in challenger_cal]
    )
    os.makedirs(os.path.dirname(calibration_path), exist_ok=True)
    pd.DataFrame(cal_rows).to_csv(calibration_path, index=False)

    plot_lgd_comparison(
        y_true_arr,
        baseline_pred,
        challenger_pred,
        plot_path,
        baseline_cal,
        challenger_cal,
    )
    mlflow.log_metrics({f"catboost_{k}": v for k, v in baseline_metrics.items() if isinstance(v, (int, float))})
    mlflow.log_metrics({f"two_stage_{k}": v for k, v in challenger_metrics.items() if isinstance(v, (int, float))})
    print(f"LGD comparison saved to {comparison_path}")
    return comparison
