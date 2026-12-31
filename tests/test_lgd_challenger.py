import numpy as np
import pandas as pd
import pytest

from evaluation import calibration_by_decile, distribution_reproduction, lgd_point_metrics
from lgd_challenger import (
    LGD_ONE,
    LGD_ZERO,
    REGIME_INTERIOR,
    REGIME_ONE,
    REGIME_ZERO,
    TwoStageLGDModel,
    assign_lgd_regime,
    combine_expected_lgd,
    inverse_logit,
    logit_interior,
)
from utils import read_raw_loan_data


def test_exact_zero_one_thresholds_define_the_three_regimes():
    y = pd.Series([0.0, 0.004, 0.5, 0.996, 1.0])
    assert assign_lgd_regime(y).tolist() == [
        REGIME_ZERO,
        REGIME_INTERIOR,
        REGIME_INTERIOR,
        REGIME_INTERIOR,
        REGIME_ONE,
    ]
    assert LGD_ZERO == 0.0
    assert LGD_ONE == 1.0


def test_logit_round_trip_stays_inside_the_unit_interval():
    y = np.array([0.01, 0.5, 0.99])
    recovered = inverse_logit(logit_interior(y))
    assert recovered == pytest.approx(y, abs=1e-6)
    assert np.all((recovered > 0) & (recovered < 1))


def test_mixture_mean_uses_boundary_levels_and_interior_prediction():
    expected = combine_expected_lgd(
        p_zero=np.array([1.0, 0.0, 0.2]),
        p_interior=np.array([0.0, 0.0, 0.5]),
        p_one=np.array([0.0, 1.0, 0.3]),
        interior_mean=np.array([0.4, 0.4, 0.4]),
    )
    assert expected == pytest.approx([0.0, 1.0, 0.5])


def test_two_stage_model_predicts_lgd_in_unit_interval():
    rng = np.random.default_rng(0)
    n = 120
    X = pd.DataFrame({
        "Amount": rng.uniform(500, 5000, n),
        "Country": rng.choice(["EE", "FI"], n),
        "Rating": rng.choice(["B", "C", "D"], n),
    })
    # Mix of atoms and interior values, with a weak feature signal
    y = np.clip(0.2 + 0.0001 * X["Amount"] + rng.normal(0, 0.15, n), 0, 1)
    y[:15] = 0.0
    y[15:40] = 1.0
    dates = pd.Series(pd.date_range("2018-01-01", periods=n, freq="W"))

    model = TwoStageLGDModel(cat_features=["Country", "Rating"])
    model.fit(X, pd.Series(y), dates=dates)
    pred = model.predict(X)
    components = model.predict_components(X)

    assert pred.shape == (n,)
    assert np.all((pred >= 0) & (pred <= 1))
    stacked = components["p_zero"] + components["p_interior"] + components["p_one"]
    assert stacked == pytest.approx(np.ones(n), abs=1e-6)
    reconstructed = combine_expected_lgd(
        components["p_zero"],
        components["p_interior"],
        components["p_one"],
        components["interior_mean"],
    )
    assert reconstructed == pytest.approx(pred)


def test_calibration_and_distribution_helpers():
    y_true = np.array([0.0, 0.2, 0.8, 1.0, 1.0, 0.0, 0.5, 0.9, 0.1, 0.7])
    y_pred = np.array([0.1, 0.2, 0.7, 0.9, 0.85, 0.05, 0.4, 0.8, 0.15, 0.6])
    metrics = lgd_point_metrics(y_true, y_pred, train_mean=0.5)
    assert set(metrics) >= {"test_mae", "test_rmse", "test_r2", "test_spearman", "test_pearson"}
    table = calibration_by_decile(y_true, y_pred)
    assert table[0]["decile"] == 1
    assert sum(row["n"] for row in table) == len(y_true)
    dist = distribution_reproduction(
        y_true,
        y_pred,
        challenger_components={
            "p_zero": np.full(len(y_true), 0.2),
            "p_interior": np.full(len(y_true), 0.5),
            "p_one": np.full(len(y_true), 0.3),
        },
    )
    assert dist["realised_share_exact_0"] == pytest.approx(0.2)
    assert dist["mean_p_total_loss"] == pytest.approx(0.3)


def test_raw_loader_detects_comma_and_semicolon(tmp_path):
    comma = tmp_path / "comma.csv"
    semi = tmp_path / "semi.csv"
    comma.write_text("ReportAsOfEOD,LoanId\n2024-08-21,abc\n")
    semi.write_text("ReportAsOfEOD;LoanId\n2023-10-15;abc\n")
    assert list(read_raw_loan_data(str(comma)).columns) == ["ReportAsOfEOD", "LoanId"]
    assert list(read_raw_loan_data(str(semi)).columns) == ["ReportAsOfEOD", "LoanId"]
