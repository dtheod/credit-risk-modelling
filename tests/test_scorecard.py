import numpy as np
import pandas as pd
import pytest

from data_load import detect_csv_separator, read_raw_loan_data
from feature_engineering import out_of_time_split
from test_pd_pipeline import raw_loans

from pipeline_builder import (
    build_preprocessing_pipeline,
    build_scorecard_preprocessing_pipeline,
)
from scorecard import (
    MONOTONIC_TRENDS,
    export_scorecard_points_table,
    monotonic_fit_params,
    train_pd_scorecard,
)


def labelled_loans(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Synthetic application rows with a PD label driven by interest and income."""
    df = raw_loans(n, seed=seed)
    rng = np.random.default_rng(seed)
    logit = -2.0 + 0.06 * df["Interest"] - 0.0004 * df["IncomeTotal"]
    p = 1 / (1 + np.exp(-logit))
    df["DefaultTarget_12m"] = (rng.random(n) < p).astype(int)
    df["LoanDate"] = pd.date_range("2016-01-01", periods=n, freq="D")
    df["Gender"] = rng.choice([0.0, 1.0], n)
    return df


def test_csv_separator_detects_comma_and_semicolon(tmp_path):
    comma = tmp_path / "comma.csv"
    semi = tmp_path / "semi.csv"
    comma.write_text("LoanId,Interest\n1,10\n")
    semi.write_text("LoanId;Interest\n1;10\n")
    assert detect_csv_separator(str(comma)) == ","
    assert detect_csv_separator(str(semi)) == ";"
    assert list(read_raw_loan_data(str(comma)).columns) == ["LoanId", "Interest"]


def test_scorecard_features_match_application_time_inputs_without_one_hot():
    train = labelled_loans()
    xgb_pipe = build_preprocessing_pipeline().fit(train)
    sc_pipe = build_scorecard_preprocessing_pipeline().fit(train)
    xgb_cols = set(xgb_pipe.transform(train).columns)
    sc_frame = sc_pipe.transform(train)

    assert "LoanId" not in sc_frame.columns
    assert not any("Gender" in c for c in sc_frame.columns)
    assert "Country" in sc_frame.columns
    assert "Interest" in sc_frame.columns
    assert "LoanToIncomeRatio" in sc_frame.columns
    # XGBoost sees one-hot country columns; the scorecard keeps Country as a category
    assert any(c.startswith("Country_") for c in xgb_cols)
    assert "Country_EE" not in sc_frame.columns


def test_scorecard_uses_same_out_of_time_split():
    df = labelled_loans(100)
    train, test = out_of_time_split(df, "LoanDate", test_size=0.1)
    assert train["LoanDate"].max() < test["LoanDate"].min()
    pipe = build_scorecard_preprocessing_pipeline().fit(train)
    train_x = pipe.transform(train)
    test_x = pipe.transform(test)
    assert list(train_x.columns) == list(test_x.columns)
    assert len(train_x) == len(train)
    assert len(test_x) == len(test)


def test_monotonic_trends_are_configured_for_known_risk_directions():
    params = monotonic_fit_params(["Interest", "IncomeTotal", "Country", "Age"])
    assert params["Interest"]["monotonic_trend"] == "ascending"
    assert params["IncomeTotal"]["monotonic_trend"] == "descending"
    assert "Country" not in params
    assert "Age" not in params
    assert MONOTONIC_TRENDS["Dti"] == "ascending"


def test_scorecard_fits_predicts_and_exports_points_table(tmp_path):
    df = labelled_loans(500, seed=1)
    train, test = out_of_time_split(df, "LoanDate", test_size=0.2)
    pipe = build_scorecard_preprocessing_pipeline().fit(train)
    X_train = pipe.transform(train)
    y_train = train["DefaultTarget_12m"].reset_index(drop=True)
    X_test = pipe.transform(test)

    scorecard = train_pd_scorecard(X_train, y_train)
    proba = scorecard.predict_proba(X_test)[:, 1]
    assert proba.shape == (len(test),)
    assert np.all((proba >= 0) & (proba <= 1))

    points_path = tmp_path / "points.csv"
    table = export_scorecard_points_table(scorecard, str(points_path))
    assert points_path.exists()
    assert {"Variable", "Bin", "Points"}.issubset(table.columns)
    assert table["Variable"].nunique() >= 1

    interest_bins = scorecard.binning_process_.get_binned_variable("Interest")
    event_rate = interest_bins.binning_table.build()
    regular = event_rate.loc[
        ~event_rate["Bin"].isin(["Special", "Missing"])
        & (event_rate.index.astype(str) != "Totals")
    ]
    rates = regular["Event rate"].to_numpy()
    if len(rates) >= 2:
        assert np.all(np.diff(rates) >= -1e-9)


def test_scorecard_preprocessing_is_fit_on_train_only():
    train = labelled_loans(80, seed=2)
    pipe = build_scorecard_preprocessing_pipeline().fit(train)
    extreme = labelled_loans(1, seed=3).assign(LiabilitiesTotal=1e9)
    cap = pipe.named_steps["continuous_transformer"].caps_["LiabilitiesTotal"]
    assert cap < 2000
    transformed = pipe.transform(extreme)
    assert transformed["LiabilitiesTotal"].iloc[0] == pytest.approx(np.log1p(cap))
