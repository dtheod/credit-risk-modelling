import numpy as np
import pandas as pd


def log_transform_series(feature_name: str, df: pd.DataFrame, cap: float) -> pd.Series:
    return np.log1p(df[feature_name].clip(upper=cap))


def read_raw_loan_data(path: str) -> pd.DataFrame:
    """
    Reads Bondora's public LoanData dump. Older files are ';'-separated, as in the
    README; the dump published from 2024 onward is comma-separated. The separator
    is taken from the header so both layouts load.
    """
    with open(path, encoding="utf-8", errors="replace") as handle:
        header = handle.readline()
    sep = ";" if header.count(";") >= header.count(",") else ","
    return pd.read_csv(path, sep=sep, low_memory=False)
