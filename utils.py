import joblib
import numpy as np
import pandas as pd
from typing import Union

RAW_COLUMNS = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
]

ENGINEERED = ["log_person_income", "log_loan_amnt", "loan_to_income"]

ALL_EXPECTED = RAW_COLUMNS + ENGINEERED

def load_pipeline(path: str):
    pipe = joblib.load(path)
    return pipe

def _safe_log1p(x: Union[pd.Series, np.ndarray]):
    s = pd.to_numeric(x, errors="coerce")
    return np.log1p(np.clip(s, a_min=0, a_max=None))

def _safe_ratio(a, b):
    a = pd.to_numeric(a, errors="coerce")
    b = pd.to_numeric(b, errors="coerce")
    return a / np.where(b <= 0, np.nan, b)

def build_features(df: pd.DataFrame, auto_calc_lpi: bool = True) -> pd.DataFrame:
    df = df.copy()
    for c in RAW_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    if auto_calc_lpi:
        if {"loan_amnt", "person_income"}.issubset(df.columns):
            df["loan_percent_income"] = _safe_ratio(df["loan_amnt"], df["person_income"])
    df["log_person_income"] = _safe_log1p(df["person_income"])
    df["log_loan_amnt"] = _safe_log1p(df["loan_amnt"])
    df["loan_to_income"] = _safe_ratio(df["loan_amnt"], df["person_income"])
    df = df[[c for c in ALL_EXPECTED if c in df.columns]]
    return df

def predict_proba(pipe, df_in: pd.DataFrame) -> float:
    proba = pipe.predict_proba(df_in)[:, 1][0]
    return float(proba)

def batch_predict(pipe, df_csv: pd.DataFrame) -> pd.DataFrame:
    inp = build_features(df_csv, auto_calc_lpi=True)
    p = pipe.predict_proba(inp)[:, 1]
    out = df_csv.copy()
    out["prob_default"] = p
    return out
