"""Step 2 helpers: ratio features, the train/val/test split and the model's input encoding.

Used by train.py, evaluate.py and predict.py so training and scoring always transform data the same way.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from src.config import CAT_COLS, LOG_COLS, PROTECTED, SEED, TARGET


def add_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Loan and property value as multiples of yearly income (income is stored in $1000s)."""
    df = df.copy()
    df["loan_to_income"] = df["loan_amount"] / (df["income"] * 1000)
    df["property_to_income"] = df["property_value"] / (df["income"] * 1000)
    return df


def split(df: pd.DataFrame):
    """70 / 15 / 15 stratified split. Returns (X, y, audit) for train, val and test.

    audit holds race, sex and ethnicity on the same rows, for the fairness check only."""
    y, audit = df[TARGET], df[PROTECTED]
    X = df.drop(columns=[TARGET, *PROTECTED])
    X_tr, X_tmp, y_tr, y_tmp, a_tr, a_tmp = train_test_split(
        X, y, audit, test_size=0.30, stratify=y, random_state=SEED)
    X_va, X_te, y_va, y_te, a_va, a_te = train_test_split(
        X_tmp, y_tmp, a_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)
    return (X_tr, y_tr, a_tr), (X_va, y_va, a_va), (X_te, y_te, a_te)


def fit_encoder(X_train: pd.DataFrame) -> OneHotEncoder:
    """Learn the category lists from the training rows only."""
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype="int8")
    return enc.fit(X_train[CAT_COLS].astype(str))


def encode(X: pd.DataFrame, enc: OneHotEncoder) -> pd.DataFrame:
    """One-hot the categories and log1p the skewed columns (what LightGBM is trained on)."""
    oh = pd.DataFrame(enc.transform(X[CAT_COLS].astype(str)),
                      columns=enc.get_feature_names_out(CAT_COLS), index=X.index)
    out = pd.concat([X.drop(columns=CAT_COLS), oh], axis=1)
    out[LOG_COLS] = np.log1p(out[LOG_COLS])
    return out
