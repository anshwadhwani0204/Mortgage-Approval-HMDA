"""Score new mortgage applications with the trained model (used by the Streamlit app).

    from src.predict import score, validate
    problems = validate(df)            # [] when the frame can be scored
    out = score(df)                    # adds denial_probability, decision, top_reasons

Input columns: INPUT_COLUMNS below (HMDA codes, as in data/sample/template.csv).
"""
from functools import cache

import joblib
import numpy as np
import pandas as pd

from src.config import CAT_COLS, MODEL_DIR
from src.features import add_ratios, encode

NUMERIC = ["loan_amount", "income", "property_value", "combined_loan_to_value_ratio",
           "debt_to_income_ratio", "loan_term"]
INPUT_COLUMNS = NUMERIC + CAT_COLS + ["has_coapplicant"]

# a blank field in a new application gets a typical value (median income and CLTV, mean DTI);
# training filled gaps with random reported values, so no fill value is special to the model
FILL = {"income": 106.0, "combined_loan_to_value_ratio": 80.0, "debt_to_income_ratio": 40.07}
DTI_BINS = {"<20%": 15, "20%-<30%": 25, "30%-<36%": 33, "50%-60%": 55, ">60%": 65}

LABELS = {
    "loan_amount": "Loan amount", "income": "Income", "property_value": "Property value",
    "combined_loan_to_value_ratio": "Loan-to-value", "debt_to_income_ratio": "Debt-to-income",
    "loan_term": "Loan term", "loan_type": "Loan type", "loan_purpose": "Loan purpose",
    "lien_status": "Lien position", "occupancy_type": "Occupancy", "construction_method": "Construction",
    "applicant_age": "Applicant age", "state_code": "State", "has_coapplicant": "Co-applicant",
    "income_missing": "Income not reported", "loan_to_income": "Loan to income",
    "property_to_income": "Property to income",
}


@cache
def bundle(path: str = str(MODEL_DIR / "loan_model.joblib")) -> dict:
    """The saved model, encoder and cutoff (loaded once)."""
    return joblib.load(path)


def threshold() -> float:
    return float(bundle()["denial_threshold"])


def categories() -> dict[str, list[str]]:
    b = bundle()
    return {c: list(cats) for c, cats in zip(b["cat_cols"], b["encoder"].categories_)}


def _codes(s: pd.Series) -> pd.Series:
    """'1', 1 and 1.0 all become '1'; text (state, age) is kept."""
    num = pd.to_numeric(s, errors="coerce")
    out = s.astype(str).str.strip()
    whole = num.notna() & (num == num.round())
    out[whole] = num[whole].astype(int).astype(str)
    return out


def validate(df: pd.DataFrame) -> list[str]:
    """Problems that stop a frame from being scored; an empty list means it is fine."""
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        return ["Missing columns: " + ", ".join(missing)]
    problems = []
    for c in ["loan_amount", "property_value", "loan_term"]:
        v = pd.to_numeric(df[c], errors="coerce")
        bad = int((v.isna() | (v <= 0)).sum())
        if bad:
            problems.append(f"{c}: every row needs a number above 0 ({bad} rows fail)")
    for c, allowed in categories().items():
        unknown = sorted(set(_codes(df[c])) - set(allowed))
        if unknown:
            problems.append(f"{c}: unknown values {unknown[:8]} (allowed: {', '.join(allowed)})")
    return problems


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Raw application rows -> the encoded frame the model was trained on."""
    X = df[INPUT_COLUMNS + [c for c in ["income_missing"] if c in df.columns]].copy()
    dti = X["debt_to_income_ratio"]
    X["debt_to_income_ratio"] = dti.map(DTI_BINS).fillna(pd.to_numeric(dti, errors="coerce"))
    for c in NUMERIC:
        X[c] = pd.to_numeric(X[c], errors="coerce")

    blank = X["income"].isna() | (X["income"] <= 0)
    X["income_missing"] = (blank | (X.get("income_missing", 0) == 1)).astype(int)
    X.loc[blank, "income"] = np.nan
    X = X.fillna(FILL)
    X["has_coapplicant"] = pd.to_numeric(X["has_coapplicant"], errors="coerce").fillna(0).clip(0, 1).astype(int)
    for c in CAT_COLS:
        X[c] = _codes(X[c])
    return encode(add_ratios(X), bundle()["encoder"])[bundle()["feature_columns"]]


def group_contributions(model, X_enc: pd.DataFrame) -> pd.DataFrame:
    """Per-row SHAP values (LightGBM pred_contrib), one-hot columns summed back to their feature.
    Negative = pushes toward denial. About 20 ms a row."""
    contrib = model.booster_.predict(X_enc, pred_contrib=True)[:, :-1]     # last column is the bias
    base = [next((c for c in CAT_COLS if col.startswith(c + "_")), col) for col in X_enc.columns]
    return pd.DataFrame(contrib, columns=X_enc.columns, index=X_enc.index).T.groupby(base).sum().T


def top_reasons(contrib: pd.DataFrame, k: int = 3) -> pd.Series:
    return contrib.apply(lambda r: ", ".join(LABELS.get(c, c) for c in r[r < 0].sort_values().index[:k]), axis=1)


def score(df: pd.DataFrame, reasons: bool = True) -> pd.DataFrame:
    """Copy of df with denial_probability, decision and (optionally) top_reasons added."""
    X = prepare(df)
    model = bundle()["model"]
    p_deny = 1 - model.predict_proba(X)[:, 1]
    out = df.copy()
    out["denial_probability"] = p_deny.round(4)
    out["decision"] = np.where(p_deny >= threshold(), "Denied", "Approved")
    if reasons:
        contrib = group_contributions(model, X)
        contrib.index = out.index
        out["top_reasons"] = top_reasons(contrib)
        out.attrs["contributions"] = contrib
    return out
