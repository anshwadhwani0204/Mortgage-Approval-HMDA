"""Checks for the scoring code the app uses (needs models/loan_model.joblib)."""
import pandas as pd

from src.config import SAMPLE_DIR
from src.predict import score, validate

STRONG = dict(loan_amount=300000, income=150, property_value=420000, combined_loan_to_value_ratio=71,
              debt_to_income_ratio=30, loan_term=360, loan_type=1, loan_purpose=1, lien_status=1,
              occupancy_type=1, construction_method=1, applicant_age="35-44", state_code="MN",
              has_coapplicant=1)
WEAK = dict(loan_amount=145000, income=26, property_value=225000, combined_loan_to_value_ratio=64,
            debt_to_income_ratio=">60%", loan_term=360, loan_type=1, loan_purpose=32, lien_status=1,
            occupancy_type=1, construction_method=2, applicant_age="45-54", state_code="LA",
            has_coapplicant=0)


def test_strong_approved_weak_denied():
    res = score(pd.DataFrame([STRONG, WEAK]))
    assert list(res["decision"]) == ["Approved", "Denied"]
    assert res["top_reasons"].iloc[1].startswith("Debt-to-income")


def test_validate_flags_bad_rows():
    df = pd.DataFrame([STRONG, dict(STRONG, state_code="ZZ", loan_amount=-5)])
    problems = validate(df)
    assert any("state_code" in p for p in problems)
    assert any("loan_amount" in p for p in problems)
    assert validate(df.drop(columns=["income"])) == ["Missing columns: income"]


def test_sample_file_scores_well():
    df = pd.read_csv(SAMPLE_DIR / "sample_applications.csv")
    assert validate(df) == []
    res = score(df, reasons=False)
    assert ((res["decision"] == "Denied") == (df["approved"] == 0)).mean() > 0.8
