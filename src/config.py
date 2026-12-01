"""Paths and settings shared by every step of the pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_CSV = ROOT / "data" / "raw" / "2025_public_lar_csv.csv"
CLEAN_CSV = ROOT / "data" / "processed" / "hmda_clean.csv"
SAMPLE_DIR = ROOT / "data" / "sample"
MODEL_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

SEED = 42
TARGET = "approved"
PROTECTED = ["derived_race", "derived_sex", "derived_ethnicity"]   # fairness audit only, never features
CAT_COLS = ["loan_type", "loan_purpose", "lien_status", "occupancy_type",
            "construction_method", "applicant_age", "state_code"]
LOG_COLS = ["loan_amount", "income", "property_value", "loan_to_income", "property_to_income"]
SCALE_COLS = ["loan_amount", "income", "property_value", "combined_loan_to_value_ratio",
              "debt_to_income_ratio", "loan_term", "loan_to_income", "property_to_income"]
