"""Step 1: clean the raw HMDA 2025 LAR file (13.5M rows) into data/processed/hmda_clean.csv.

    uv run python -m src.clean                 # full file (~5 GB, a few minutes)
    uv run python -m src.clean --nrows 500000  # quick run on the first rows

Every step prints how many rows it keeps.
"""
import argparse

import numpy as np
import pandas as pd

from src.config import CLEAN_CSV, PROTECTED, RAW_CSV, SEED

COLS = ["action_taken", "loan_amount", "loan_type", "loan_purpose", "lien_status", "loan_term",
        "income", "debt_to_income_ratio", "combined_loan_to_value_ratio", "property_value",
        "occupancy_type", "construction_method", "applicant_age", "co_applicant_age", "state_code",
        "reverse_mortgage", "open_end_line_of_credit", "business_or_commercial_purpose", *PROTECTED]

# HMDA reports DTI as ranges outside 36-49: replace each range by its midpoint
DTI_BINS = {"<20%": 15, "20%-<30%": 25, "30%-<36%": 33, "50%-60%": 55, ">60%": 65}
CODE_COLS = ["loan_type", "loan_purpose", "lien_status", "occupancy_type", "construction_method"]
CAP_COLS = ["income", "loan_amount", "property_value", "combined_loan_to_value_ratio"]


def log(step: str, df: pd.DataFrame) -> None:
    print(f"{step:<55} {len(df):>12,} rows")


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    # 1. real decisions only: 1 originated, 2 approved not accepted (= approved), 3 denied
    df = raw[raw["action_taken"].isin(["1", "2", "3"])]
    df = df.replace(["Exempt", "NA"], np.nan)
    log("keep approved (1, 2) and denied (3)", df)

    # 2. ordinary home loans: no reverse mortgage, business loan or HELOC ("2" = No)
    df = df[(df["reverse_mortgage"] == "2") & (df["business_or_commercial_purpose"] == "2")
            & (df["open_end_line_of_credit"] == "2")]
    df = df.drop(columns=["reverse_mortgage", "open_end_line_of_credit", "business_or_commercial_purpose"])
    log("drop reverse mortgages, business loans, HELOCs", df)

    # 3. under 5% missing -> drop the rows
    df = df.dropna(subset=["state_code", "loan_term", "property_value"])
    log("drop rows missing state, term or property value", df)

    # 4. numbers. Missing DTI/CLTV mostly means the lender denied early, so "missing" must not be
    #    visible to the model: fill each gap with a random value drawn from the reported ones.
    #    (A single fill value such as the mean, e.g. DTI 39.99, is itself a marker the model can find.)
    #    Only income_missing is kept as a flag: it marks streamline refinances, known when applying.
    df["debt_to_income_ratio"] = (df["debt_to_income_ratio"].map(DTI_BINS)
                                  .fillna(pd.to_numeric(df["debt_to_income_ratio"], errors="coerce")))
    for c in ["income", "combined_loan_to_value_ratio", "property_value", "loan_term", "loan_amount"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["income_missing"] = df["income"].isna().astype(int)
    rng = np.random.default_rng(SEED)
    for c in ["income", "combined_loan_to_value_ratio", "debt_to_income_ratio"]:
        gap = df[c].isna().to_numpy()
        df.loc[gap, c] = rng.choice(df.loc[~gap, c].to_numpy(), size=int(gap.sum()))

    # 5. target and co-applicant flag (9999 = no co-applicant)
    df["approved"] = df["action_taken"].isin(["1", "2"]).astype(int)
    df["has_coapplicant"] = (df["co_applicant_age"] != "9999").astype(int)
    df = df.drop(columns=["action_taken", "co_applicant_age"])

    # 6. special codes: 1111 exempt, 8888 age not given -> drop; purpose 5 (not applicable) -> drop
    df[CODE_COLS] = df[CODE_COLS].replace("1111", np.nan)
    df["applicant_age"] = df["applicant_age"].replace("8888", np.nan)
    df = df.dropna(subset=CODE_COLS + ["applicant_age"])
    df = df[df["loan_purpose"] != "5"]
    log("drop exempt codes, unknown age, purpose N/A", df)

    # 7. cap impossible values at the 1st and 99th percentile (no rows removed)
    for c in CAP_COLS:
        low, high = df[c].quantile([0.01, 0.99])
        df[c] = df[c].clip(low, high)

    assert df.isna().sum().sum() == 0, "missing values left after cleaning"
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nrows", type=int, help="read only the first N rows (quick run)")
    ap.add_argument("--out", default=str(CLEAN_CSV))
    args = ap.parse_args()

    if args.nrows:
        raw = pd.read_csv(RAW_CSV, usecols=COLS, dtype=str, nrows=args.nrows, keep_default_na=False)
        raw = raw.replace("", np.nan)
    else:
        raw = pd.read_csv(RAW_CSV, usecols=COLS, dtype=str, engine="pyarrow")
    log("raw file", raw)
    df = clean(raw)
    df.to_csv(args.out, index=False)
    print(f"saved {args.out}  ({len(df):,} rows, {df['approved'].mean():.1%} approved)")


if __name__ == "__main__":
    main()
