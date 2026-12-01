# Data

| Folder | In git? | What |
|---|---|---|
| `raw/` | no (5 GB) | HMDA 2025 Loan/Application Register, `2025_public_lar_csv.csv` |
| `processed/` | no (780 MB) | `hmda_clean.csv`, made by `uv run python -m src.clean` |
| `sample/` | yes | `sample_applications.csv`: 500 test-set applications with their real outcome; `template.csv`: the columns the app expects |

## Getting the raw file

1. Go to the FFIEC HMDA data publication page: https://ffiec.cfpb.gov/data-publication/
2. Download the 2025 national loan-level dataset as CSV (about 700 MB zipped, 5 GB unzipped).
3. Unzip it to `data/raw/2025_public_lar_csv.csv`.

HMDA data is public data published by the CFPB/FFIEC. Lenders' records are modified before release to protect
applicants' privacy, and the public file has no credit scores.

## Columns used

From the 99 raw columns, cleaning keeps 15 features, the target and 3 protected attributes:

- **Loan:** `loan_amount` ($), `loan_type`, `loan_purpose`, `lien_status`, `loan_term` (months)
- **Applicant:** `income` ($ thousands), `debt_to_income_ratio` (%), `applicant_age` (range), `has_coapplicant`, `income_missing`
- **Property:** `property_value` ($), `combined_loan_to_value_ratio` (%), `occupancy_type`, `construction_method`, `state_code`
- **Target:** `approved` (1 = approved, 0 = denied)
- **Fairness audit only, never model inputs:** `derived_race`, `derived_sex`, `derived_ethnicity`

Codes follow HMDA: `loan_type` 1 Conventional, 2 FHA, 3 VA, 4 USDA; `loan_purpose` 1 Purchase, 2 Improvement,
31 Refinance, 32 Cash-out refinance, 4 Other; `lien_status` 1 First, 2 Second; `occupancy_type` 1 Main home,
2 Second home, 3 Investment; `construction_method` 1 Site-built, 2 Manufactured.
