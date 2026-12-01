# Mortgage Approval Prediction with Fairness Audit (HMDA 2025)

Predicts whether a US mortgage application is **approved or denied**, explains each denial with
**reason codes**, and checks the model for **bias across race, sex, ethnicity and age**. Built on
**6.1 million real applications** from the 2025 Home Mortgage Disclosure Act (HMDA) data, with a
Streamlit app to score one applicant or a whole CSV.

![App](reports/figures/app.png)

## Results (held-out test set, 924,279 applications)

| Model | ROC-AUC | PR-AUC (denied) | Precision (denied) | Recall (denied) | F1 (denied) |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.805 | 0.521 | 0.44 | 0.63 | 0.52 |
| **LightGBM** | **0.876** | **0.738** | **0.72** | **0.60** | **0.65** |

- A random guess scores 0.18 PR-AUC (the denial rate), so LightGBM finds denials about **4x better than chance**.
- When the model says "deny" it matches the lender 72% of the time, and it wrongly denies only 5.3% of approved applicants.
- The public data has **no credit score**, the strongest real-world signal, which caps how high these numbers can go.

![Test curves](reports/figures/test_curves.png)

## What makes it more than a standard loan model

- **Real, large data:** 13.5M raw HMDA records cleaned to 6.16M approve/deny decisions on ordinary home loans.
- **Leakage removed on purpose:** interest rate, fees and denial reasons only exist after a decision, and lenders
  leave debt-to-income and loan-to-value blank when they deny early, so "missing DTI/CLTV" gives the answer
  away. All of these are excluded.
- **A chosen cutoff, not 0.5:** the denial threshold (0.679) is picked on the validation set for the best F1 on
  denials; the test set is used once, at the end.
- **Reason codes:** each denial lists the 3 inputs that pushed hardest toward denial (SHAP), like the adverse
  action notice US lenders send. Debt-to-income is a top-3 reason in 59% of denials.
- **Fairness audit:** race, sex and ethnicity are never inputs. Every group passes the 4/5ths disparate-impact
  rule, but good applicants who are Black (8.3%), female (7.2%) or over 74 (10.6%) are wrongly denied more often
  than White (5.1%) applicants. See [the report](reports/report.md#8-fairness-audit-test-set).

![SHAP](reports/figures/shap_beeswarm.png)

## Project structure

```
├── app.py                     Streamlit app: one applicant or a CSV upload
├── src/
│   ├── config.py              paths and shared settings
│   ├── clean.py               step 1: raw HMDA file -> data/processed/hmda_clean.csv
│   ├── features.py            ratio features, train/val/test split, encoding
│   ├── train.py               step 2: logistic regression baseline + LightGBM, cutoff
│   ├── evaluate.py            step 3: test metrics, SHAP, reason codes, fairness audit
│   └── predict.py             scoring used by the app
├── notebooks/02_eda.ipynb     exploratory analysis: every chart with its findings
├── data/                      raw and processed data (not in git) and a 500-row sample; see data/README.md
├── models/loan_model.joblib   trained LightGBM + encoder + cutoff
├── reports/
│   ├── report.md              full write-up in plain English
│   ├── eda_findings.md        what the EDA showed, feature by feature
│   ├── figures/, tables/      every chart and table in the write-up
├── tests/test_predict.py
└── pyproject.toml, uv.lock    dependencies (managed with uv)
```

## How to run

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                               # install dependencies
uv run streamlit run app.py           # the app, using the trained model in models/
uv run pytest                         # check the scoring code
```

To rebuild everything from the raw data (download it first, see [data/README.md](data/README.md)):

```bash
uv run python -m src.clean            # 13.5M -> 6.16M rows       (a few minutes)
uv run python -m src.train            # baseline + LightGBM       (~10 minutes)
uv run python -m src.evaluate         # test results, SHAP, fairness tables and figures
```

Every step takes `--sample N` (`clean` takes `--nrows N`) for a quick run on part of the data.

## Method in short

1. **Cleaning:** keep approved (codes 1, 2) and denied (3) applications; drop reverse mortgages, business loans
   and credit lines; turn HMDA's debt-to-income ranges into numbers; fill a few missing values (median/mean);
   cap impossible values at the 1st and 99th percentile.
2. **EDA:** every feature compared with the approval rate, plus correlation and confounding checks
   ([findings](reports/eda_findings.md)). PCA was rejected: few features, and it would destroy the explanations.
3. **Features:** 15 HMDA inputs plus loan-to-income and property-to-income ratios; one-hot categories.
4. **Models:** class-weighted logistic regression baseline and LightGBM with early stopping (3,874 trees),
   on a stratified 70/15/15 split.
5. **Evaluation:** ROC-AUC, PR-AUC and precision/recall for denials; SHAP; fairness by group.

## Limitations

- No credit score or credit history in public HMDA data.
- The model learns what lenders **decided**, not whether borrowers repaid, so it can repeat past bias.
- Missing values were filled with medians of the full cleaned data before the split (a small leak).
- One year of data (2025).

The app and model are for study and portfolio use, not for real lending decisions.
