# Loan Approval Prediction with Fairness Audit (HMDA 2025)

## 1. What this project does

This project predicts whether a US mortgage application will be **approved or denied**.
It uses real government data (HMDA 2025), which has millions of real applications.

It does more than a normal loan model:
- it uses **real, large data** (6.1 million applications), not a small Kaggle file
- it removes **leakage** (columns that secretly give away the answer)
- it picks the decision cutoff on purpose instead of using 0.5
- it explains **why** each applicant is denied (reason codes, using SHAP)
- it checks if the model is **fair** across race, sex, ethnicity and age

---

## 2. Data

| Step | Rows |
|---|---|
| Raw HMDA 2025 file (5 GB, 99 columns) | 13,543,606 |
| Keep only approved (codes 1, 2) and denied (code 3) | 9,360,942 |
| Keep only normal home loans (no reverse mortgage, business loan or HELOC) | 6,494,487 |
| Remove rows with a few missing values, special codes, "N/A" purpose | **6,161,860** |

- **Target:** `approved` (1 = approved, 0 = denied)
- **Balance:** 81.7% approved, 18.3% denied (imbalanced, so accuracy is not a good metric)
- **Important:** the public data has **no credit score**, which is the strongest real predictor. So the model cannot be perfect.

Full cleaning steps: `reports/cleaning_steps.txt`. Full EDA findings: `reports/eda_findings.md`.

---

## 3. Features used

**17 features:**
- **Numbers:** loan amount, income, property value, combined loan-to-value (CLTV), debt-to-income (DTI), loan term
- **Categories:** loan type, loan purpose, lien status, occupancy type, construction method, applicant age, state
- **Yes/No:** has co-applicant, income missing
- **New features made by me:**
  - `loan_to_income` = loan amount / yearly income
  - `property_to_income` = property value / yearly income

**Not used on purpose:**
| Column | Why |
|---|---|
| DTI missing, CLTV missing flags | **Leakage.** Banks only fill DTI/CLTV if they used them. If an application was already denied early, these stay empty. So "missing" partly shows the decision itself |
| Interest rate, fees, denial reasons | **Leakage.** Only known after the decision |
| Race, sex, ethnicity | **Protected by law.** Kept aside only for the fairness check |
| loan_to_property (tested) | Almost the same as CLTV (0.77 correlation) |

---

## 4. How the models were built

- **Split:** 70% train (4.3M), 15% validation (924k), 15% test (924k). Same approved/denied ratio in all three.
- **Categories** turned into 0/1 columns (one-hot encoding). Learned on train only.
- **Skewed numbers** (income, loan amount, property value, the 2 ratios) were log transformed and scaled for logistic regression.
- **Imbalance:** handled with `class_weight="balanced"` (denied rows count more). No fake data (no SMOTE).

**Models:**
1. **Logistic regression** = simple baseline (trained on 500k sample)
2. **LightGBM** = main model (many small decision trees, each one fixing the mistakes of the last). Trained on all 4.3M rows, early stopping picked **3,874 trees**.

**Decision cutoff:** instead of 0.5, the cutoff was chosen on the validation set to get the best F1 for "denied". The final rule is:
> deny if the model's **denial probability is 0.679 or more**, otherwise approve

---

## 5. Final results (test set, used only once)

| Model | ROC-AUC | PR-AUC (denied) | Precision (denied) | Recall (denied) | F1 (denied) | Accuracy |
|---|---|---|---|---|---|---|
| Logistic regression | 0.805 | 0.521 | 0.440 | 0.625 | 0.516 | 0.786 |
| **LightGBM** | **0.876** | **0.738** | **0.719** | **0.600** | **0.654** | **0.884** |

**What these numbers mean in simple words:**
- **ROC-AUC 0.876:** if you pick one approved and one denied person, the model ranks them correctly 87.6% of the time (0.5 = guessing)
- **PR-AUC 0.738:** how good the model is at finding denied people. Random guessing would get only 0.18, so the model is about **4x better than random**
- **Precision 0.72:** when the model says "deny", it is right **72%** of the time
- **Recall 0.60:** the model catches **60%** of all people who were really denied
- LightGBM beats the baseline on **every** metric. The biggest jump is in precision (0.44 → 0.72)

**Confusion matrix (LightGBM, 924,279 test applications):**
| | Model says approve | Model says deny |
|---|---|---|
| **Really approved** | 715,762 | 39,656 (good people wrongly denied, 5.3%) |
| **Really denied** | 67,542 (risky people missed) | 101,319 (correctly denied) |

![test curves](figures/test_curves.png)

---

## 6. What drives the model (SHAP)

SHAP shows how much each feature pushes a decision toward approve (+) or deny (−).

| Rank | Feature | Average impact |
|---|---|---|
| 1 | Loan purpose | 0.65 |
| 2 | Debt-to-income | 0.65 |
| 3 | Property value | 0.46 |
| 4 | CLTV | 0.21 |
| 5 | Loan amount | 0.20 |
| 6 | Loan to income (new) | 0.20 |
| 7 | Loan type | 0.19 |
| 8 | State | 0.18 |
| 9 | Property to income (new) | 0.16 |
| 10 | Construction method | 0.12 |

**What the beeswarm plot shows:**
- **High DTI** pushes strongly toward denial (this matches EDA: above 60% DTI, 89% are denied)
- **Home purchase** loans push toward approval, other purposes toward denial
- **Cheap properties**, **manufactured homes** and **FHA loans** push toward denial
- **Having a co-applicant** pushes toward approval
- Both **new ratio features** are in the top 10, so feature engineering helped
- All of this matches what the EDA found, so the model is learning sensible patterns

![shap importance](figures/shap_importance.png)
![shap beeswarm](figures/shap_beeswarm.png)

---

## 7. Reason codes for denied applicants

For each applicant the model denies, the 3 features that pushed most toward denial are given as reasons. This is like the "adverse action notice" that US lenders must send to denied applicants.

**Most common reasons (1,000 denied test applicants):**
| Reason | % of denials where it is a top-3 reason |
|---|---|
| Debt-to-income too high | 59.3% |
| Loan purpose | 54.5% |
| Property value | 32.5% |
| Loan type | 30.5% |
| Construction method (manufactured home) | 28.0% |
| Loan to income | 20.8% |
| CLTV | 17.8% |

**Example applicants:**
| Loan | Income | DTI | CLTV | Purpose | Denial prob. | Top 3 reasons |
|---|---|---|---|---|---|---|
| $365k | $176k | 42% | 102% | Cash-out refi | 0.99 | CLTV, loan purpose, loan amount |
| $985k | $169k | 65% | 62% | Cash-out refi | 0.99 | DTI, loan to income, loan purpose |
| $145k | $26k | 65% | 64% | Cash-out refi | 0.99 | DTI, loan to income, loan purpose |
| $345k | $48k | 65% | 96.5% | Purchase (FHA) | 1.00 | DTI, loan to income, loan type |

These reasons make sense: e.g. someone earning $26k with a $145k loan and 65% DTI is denied mainly for high DTI and borrowing too much compared to income.

---

## 8. Fairness audit (test set)

The model **never saw** race, sex or ethnicity. But other features (like income, state) can be linked to them, so the decisions were checked by group.

- **Disparate impact** = group's approval rate / reference group's rate. **Below 0.8 is a red flag** (the "4/5ths rule")
- **False denial %** = people who were really approved but the model denies

### Race (reference: White)
| Group | Count | Real approval % | Model approval % | Disparate impact | False denial % |
|---|---|---|---|---|---|
| White | 609,084 | 84.3 | 86.5 | 1.000 | 5.1 |
| Race not available | 144,480 | 75.8 | 80.3 | 0.929 | 6.0 |
| Black or African American | 80,948 | 70.3 | 75.4 | **0.872** | **8.3** |
| Asian | 55,807 | 86.2 | 90.5 | 1.047 | 2.2 |
| American Indian or Alaska Native | 6,907 | 71.2 | 74.2 | **0.858** | **8.2** |

### Sex (reference: Male)
| Group | Real approval % | Model approval % | Disparate impact | False denial % |
|---|---|---|---|---|
| Joint | 86.7 | 89.6 | 1.065 | 3.6 |
| Male | 80.9 | 84.2 | 1.000 | 5.8 |
| Female | 77.9 | 79.7 | 0.947 | 7.2 |

### Ethnicity (reference: Not Hispanic)
| Group | Model approval % | Disparate impact | False denial % |
|---|---|---|---|
| Not Hispanic or Latino | 86.1 | 1.000 | 5.1 |
| Hispanic or Latino | 81.2 | 0.943 | 6.1 |

### Age (reference: 35-44)
| Group | Model approval % | Disparate impact | False denial % |
|---|---|---|---|
| 25-34 | 89.0 | 1.027 | 3.4 |
| 35-44 | 86.7 | 1.000 | 4.3 |
| 65-74 | 79.2 | 0.914 | 8.1 |
| >74 | 74.8 | **0.863** | **10.6** |

### What the fairness check shows
- **Every group passes the 4/5ths rule** (all disparate impact values are above 0.8)
- For race the model does **not make the gap bigger** than real life. Real gap Black vs White = 0.834, model gap = 0.872, so the model's gap is a bit **smaller** than what the banks did
- **But error rates are not equal.** Good applicants who are Black (8.3%), American Indian (8.2%), female (7.2%) or over 74 (10.6%) are wrongly denied more often than White (5.1%), male (5.8%) or 35-44 (4.3%) applicants. This is an "equal opportunity" gap
- For **female** and **over 74** applicants the model gap is **slightly bigger** than the real one (female 0.947 vs real 0.963, over 74 0.863 vs real 0.877)
- Likely reason: these groups have lower income on average in the data, and the model uses income-related features. The model also learned from past bank decisions, which may already contain bias

**What could be done next to fix this:** set different cutoffs per group so false denial rates are equal, retrain with fairness constraints (e.g. Fairlearn), or remove `state_code` (it can act as a proxy for race) and see how much fairness improves vs how much accuracy drops.

---

## 9. Limitations

- **No credit score** in public data. A real bank model would be much stronger with it
- The model predicts **what banks decided**, not if the person would actually repay. So it can copy past bias of banks
- Missing income, DTI and CLTV were filled with median/mean on the whole data before splitting (small leakage, should be done on train only)
- Only 2025 data, so the model may not work the same in other years
- Precision/recall cutoff was chosen by best F1. A real bank would choose it using the real cost of a bad loan vs a lost customer

---

## 10. Files

See the project README for the full folder layout and how to re-run every step.

| Where | What it has |
|---|---|
| `src/clean.py` | Data cleaning (13.5M → 6.2M rows); steps in `reports/cleaning_steps.txt` |
| `notebooks/02_eda.ipynb`, `reports/eda_findings.md` | EDA charts and findings |
| `src/features.py` | Ratio features, split, encoding |
| `src/train.py`, `src/evaluate.py` | Both models, cutoff, test results, SHAP, reason codes, fairness |
| `reports/tables/` | Test metrics, SHAP importance, reason codes, fairness tables |
| `reports/figures/` | Confusion matrix, ROC and PR curves, SHAP plots |
| `models/loan_model.joblib` | Saved model + encoder + cutoff (0.679) |

---

## 11. One-line resume summary

> Built a mortgage approval model on 6.1M real HMDA 2025 applications (LightGBM, ROC-AUC 0.876, PR-AUC 0.738 vs 0.521 baseline), removed leaky features, generated SHAP-based denial reason codes, and audited fairness across race, sex, ethnicity and age (all groups pass the 4/5ths rule; found higher false-denial rates for some groups).

---

## 12. Web app (Streamlit)

Run it with:

```bash
uv run streamlit run app.py
```

then open http://localhost:8501.

- **One applicant:** fill in the loan, applicant and property. The decision updates at once, with the denial probability, the 67.9% cutoff, and bars for what pushed toward denial and toward approval (the model's own SHAP values)
- **CSV upload:** upload a file with the same columns as `data/sample/template.csv` (one row per application). Every row gets a decision and a denial probability, the first 500 rows also get their top 3 reasons, and you can download the results. If the file has an `approved` column (1/0), the app also shows how often the model matches the real outcome
- **How the model decides:** inputs, what is never used, top drivers and the fairness table
- `data/sample/sample_applications.csv` has 500 applications from the test set (never seen in training) with their real outcome, to try the upload
- `src/predict.py` holds the scoring code used by the app (same steps as training: ratio features, one-hot, log, LightGBM, cutoff). `uv run pytest` checks it
