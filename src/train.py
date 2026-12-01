"""Step 3: train the logistic-regression baseline and the LightGBM model, pick the denial cutoff.

    uv run python -m src.train                    # full data (~10 min on a laptop)
    uv run python -m src.train --sample 300000    # quick run on a random sample

Saves models/loan_model.joblib (LightGBM + encoder + cutoff), models/baseline_lr.joblib and
reports/tables/validation_metrics.csv. The test set is not touched here (see evaluate.py).
"""
import argparse
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.config import CAT_COLS, CLEAN_CSV, LOG_COLS, MODEL_DIR, REPORTS_DIR, SCALE_COLS, SEED
from src.features import add_ratios, encode, fit_encoder, split


def load(sample: int | None) -> pd.DataFrame:
    df = pd.read_csv(CLEAN_CSV, engine="pyarrow")
    if sample:
        df = df.sample(sample, random_state=SEED)
    return add_ratios(df)


def best_f1_cutoff(y_true_approved: pd.Series, p_approve: np.ndarray) -> float:
    """Denial-probability cutoff with the best F1 for the 'denied' class."""
    prec, rec, thr = precision_recall_curve(1 - y_true_approved, 1 - p_approve)
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    return float(thr[f1[:-1].argmax()])


def scores(name: str, y: pd.Series, p_approve: np.ndarray) -> dict:
    return {"model": name, "ROC-AUC": roc_auc_score(y, p_approve),
            "PR-AUC (denied)": average_precision_score(1 - y, 1 - p_approve)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sample", type=int, help="train on a random sample of N rows")
    ap.add_argument("--model-dir", default=str(MODEL_DIR))
    ap.add_argument("--reports-dir", default=str(REPORTS_DIR))
    args = ap.parse_args()
    model_dir, tables = Path(args.model_dir), Path(args.reports_dir) / "tables"
    model_dir.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    (X_tr, y_tr, _), (X_va, y_va, _), _ = split(load(args.sample))
    print(f"train {len(X_tr):,}  validation {len(X_va):,}  (approved {y_tr.mean():.1%})")

    enc = fit_encoder(X_tr)
    X_tr_enc, X_va_enc = encode(X_tr, enc), encode(X_va, enc)

    # baseline: logistic regression on scaled features, 500k-row sample (enough for a linear model)
    scaler = StandardScaler().fit(X_tr_enc[SCALE_COLS])
    def scaled(X):
        X = X.copy()
        X[SCALE_COLS] = scaler.transform(X[SCALE_COLS])
        return X
    idx = X_tr_enc.sample(min(500_000, len(X_tr_enc)), random_state=SEED).index
    lr = LogisticRegression(class_weight="balanced", max_iter=1000)
    lr.fit(scaled(X_tr_enc.loc[idx]), y_tr.loc[idx])
    p_lr = lr.predict_proba(scaled(X_va_enc))[:, 1]

    # main model: LightGBM, early stopping on validation AUC
    lgbm = lgb.LGBMClassifier(
        n_estimators=6000, learning_rate=0.05, num_leaves=63, class_weight="balanced",
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=SEED, n_jobs=-1, verbose=-1)
    lgbm.fit(X_tr_enc, y_tr, eval_X=X_va_enc, eval_y=y_va, eval_metric="auc",
             callbacks=[lgb.early_stopping(50), lgb.log_evaluation(250)])
    p_lgb = lgbm.predict_proba(X_va_enc)[:, 1]

    cutoff = best_f1_cutoff(y_va, p_lgb)
    lr_cutoff = best_f1_cutoff(y_va, p_lr)

    joblib.dump({"model": lgbm, "encoder": enc, "cat_cols": CAT_COLS, "log_cols": LOG_COLS,
                 "denial_threshold": cutoff, "feature_columns": list(X_tr_enc.columns)},
                model_dir / "loan_model.joblib")
    joblib.dump({"model": lr, "scaler": scaler, "scale_cols": SCALE_COLS, "denial_threshold": lr_cutoff},
                model_dir / "baseline_lr.joblib")

    val = pd.DataFrame([scores("Logistic regression", y_va, p_lr), scores("LightGBM", y_va, p_lgb)])
    val.round(4).to_csv(tables / "validation_metrics.csv", index=False)
    print(val.round(4).to_string(index=False))
    print(f"trees: {lgbm.best_iteration_}  denial cutoff: {cutoff:.3f}  -> saved to {model_dir}")


if __name__ == "__main__":
    main()
