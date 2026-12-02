"""Challenger: a random forest on the same split and inputs as LightGBM.

    uv run python -m src.train_rf                    # all 4.3M training rows
    uv run python -m src.train_rf --train-rows 1000000   # a sample: less memory, faster
    uv run python -m src.train_rf --sample 300000    # quick run

Trains on the whole training set by default (or --train-rows N for a sample), picks its own best-F1
denial cutoff on validation, and saves models/challenger_rf.joblib. Adds its row to reports/tables/validation_metrics.csv.
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.config import MODEL_DIR, REPORTS_DIR, SEED
from src.features import encode, split
from src.train import best_f1_cutoff, load, scores


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sample", type=int, help="use a random sample of N rows (same as src.train --sample)")
    ap.add_argument("--train-rows", type=int, help="train on a random sample of N training rows (default: all)")
    ap.add_argument("--model-dir", default=str(MODEL_DIR))
    ap.add_argument("--reports-dir", default=str(REPORTS_DIR))
    args = ap.parse_args()
    model_dir, tables = Path(args.model_dir), Path(args.reports_dir) / "tables"

    # same encoder and column order as the main model, so all models see identical inputs
    main = joblib.load(model_dir / "loan_model.joblib")
    enc, cols = main["encoder"], main["feature_columns"]
    (X_tr, y_tr, _), (X_va, y_va, _), _ = split(load(args.sample))
    idx = X_tr.sample(min(args.train_rows or len(X_tr), len(X_tr)), random_state=SEED).index
    X_fit = encode(X_tr.loc[idx], enc)[cols]

    rf = RandomForestClassifier(
        n_estimators=150, max_features="sqrt", min_samples_leaf=200,   # leaf size keeps the file small
        class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)
    rf.fit(X_fit, y_tr.loc[idx])

    p = rf.predict_proba(encode(X_va, enc)[cols])[:, 1]
    cutoff = best_f1_cutoff(y_va, p)
    joblib.dump({"model": rf, "denial_threshold": cutoff, "train_rows": len(idx)},
                model_dir / "challenger_rf.joblib", compress=3)

    path = tables / "validation_metrics.csv"
    val = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if "model" in val:
        val = val[val["model"] != "Random forest"]
    val = pd.concat([val, pd.DataFrame([scores("Random forest", y_va, p)]).round(4)], ignore_index=True)
    val.to_csv(path, index=False)
    print(val.to_string(index=False))
    print(f"random forest: {len(idx):,} training rows, denial cutoff {cutoff:.3f} -> {model_dir}/challenger_rf.joblib")


if __name__ == "__main__":
    main()
