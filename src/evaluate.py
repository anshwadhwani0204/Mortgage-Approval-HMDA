"""Step 4: final results on the untouched test set, SHAP drivers, reason codes and the fairness audit.

    uv run python -m src.evaluate                    # needs models/ from src.train
    uv run python -m src.evaluate --sample 300000    # same sample as a quick train run

Writes reports/tables/*.csv and reports/figures/*.png.
"""
import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)

from src.config import MODEL_DIR, REPORTS_DIR, SEED
from src.features import encode, split
from src.predict import group_contributions, top_reasons
from src.train import load

FAIRNESS = [("derived_race", "White"), ("derived_sex", "Male"),
            ("derived_ethnicity", "Not Hispanic or Latino"), ("applicant_age", "35-44")]


def metrics(name: str, y, p_approve, cutoff: float) -> dict:
    deny_true, p_deny = 1 - y, 1 - p_approve
    deny_pred = (p_deny >= cutoff).astype(int)
    return {"model": name, "ROC-AUC": roc_auc_score(y, p_approve),
            "PR-AUC (denied)": average_precision_score(deny_true, p_deny),
            "precision (denied)": precision_score(deny_true, deny_pred),
            "recall (denied)": recall_score(deny_true, deny_pred),
            "F1 (denied)": f1_score(deny_true, deny_pred),
            "accuracy": (deny_pred == deny_true).mean(), "denial threshold": cutoff}


def fairness(fair: pd.DataFrame, col: str, ref: str, min_count: int = 1_000) -> pd.DataFrame:
    """Approval rates and error rates per group. Disparate impact below 0.8 fails the 4/5ths rule."""
    g = fair.groupby(col)
    out = pd.DataFrame({"count": g.size(),
                        "actual approval %": g["actual"].mean() * 100,
                        "predicted approval %": g["pred"].mean() * 100})
    out["false denial %"] = (1 - fair[fair.actual == 1].groupby(col)["pred"].mean()) * 100
    out["missed denial %"] = fair[fair.actual == 0].groupby(col)["pred"].mean() * 100
    out["disparate impact"] = out["predicted approval %"] / out.loc[ref, "predicted approval %"]
    return out[out["count"] >= min_count].sort_values("count", ascending=False).round(3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sample", type=int, help="use the same random sample as src.train --sample")
    ap.add_argument("--model-dir", default=str(MODEL_DIR))
    ap.add_argument("--reports-dir", default=str(REPORTS_DIR))
    args = ap.parse_args()
    figures, tables = Path(args.reports_dir) / "figures", Path(args.reports_dir) / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    main_b = joblib.load(Path(args.model_dir) / "loan_model.joblib")
    lr_b = joblib.load(Path(args.model_dir) / "baseline_lr.joblib")
    model, enc, cutoff = main_b["model"], main_b["encoder"], main_b["denial_threshold"]

    _, (X_va, _, _), (X_te, y_te, a_te) = split(load(args.sample))
    X_va_enc = encode(X_va, enc)[main_b["feature_columns"]]
    X_te_enc = encode(X_te, enc)[main_b["feature_columns"]]

    # ---- test metrics (the test set is used only here) ----
    X_te_lr = X_te_enc.copy()
    X_te_lr[lr_b["scale_cols"]] = lr_b["scaler"].transform(X_te_lr[lr_b["scale_cols"]])
    p_lr = lr_b["model"].predict_proba(X_te_lr[lr_b["model"].feature_names_in_])[:, 1]
    p_lgb = model.predict_proba(X_te_enc)[:, 1]
    rows = [metrics("Logistic regression", y_te, p_lr, lr_b["denial_threshold"])]
    curves = [("Logistic regression", p_lr)]
    rf_path = Path(args.model_dir) / "challenger_rf.joblib"
    if rf_path.exists():   # challenger from src.train_rf
        rf_b = joblib.load(rf_path)
        p_rf = rf_b["model"].predict_proba(X_te_enc)[:, 1]
        rows.append(metrics("Random forest", y_te, p_rf, rf_b["denial_threshold"]))
        curves.append(("Random forest", p_rf))
    rows.append(metrics("LightGBM", y_te, p_lgb, cutoff))
    curves.append(("LightGBM", p_lgb))
    res = pd.DataFrame(rows).set_index("model").round(4)
    res.to_csv(tables / "test_metrics.csv")
    print(res.to_string(), "\n")

    deny_true, deny_pred = 1 - y_te, ((1 - p_lgb) >= cutoff).astype(int)
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    ConfusionMatrixDisplay(confusion_matrix(deny_true, deny_pred), display_labels=["Approved", "Denied"]
                           ).plot(ax=ax[0], values_format=",", colorbar=False)
    ax[0].set_title("LightGBM confusion matrix (test)")
    for name, p in curves:
        fpr, tpr, _ = roc_curve(y_te, p)
        ax[1].plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_te, p):.3f})")
        pr, rc, _ = precision_recall_curve(deny_true, 1 - p)
        ax[2].plot(rc, pr, label=f"{name} (AP {average_precision_score(deny_true, 1 - p):.3f})")
    ax[1].plot([0, 1], [0, 1], "k--", label="random")
    ax[2].axhline(deny_true.mean(), color="k", linestyle="--", label="random")
    ax[1].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC curve")
    ax[2].set(xlabel="recall (denied)", ylabel="precision (denied)", title="Precision-recall curve (denied)")
    ax[1].legend(); ax[2].legend()
    fig.tight_layout(); fig.savefig(figures / "test_curves.png", dpi=120); plt.close(fig)

    # ---- SHAP: what drives the model (5,000 validation rows) ----
    X_shap = X_va_enc.sample(min(5_000, len(X_va_enc)), random_state=SEED)
    raw = model.booster_.predict(X_shap, pred_contrib=True)
    importance = group_contributions(model, X_shap).abs().mean().sort_values(ascending=False)
    importance.rename("mean |SHAP|").to_csv(tables / "shap_importance.csv")
    print(importance.round(3).head(10).to_string(), "\n")
    importance.sort_values().plot.barh(figsize=(8, 6), color="#0FA4AF", title="Feature importance (mean |SHAP|)")
    plt.tight_layout(); plt.savefig(figures / "shap_importance.png", dpi=120); plt.close()
    shap.plots.beeswarm(shap.Explanation(raw[:, :-1], base_values=raw[:, -1], data=X_shap.values,
                                         feature_names=list(X_shap.columns)), max_display=15, show=False)
    plt.savefig(figures / "shap_beeswarm.png", dpi=120, bbox_inches="tight"); plt.close()

    # ---- reason codes for 1,000 applicants the model denies ----
    denied = X_te_enc[(1 - p_lgb) >= cutoff]
    denied = denied.sample(min(1_000, len(denied)), random_state=SEED)
    reasons = top_reasons(group_contributions(model, denied))
    share = (pd.Series([r for rs in reasons for r in rs.split(", ") if r]).value_counts() / len(reasons) * 100)
    share.round(1).rename("% of denials").to_csv(tables / "reason_codes_share.csv")
    ex = X_te.loc[reasons.index[:5]].copy()
    ex["denial probability"] = (1 - model.predict_proba(denied.loc[ex.index])[:, 1]).round(3)
    ex["top 3 reasons"] = reasons.iloc[:5].values
    ex.to_csv(tables / "reason_code_examples.csv")

    # ---- fairness audit on the test set ----
    fair = a_te.copy()
    fair["applicant_age"] = X_te["applicant_age"].values
    fair["actual"], fair["pred"] = y_te.values, ((1 - p_lgb) < cutoff).astype(int)
    for col, ref in FAIRNESS:
        t = fairness(fair, col, ref)
        t.to_csv(tables / f"fairness_{col}.csv")
        print(f"{col}: lowest disparate impact {t['disparate impact'].min():.3f} ({t['disparate impact'].idxmin()})")
    print(f"\nsaved tables to {tables} and figures to {figures}")


if __name__ == "__main__":
    main()
