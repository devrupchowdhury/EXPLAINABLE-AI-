"""Train, evaluate and explain all four disease models.

Usage:  python train.py            (all diseases)
        python train.py heart      (one disease)
Outputs: models/<disease>.joblib, models/<disease>_meta.json,
         reports/<disease>/*.png, reports/lime_<disease>.html, reports/results.csv
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from src.data import DISEASES, load
from src.explain import lime_explain, lime_explainer, shap_explanation
from src.models import SEED, make_models

ROOT = Path(__file__).resolve().parent
(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "reports").mkdir(exist_ok=True)


def run(disease: str):
    print(f"\n=== {DISEASES[disease]} ===")
    X, y = load(disease)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y,
                                              random_state=SEED)
    out = ROOT / "reports" / disease
    out.mkdir(exist_ok=True)

    # 1. Compare models with 5-fold CV on the training set, report on the held-out test set
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows, fitted = [], {}
    for name, pipe in make_models().items():
        cv_auc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc").mean()
        pipe.fit(X_tr, y_tr)
        pred, proba = pipe.predict(X_te), pipe.predict_proba(X_te)[:, 1]
        rows.append({"Disease": disease, "Model": name,
                     "CV ROC-AUC": round(cv_auc, 3),
                     "Accuracy": round(accuracy_score(y_te, pred), 3),
                     "Precision": round(precision_score(y_te, pred), 3),
                     "Recall": round(recall_score(y_te, pred), 3),
                     "F1": round(f1_score(y_te, pred), 3),
                     "ROC-AUC": round(roc_auc_score(y_te, proba), 3)})
        fitted[name] = pipe
        print(rows[-1])
    res = pd.DataFrame(rows)

    # 2. Best model = highest cross-validated ROC-AUC (chosen without looking at the test set)
    best_name = res.loc[res["CV ROC-AUC"].idxmax(), "Model"]
    best = fitted[best_name]
    print("Best model:", best_name)
    joblib.dump(best, ROOT / "models" / f"{disease}.joblib")

    # 3. Evaluation plots
    fig, ax = plt.subplots(figsize=(5, 4))
    for name, pipe in fitted.items():
        RocCurveDisplay.from_estimator(pipe, X_te, y_te, name=name, ax=ax)
    ax.set_title(f"ROC curves: {disease}")
    fig.tight_layout(); fig.savefig(out / "roc_curves.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_estimator(best, X_te, y_te, display_labels=["No", "Yes"],
                                          ax=ax, colorbar=False)
    ax.set_title(f"{best_name}: confusion matrix")
    fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=150); plt.close(fig)

    # 4. SHAP: global (summary + bar) and local (waterfall for one test patient)
    exp = shap_explanation(best, X_tr, X_te)
    shap.summary_plot(exp.values, exp.data, feature_names=list(X.columns), show=False)
    plt.title("SHAP summary"); plt.tight_layout()
    plt.savefig(out / "shap_summary.png", dpi=150, bbox_inches="tight"); plt.close()

    shap.plots.bar(exp, show=False)
    plt.tight_layout(); plt.savefig(out / "shap_bar.png", dpi=150, bbox_inches="tight"); plt.close()

    idx = int(y_te.reset_index(drop=True).idxmax())      # first positive case in the test set
    shap.plots.waterfall(exp[idx], show=False)
    plt.tight_layout(); plt.savefig(out / "shap_waterfall_example.png", dpi=150,
                                    bbox_inches="tight"); plt.close()

    # 5. LIME on the same patient
    lime_exp = lime_explainer(X_tr)
    row = X_te.iloc[idx].fillna(X_tr.median())
    lx = lime_explain(best, lime_exp, row, X.columns)
    lx.save_to_file(str(ROOT / "reports" / f"lime_{disease}.html"))
    fig = lx.as_pyplot_figure(); fig.tight_layout()
    fig.savefig(out / "lime_example.png", dpi=150); plt.close(fig)

    # 6. Metadata for the web app
    meta = {"disease": disease, "title": DISEASES[disease], "model": best_name,
            "features": {c: {"min": float(X[c].min()), "max": float(X[c].max()),
                             "median": float(X[c].median())} for c in X.columns}}
    (ROOT / "models" / f"{disease}_meta.json").write_text(json.dumps(meta, indent=2))
    return res


if __name__ == "__main__":
    targets = sys.argv[1:] or list(DISEASES)
    all_res = pd.concat([run(d) for d in targets], ignore_index=True)
    all_res.to_csv(ROOT / "reports" / "results.csv", index=False)
    print("\n", all_res.to_string(index=False))
