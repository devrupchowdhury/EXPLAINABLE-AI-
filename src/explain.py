"""SHAP and LIME helpers. Both explain the probability of the 'disease' class."""
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from .models import preprocess


def shap_explanation(pipe, X_background, X):
    """Return a shap.Explanation (values for the disease class) for rows of X."""
    clf = pipe[-1]
    bg, Xt = preprocess(pipe, X_background), preprocess(pipe, X)
    if hasattr(clf, "coef_"):                       # Logistic Regression
        explainer = shap.LinearExplainer(clf, bg)
    else:                                           # Random Forest / XGBoost
        explainer = shap.TreeExplainer(clf)
    exp = explainer(Xt)
    if exp.values.ndim == 3:                        # sklearn forests give one slice per class
        exp = exp[:, :, 1]
    return exp


def lime_explainer(X_train):
    filled = X_train.fillna(X_train.median())
    return LimeTabularExplainer(
        filled.values, feature_names=list(X_train.columns),
        class_names=["No disease", "Disease"], mode="classification",
        discretize_continuous=True, random_state=42)


def lime_explain(pipe, explainer, row: pd.Series, columns, num_features=8):
    def predict(arr):
        return pipe.predict_proba(pd.DataFrame(arr, columns=columns))
    return explainer.explain_instance(row.values.astype(float), predict,
                                      num_features=num_features)
