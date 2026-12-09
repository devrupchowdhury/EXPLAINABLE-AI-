from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42


def make_models():
    clfs = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1,
                                 eval_metric="logloss", random_state=SEED),
    }
    return {name: Pipeline([("impute", SimpleImputer(strategy="median")),
                            ("scale", StandardScaler()),
                            ("clf", clf)])
            for name, clf in clfs.items()}


def preprocess(pipe, X):
    """Apply the imputer and scaler of a fitted pipeline (everything except the classifier)."""
    import pandas as pd
    Xt = pipe[:-1].transform(X)
    return pd.DataFrame(Xt, columns=X.columns, index=X.index)
