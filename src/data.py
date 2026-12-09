"""Loads the four disease datasets into a common (X, y) format.

y = 1 means disease present, 0 means no disease.
Raw files live in data/. Run `python download_data.py` if they are missing.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

DISEASES = {
    "diabetes": "Diabetes (Pima Indians)",
    "heart": "Heart Disease (Cleveland)",
    "breast_cancer": "Breast Cancer (Wisconsin Diagnostic)",
    "kidney": "Chronic Kidney Disease",
}


def load_diabetes():
    cols = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]
    df = pd.read_csv(DATA_DIR / "pima.csv", header=None, names=cols)
    # In this dataset a 0 in these columns really means "not measured"
    for c in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        df[c] = df[c].replace(0, np.nan)
    return df.drop(columns="Outcome"), df["Outcome"]


def load_heart():
    df = pd.read_csv(DATA_DIR / "heart.csv", encoding="utf-8-sig")
    return df.drop(columns="target"), df["target"]


def load_breast_cancer_data():
    d = load_breast_cancer(as_frame=True)
    X = d.data
    # sklearn encodes malignant = 0, benign = 1. Flip so that 1 = disease (malignant).
    y = 1 - d.target
    return X, y


def load_kidney():
    names, rows, in_data = [], [], False
    for line in (DATA_DIR / "ckd.arff").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        low = line.lower()
        if low.startswith("@attribute"):
            names.append(line.split()[1].strip("'"))
        elif low.startswith("@data"):
            in_data = True
        elif in_data:
            rows.append([v.strip() for v in line.split(",")])
    # A few rows in the public file have a stray comma (26 fields instead of 25): drop empty fields
    rows = [r if len(r) == len(names) else [v for v in r if v != ""] for r in rows]
    df = pd.DataFrame(rows, columns=names).replace("?", np.nan)
    y = (df.pop("class") == "ckd").astype(int)
    binary = {"rbc": "abnormal", "pc": "abnormal", "pcc": "present", "ba": "present",
              "htn": "yes", "dm": "yes", "cad": "yes", "appet": "poor",
              "pe": "yes", "ane": "yes"}  # value that maps to 1
    for col, one in binary.items():
        df[col] = np.where(df[col].isna(), np.nan, (df[col] == one).astype(float))
    df = df.apply(pd.to_numeric)
    return df, y


LOADERS = {
    "diabetes": load_diabetes,
    "heart": load_heart,
    "breast_cancer": load_breast_cancer_data,
    "kidney": load_kidney,
}


def load(disease: str):
    X, y = LOADERS[disease]()
    return X.reset_index(drop=True), y.reset_index(drop=True)
