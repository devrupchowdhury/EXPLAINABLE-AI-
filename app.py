"""Streamlit app: pick a disease, enter patient values, get a prediction + SHAP and LIME explanations.
Run:  streamlit run app.py     (after `python train.py`)
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

from src.data import DISEASES, load
from src.explain import lime_explain, lime_explainer, shap_explanation

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Explainable Multi-Disease Detection", layout="wide")
st.title("Explainable AI for Multi-Disease Detection")
st.caption("Educational demo. Not a medical device and not a substitute for diagnosis.")

disease = st.sidebar.selectbox("Disease", list(DISEASES), format_func=DISEASES.get)
model_path = ROOT / "models" / f"{disease}.joblib"
if not model_path.exists():
    st.error("No trained model found. Run `python train.py` first.")
    st.stop()


@st.cache_resource
def get_model(d):
    meta = json.loads((ROOT / "models" / f"{d}_meta.json").read_text())
    X, y = load(d)
    return joblib.load(ROOT / "models" / f"{d}.joblib"), meta, X, lime_explainer(X)


pipe, meta, X_train, lime_exp = get_model(disease)
st.sidebar.write(f"**Model:** {meta['model']}")

st.subheader(f"Patient values: {meta['title']}")
cols = st.columns(3)
values = {}
for i, (name, info) in enumerate(meta["features"].items()):
    values[name] = cols[i % 3].number_input(
        name, value=float(info["median"]),
        min_value=float(info["min"]) - abs(info["max"] - info["min"]),
        max_value=float(info["max"]) + abs(info["max"] - info["min"]),
        format="%.3f")

if st.button("Predict and explain", type="primary"):
    row = pd.DataFrame([values], columns=X_train.columns)
    prob = float(pipe.predict_proba(row)[0, 1])
    st.metric("Predicted probability of disease", f"{prob:.1%}")
    (st.error if prob >= 0.5 else st.success)(
        "Model output: disease likely" if prob >= 0.5 else "Model output: disease unlikely")

    left, right = st.columns(2)
    with left:
        st.markdown("#### SHAP: how each feature moved this prediction")
        exp = shap_explanation(pipe, X_train, row)
        shap.plots.waterfall(exp[0], show=False)
        fig = plt.gcf(); fig.set_size_inches(7, 5)
        st.pyplot(fig); plt.close(fig)
        st.caption("Red pushes toward disease, blue pushes away. Values shown are standardised.")
    with right:
        st.markdown("#### LIME: local explanation")
        lx = lime_explain(pipe, lime_exp, row.iloc[0], X_train.columns)
        fig = lx.as_pyplot_figure(); fig.set_size_inches(7, 5); fig.tight_layout()
        st.pyplot(fig); plt.close(fig)
        st.caption("Green supports 'Disease', red supports 'No disease'.")

with st.expander("Global importance (SHAP, test-style sample)"):
    exp_all = shap_explanation(pipe, X_train, X_train.sample(min(150, len(X_train)), random_state=0))
    shap.plots.bar(exp_all, show=False)
    fig = plt.gcf(); st.pyplot(fig); plt.close(fig)
