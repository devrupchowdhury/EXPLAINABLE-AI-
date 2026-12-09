# Explainable AI for Multi-Disease Detection

Predicts **diabetes, heart disease, breast cancer and chronic kidney disease** from clinical tabular data
and explains every prediction with **SHAP** and **LIME**. Includes a Streamlit app.

## Project structure
```
app.py                 Streamlit web app (predict + explain)
train.py               Train, compare, evaluate and explain all diseases
download_data.py       Re-download raw datasets
src/data.py            Dataset loaders and cleaning
src/models.py          Pipelines: impute -> scale -> classifier
src/explain.py         SHAP and LIME helpers
data/                  Raw datasets
models/                Saved best model + metadata per disease
reports/               Plots, LIME HTML, results.csv
```

## How to run
```
pip install -r requirements.txt
python train.py            # trains all four diseases, writes models/ and reports/
streamlit run app.py       # opens the web app
```
Train one disease only: `python train.py heart`

## Method
1. **Data:** Pima Indians Diabetes, Cleveland Heart Disease, Breast Cancer Wisconsin (from scikit-learn), UCI Chronic Kidney Disease. Label 1 = disease present.
2. **Preprocessing:** hidden zeros in Pima columns treated as missing; categorical kidney columns encoded 0/1; median imputation and standard scaling inside a scikit-learn Pipeline (no leakage).
3. **Models:** Logistic Regression, Random Forest, XGBoost with class weighting. 80/20 stratified split.
4. **Selection:** best model per disease = highest 5-fold cross-validated ROC-AUC on the training set; metrics reported on the untouched test set.
5. **Explainability:** SHAP summary and bar plots (global), SHAP waterfall (one patient), LIME (same patient).

## Results (held-out test set)
| Disease | Model | CV ROC-AUC | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| diabetes | Logistic Regression | 0.844 | 0.734 | 0.603 | 0.704 | 0.65 | 0.813 |
| diabetes | Random Forest | 0.824 | 0.747 | 0.623 | 0.704 | 0.661 | 0.831 |
| diabetes | XGBoost | 0.801 | 0.76 | 0.673 | 0.611 | 0.641 | 0.821 |
| heart | Logistic Regression | 0.889 | 0.787 | 0.763 | 0.879 | 0.817 | 0.871 |
| heart | Random Forest | 0.884 | 0.82 | 0.775 | 0.939 | 0.849 | 0.906 |
| heart | XGBoost | 0.857 | 0.787 | 0.75 | 0.909 | 0.822 | 0.847 |
| breast_cancer | Logistic Regression | 0.995 | 0.974 | 0.976 | 0.952 | 0.964 | 0.995 |
| breast_cancer | Random Forest | 0.99 | 0.974 | 1.0 | 0.929 | 0.963 | 0.998 |
| breast_cancer | XGBoost | 0.994 | 0.956 | 1.0 | 0.881 | 0.937 | 0.994 |
| kidney | Logistic Regression | 1.0 | 0.975 | 1.0 | 0.96 | 0.98 | 1.0 |
| kidney | Random Forest | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| kidney | XGBoost | 0.998 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

Notes:
- Recall is the key metric in medical screening, since a missed case costs more than a false alarm.
- Kidney results are near perfect because that dataset is small and highly separable. Treat it with caution.
- For Logistic Regression, the SHAP waterfall axis is in log-odds; for tree models it follows the model's own output scale.
- Test sets are small (a few dozen to ~115 patients), so differences between models are within noise.

## Limitations
Small public datasets, no external validation, explanations describe the model (not biology), LIME varies slightly between runs. Not for clinical use.
