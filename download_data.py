"""Re-download the raw datasets into data/ (breast cancer ships with scikit-learn)."""
import urllib.request
from pathlib import Path

D = Path(__file__).resolve().parent / "data"
D.mkdir(exist_ok=True)
FILES = {
    "pima.csv": "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",
    "heart.csv": "https://raw.githubusercontent.com/kb22/Heart-Disease-Prediction/master/dataset.csv",
    "ckd.arff": "https://raw.githubusercontent.com/Atharvamore331/Chronic_Kidney_Disease_Predicition/main/Chronic_Kidney_Disease/chronic_kidney_disease.arff",
}
for name, url in FILES.items():
    print("downloading", name)
    urllib.request.urlretrieve(url, D / name)
print("done")
