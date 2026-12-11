"""Latih ulang model CKD dan buat metrics.json.

Versi script dari notebook Data/Praktikum_14.ipynb (alur yang sama, hasil yang sama).
Jalankan dari folder Praktikum_14:  python train_model.py
Menghasilkan: model_ckd.pkl dan metrics.json
"""
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "Data" / "kidney_disease.csv"

NUM_COLS = ["age", "bp", "sg", "al", "su", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc"]
CAT_COLS = ["rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"]
FITUR = NUM_COLS + CAT_COLS

# ---------------------------------------------------------------- Data
df = pd.read_csv(DATA_PATH).drop(columns=["id"], errors="ignore")
for c in df.select_dtypes(include="object").columns:  # hapus spasi/tab, '?' -> NaN
    df[c] = df[c].astype(str).str.strip().replace({"?": np.nan, "nan": np.nan, "": np.nan})
for c in NUM_COLS:
    df[c] = pd.to_numeric(df[c], errors="coerce")
# Target eksplisit: 'ckd' -> 1, selain itu -> 0 (jangan pakai str.contains, 'notckd' ikut cocok)
df["target"] = (df["classification"].str.lower() == "ckd").astype(int)
print("Ukuran data:", df.shape, "| CKD:", df["target"].sum(), "| non-CKD:", (df["target"] == 0).sum())

X, y = df[FITUR], df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

# ---------------------------------------------------------------- Pipeline
preprocessor = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler())]), NUM_COLS),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CAT_COLS),
])

model_configs = {
    "Decision Tree": (
        DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        {"clf__max_depth": [3, 5, 7, None], "clf__min_samples_leaf": [1, 2, 5],
         "clf__criterion": ["gini", "entropy"]}),
    "Random Forest": (
        RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        {"clf__n_estimators": [100, 200, 300], "clf__max_depth": [5, 10, None],
         "clf__min_samples_leaf": [1, 2, 4]}),
    "Gradient Boosting": (
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {"clf__n_estimators": [100, 200], "clf__learning_rate": [0.05, 0.1], "clf__max_depth": [2, 3]}),
    "SVM": (
        SVC(probability=True, class_weight="balanced", random_state=RANDOM_STATE),
        {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.1], "clf__kernel": ["rbf", "linear"]}),
}
INTERPRETABILITAS = {"Decision Tree": 5, "Random Forest": 3, "Gradient Boosting": 2, "SVM": 2}

# ---------------------------------------------------------------- Training + evaluasi
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
models, tabel = {}, []
for nama, (clf, params) in model_configs.items():
    search = RandomizedSearchCV(Pipeline([("prep", preprocessor), ("clf", clf)]), params,
                                n_iter=8, scoring="f1", cv=skf, random_state=RANDOM_STATE, n_jobs=-1)
    search.fit(X_train, y_train)
    m = search.best_estimator_
    pred, proba = m.predict(X_test), m.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    f1_cv = float(search.best_score_)
    models[nama] = m
    tabel.append({
        "model": nama,
        "f1_cv": f1_cv,
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred)),
        "recall": float(recall_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "interpretability": INTERPRETABILITAS[nama],
        "skor_gabungan": 0.7 * f1_cv + 0.3 * INTERPRETABILITAS[nama] / 5,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "params": {k.replace("clf__", ""): v for k, v in search.best_params_.items()},
    })
    print(f"{nama:18s} F1 CV={f1_cv:.3f} | test acc={tabel[-1]['accuracy']:.3f} recall={tabel[-1]['recall']:.3f}")

# Pilih berdasarkan F1 CV; jika seri, pakai skor gabungan
terbaik = max(tabel, key=lambda r: (round(r["f1_cv"], 3), r["skor_gabungan"]))
nama_terpilih = terbaik["model"]
model_terpilih = models[nama_terpilih]
for r in tabel:
    r["dipakai"] = r["model"] == nama_terpilih
print("\nModel terpilih:", nama_terpilih)

# ---------------------------------------------------------------- Simpan
joblib.dump(model_terpilih, BASE / "model_ckd.pkl")
metrics = {
    "model_terpilih": nama_terpilih,
    "accuracy": terbaik["accuracy"], "precision": terbaik["precision"], "recall": terbaik["recall"],
    "f1": terbaik["f1"], "roc_auc": terbaik["roc_auc"],
    "n_total": int(len(df)), "n_train": int(len(X_train)), "n_test": int(len(X_test)),
    "n_ckd": int(y.sum()), "n_notckd": int((y == 0).sum()), "n_fitur": len(FITUR),
    "tabel": tabel,
}
with open(BASE / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2, default=str)
print("Tersimpan: model_ckd.pkl dan metrics.json")
