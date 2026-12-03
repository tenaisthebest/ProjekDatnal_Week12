"""
Logika machine learning untuk klasifikasi Disruption_Occurred
(Global Supply Chain Risk 2026) - KNN, Decision Tree, SVM.

Pengaturan dibuat SAMA dengan notebook ProjekDatnal_Week12.ipynb:
  - fitur  : 5 kolom kategorikal + 5 kolom numerik (sama seperti notebook)
  - target : Disruption_Occurred (0 / 1)
  - split  : test_size=0.25, random_state=4, stratify=y
  - KNN    : K terbaik dicari dari K = 1..59 (error rate terendah di data uji)
  - Tree   : criterion="gini", max_depth=2, random_state=4
  - SVM    : kernel="rbf", C=1.0, gamma="scale"
Bedanya hanya teknis: One-Hot Encoding + StandardScaler dibungkus dalam Pipeline,
sehingga input dari form aplikasi diproses persis seperti data latih.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

CAT_COLS = [
    "Origin_Port",
    "Destination_Port",
    "Transport_Mode",
    "Product_Category",
    "Weather_Condition",
]
NUM_COLS = [
    "Distance_km",
    "Weight_MT",
    "Fuel_Price_Index",
    "Geopolitical_Risk_Score",
    "Carrier_Reliability_Score",
]
FEATURES = CAT_COLS + NUM_COLS
TARGET = "Disruption_Occurred"

TEST_SIZE = 0.25
RANDOM_STATE = 4
K_MAX = 59


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def find_csv(folder: str) -> str | None:
    """Cari file .csv di folder data. Utamakan yang namanya mengandung 'supply'."""
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    if not files:
        return None
    for f in files:
        if "supply" in os.path.basename(f).lower():
            return f
    return files[0]


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Validasi kolom + bersihkan data. Melempar ValueError dengan pesan jelas."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    needed = FEATURES + [TARGET]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(
            "Kolom berikut tidak ditemukan di CSV: " + ", ".join(missing)
            + ". Pastikan memakai file global_supply_chain_risk_2026.csv."
        )

    for c in CAT_COLS:
        df[c] = df[c].astype(str).str.strip()
    for c in NUM_COLS + [TARGET]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=needed).reset_index(drop=True)
    df[TARGET] = df[TARGET].astype(int)

    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Kolom Disruption_Occurred harus berisi 0 atau 1 saja.")
    if df[TARGET].nunique() < 2:
        raise ValueError("Kolom Disruption_Occurred hanya punya 1 kelas; tidak bisa dilatih.")
    if len(df) < 200:
        raise ValueError(f"Data terlalu sedikit ({len(df)} baris) untuk dilatih.")
    return df


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def make_pipeline(clf) -> Pipeline:
    """One-hot (drop first) -> StandardScaler -> classifier."""
    encode = ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                CAT_COLS,
            ),
            ("num", "passthrough", NUM_COLS),
        ]
    )
    pre = Pipeline([("encode", encode), ("scale", StandardScaler())])
    return Pipeline([("pre", pre), ("clf", clf)])


def diagnose_fit(train_acc: float, test_acc: float, baseline: float) -> tuple[str, str]:
    """
    Aturan sederhana (heuristik) untuk underfit / overfit / good fit:
      - Overfit  : akurasi train melebihi akurasi test >= 5 poin persentase
      - Underfit : akurasi train hanya < 3 poin di atas baseline (tebak kelas mayoritas)
      - Good fit : selain itu
    """
    gap = train_acc - test_acc
    if gap >= 0.05:
        return "Overfit", (
            f"Akurasi train ({train_acc:.1%}) jauh lebih tinggi daripada test ({test_acc:.1%}); "
            f"selisih {gap * 100:.1f} poin. Model menghafal data latih."
        )
    if train_acc - baseline < 0.03:
        return "Underfit", (
            f"Akurasi train ({train_acc:.1%}) nyaris sama dengan baseline tebak kelas mayoritas "
            f"({baseline:.1%}). Model terlalu sederhana untuk menangkap pola."
        )
    return "Good fit", (
        f"Akurasi train ({train_acc:.1%}) dan test ({test_acc:.1%}) berdekatan "
        f"(selisih {gap * 100:.1f} poin) dan di atas baseline ({baseline:.1%})."
    )


def train_all(df: pd.DataFrame) -> dict:
    """Latih KNN, Decision Tree, SVM dan hitung seluruh evaluasi."""
    X = df[FEATURES]
    y = df[TARGET]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # ---- cari K terbaik untuk KNN (error rate di data uji, seperti di notebook)
    pre_tmp = make_pipeline(KNeighborsClassifier()).named_steps["pre"].fit(X_tr)
    Z_tr, Z_te = pre_tmp.transform(X_tr), pre_tmp.transform(X_te)
    k_max = int(min(K_MAX, len(X_tr) - 1))
    error_rate = []
    for k in range(1, k_max + 1):
        knn_k = KNeighborsClassifier(n_neighbors=k).fit(Z_tr, y_tr)
        error_rate.append(float(np.mean(knn_k.predict(Z_te) != y_te)))
    best_k = int(np.argmin(error_rate)) + 1

    specs = {
        "KNN": KNeighborsClassifier(n_neighbors=best_k),
        "Decision Tree": DecisionTreeClassifier(
            criterion="gini", max_depth=2, random_state=RANDOM_STATE
        ),
        "SVM": SVC(kernel="rbf", C=1.0, gamma="scale"),
    }

    baseline_test = float(max(y_te.mean(), 1 - y_te.mean()))
    baseline_train = float(max(y_tr.mean(), 1 - y_tr.mean()))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    pipes, rows, details = {}, [], {}
    for name, clf in specs.items():
        pipe = make_pipeline(clf).fit(X_tr, y_tr)
        pred_te = pipe.predict(X_te)
        pred_tr = pipe.predict(X_tr)

        acc_te = accuracy_score(y_te, pred_te)
        acc_tr = accuracy_score(y_tr, pred_tr)
        cv_scores = cross_val_score(make_pipeline(clone(clf)), X, y, cv=cv, scoring="accuracy")
        label, why = diagnose_fit(acc_tr, acc_te, baseline_train)

        pipes[name] = pipe
        rows.append(
            {
                "Model": name,
                "Accuracy": acc_te,
                "Precision": precision_score(y_te, pred_te, zero_division=0),
                "Recall": recall_score(y_te, pred_te, zero_division=0),
                "F1-Score": f1_score(y_te, pred_te, zero_division=0),
            }
        )
        details[name] = {
            "cm": confusion_matrix(y_te, pred_te, labels=[0, 1]),
            "report": classification_report(
                y_te,
                pred_te,
                labels=[0, 1],
                target_names=["No Disruption", "Disruption"],
                zero_division=0,
            ),
            "train_acc": float(acc_tr),
            "test_acc": float(acc_te),
            "gap": float(acc_tr - acc_te),
            "cv_mean": float(cv_scores.mean()),
            "cv_std": float(cv_scores.std()),
            "fit_label": label,
            "fit_reason": why,
        }

    cats = {c: sorted(df[c].unique().tolist()) for c in CAT_COLS}
    nums = {
        c: {
            "min": float(df[c].min()),
            "max": float(df[c].max()),
            "median": float(df[c].median()),
        }
        for c in NUM_COLS
    }

    return {
        "pipes": pipes,
        "metrics": pd.DataFrame(rows),
        "details": details,
        "error_rate": error_rate,
        "best_k": best_k,
        "n_total": int(len(df)),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "baseline_test": baseline_test,
        "baseline_train": baseline_train,
        "disruption_rate": float(y.mean()),
        "cats": cats,
        "nums": nums,
    }


def predict_one(bundle: dict, inputs: dict) -> dict:
    """Prediksi 1 pengiriman dengan ketiga model. Mengembalikan dict per model."""
    row = pd.DataFrame([inputs])[FEATURES]
    out = {}
    for name, pipe in bundle["pipes"].items():
        pred = int(pipe.predict(row)[0])
        proba = None
        try:
            classes = list(pipe.classes_)
            proba = float(pipe.predict_proba(row)[0][classes.index(1)])
        except Exception:  # SVM tanpa probability -> tidak ada probabilitas
            proba = None
        out[name] = {"pred": pred, "proba": proba}
    return out


def tree_feature_names(pipe: Pipeline) -> list[str] | None:
    """Nama fitur setelah one-hot, untuk visualisasi Decision Tree."""
    try:
        names = pipe.named_steps["pre"].get_feature_names_out()
        return [str(n).split("__", 1)[-1] for n in names]
    except Exception:
        return None
