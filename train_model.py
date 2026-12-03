"""
Template training untuk deployment.

PENTING:
1. Ganti nama file CSV sesuai file dataset yang digunakan.
2. Samakan daftar fitur dan preprocessing dengan notebook final.
3. Jangan memasukkan Lead_Time_Days jika tujuan prediksi dilakukan sebelum
   pengiriman selesai (fitur tersebut baru diketahui setelah proses pengiriman).
4. Simpan seluruh preprocessing + model sebagai satu pipeline.
"""

from pathlib import Path
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

DATA_PATH = Path("data/PUT_DATASET_CSV_HERE.csv")
MODEL_PATH = Path("models/svm_pipeline.pkl")
TARGET = "Disruption_Occurred"

# TODO: Sesuaikan fitur ini dengan notebook training final.
NUMERIC_FEATURES = [
    "Distance_km",
    "Weight_MT",
    "Fuel_Price_Index",
    "Geopolitical_Risk_Score",
    "Carrier_Reliability_Score",
]
CATEGORICAL_FEATURES = [
    "Origin_Port",
    "Destination_Port",
    "Transport_Mode",
    "Product_Category",
    "Weather_Condition",
]

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {DATA_PATH}. Letakkan CSV di folder data "
            "dan perbarui DATA_PATH."
        )

    df = pd.read_csv(DATA_PATH)
    required = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Kolom berikut tidak ditemukan di dataset: {missing}")

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    pipeline = Pipeline([
        ("preprocess", preprocess),
        ("model", SVC(kernel="rbf", C=1.0, gamma="scale")),
    ])

    pipeline.fit(X, y)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Pipeline tersimpan di: {MODEL_PATH}")

if __name__ == "__main__":
    main()
