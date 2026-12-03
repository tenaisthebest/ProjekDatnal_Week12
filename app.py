import streamlit as st
import pandas as pd
from pathlib import Path
import joblib

st.set_page_config(page_title="Supply Chain Risk Classification", page_icon="📦", layout="wide")

st.title("Supply Chain Risk Classification")
st.write("Prediksi potensi terjadinya gangguan (*disruption*) pada pengiriman.")

MODEL_PATH = Path("models/svm_pipeline.pkl")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

model = load_model()

st.subheader("Prediksi Disruption")
st.info(
    "Template aplikasi sudah disiapkan. Sebelum digunakan untuk prediksi, "
    "letakkan model pipeline hasil training di `models/svm_pipeline.pkl` "
    "dan sesuaikan input di bawah dengan fitur serta preprocessing pada notebook."
)

# TODO: Ganti contoh input berikut dengan seluruh fitur yang benar-benar digunakan
# saat training model. Nama kolom dan urutannya harus sama dengan pipeline training.
with st.form("prediction_form"):
    st.caption("Contoh input sementara — sesuaikan dengan fitur model final.")
    distance = st.number_input("Distance (km)", min_value=0.0, value=1000.0)
    weight = st.number_input("Weight (MT)", min_value=0.0, value=10.0)
    weather = st.selectbox("Weather Condition", ["Clear", "Rain", "Storm", "Fog"])
    geopolitical_risk = st.number_input(
        "Geopolitical Risk Score", min_value=0.0, max_value=10.0, value=5.0
    )
    submitted = st.form_submit_button("Predict")

if submitted:
    if model is None:
        st.error("Model belum tersedia. Simpan pipeline hasil training sebagai `models/svm_pipeline.pkl`.")
    else:
        # TODO: Samakan nama kolom dan fitur berikut dengan pipeline training.
        sample = pd.DataFrame([{
            "Distance_km": distance,
            "Weight_MT": weight,
            "Weather_Condition": weather,
            "Geopolitical_Risk_Score": geopolitical_risk,
        }])
        try:
            prediction = model.predict(sample)[0]
            if int(prediction) == 1:
                st.warning("Prediksi: Disruption")
            else:
                st.success("Prediksi: No Disruption")
        except Exception as exc:
            st.error(
                "Prediksi belum berhasil. Periksa kembali kesesuaian fitur dan preprocessing "
                f"antara aplikasi dan model. Detail: {exc}"
            )

st.divider()
st.subheader("Informasi Model")
st.write("Model utama yang direncanakan: Support Vector Machine (SVM).")
st.caption("Gunakan hasil evaluasi pada laporan/notebook sebagai sumber angka performa model.")
