# Week 13 - Evaluation and Deployment (Bagian Classification)

**Kelompok 6** | Topik: Prediksi Disruption Pengiriman (Global Supply Chain Risk 2026)
**Anggota / Metode:** [NAMA] - KNN, Decision Tree, SVM

## 1. Metode evaluasi
Target `Disruption_Occurred` adalah biner (0/1), sehingga dipakai confusion matrix, accuracy, precision,
recall, dan F1-score pada data uji (25%, random_state=4, stratified). Baseline: [..%].

## 2. Hasil numerik
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| KNN (K=[..]) | | | | |
| Decision Tree (depth 2) | | | | |
| SVM (RBF) | | | | |

(Salin dari tab **Evaluasi Model** di aplikasi.) Penjelasan: [model terbaik berdasarkan F1, arti recall vs precision
untuk kasus disruption].

## 3. Underfit / overfit / good fit
| Model | Train | Test | Selisih | CV 5-fold | Diagnosis |
|---|---|---|---|---|---|
(Salin dari tab **Diagnosis Fit**.) Penjelasan: [..]

## 4. Tahapan deploy
1. Memisahkan logika model (`model_utils.py`) dan tampilan (`app.py`).
2. Model dilatih saat aplikasi pertama dibuka dan di-cache (`st.cache_resource`).
3. Form input 10 fitur, prediksi dari 3 model, tab evaluasi dan diagnosis fit.
4. Push ke GitHub (repo: [LINK REPO]).
5. Deploy di Streamlit Community Cloud (main file: `app.py`).

## 5. Link hasil deploy
**URL:** https://[NAMA-APP].streamlit.app

## 6. Kode
Lampirkan `app.py` dan `model_utils.py` (atau link repo GitHub).
