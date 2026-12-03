"""
Streamlit app - Klasifikasi Disruption Pengiriman (Global Supply Chain Risk 2026)
Metode: KNN, Decision Tree, SVM  |  Kelompok 6 - Data Analysis Practicum (Week 13)

Jalankan:  streamlit run app.py
"""
import io
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.tree import plot_tree

import model_utils as mu

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

st.set_page_config(
    page_title="Prediksi Disruption Supply Chain",
    page_icon=":package:",
    layout="wide",
)


# --------------------------------------------------------------------------
# Loading data & training (di-cache supaya tidak dilatih ulang tiap klik)
# --------------------------------------------------------------------------
@st.cache_data(show_spinner="Membaca dataset...")
def load_from_path(path: str) -> pd.DataFrame:
    return mu.clean_dataset(pd.read_csv(path))


@st.cache_resource(show_spinner="Melatih model KNN, Decision Tree, dan SVM (sekitar 10-40 detik)...")
def get_bundle(df: pd.DataFrame) -> dict:
    return mu.train_all(df)


st.title("Prediksi Disruption Pengiriman")
st.caption(
    "Global Supply Chain Risk 2026 - klasifikasi **Disruption_Occurred** "
    "(0 = tidak terjadi, 1 = terjadi) dengan KNN, Decision Tree, dan SVM."
)

# ---- sumber data -------------------------------------------------------------
csv_path = mu.find_csv(DATA_DIR)
with st.sidebar:
    st.header("Dataset")
    if csv_path:
        st.success("Dataset terdeteksi: " + os.path.basename(csv_path))
    else:
        st.warning("Belum ada file .csv di folder `data/`.")
    uploaded = st.file_uploader("Atau upload CSV (opsional)", type=["csv"])
    st.markdown("---")
    st.caption("Kelompok 6 - IS388 Data Analysis Practicum, Week 13: Evaluation and Deployment")

try:
    if uploaded is not None:
        df = mu.clean_dataset(pd.read_csv(io.BytesIO(uploaded.getvalue())))
    elif csv_path:
        df = load_from_path(csv_path)
    else:
        st.info(
            "Letakkan file **global_supply_chain_risk_2026.csv** di folder `data/` "
            "atau upload lewat panel di sebelah kiri."
        )
        st.stop()
except ValueError as e:
    st.error(str(e))
    st.stop()
except Exception as e:  # file rusak / bukan CSV
    st.error(f"Gagal membaca CSV: {e}")
    st.stop()

bundle = get_bundle(df)
metrics = bundle["metrics"]
details = bundle["details"]
best_model = metrics.sort_values("F1-Score", ascending=False).iloc[0]["Model"]

tab_pred, tab_eval, tab_fit, tab_data = st.tabs(
    ["Prediksi", "Evaluasi Model", "Diagnosis Fit", "Data"]
)

# --------------------------------------------------------------------------
# TAB 1 - Prediksi
# --------------------------------------------------------------------------
with tab_pred:
    st.subheader("Masukkan data pengiriman")
    cats, nums = bundle["cats"], bundle["nums"]
    model_names = list(bundle["pipes"].keys())

    with st.form("form_prediksi"):
        c1, c2 = st.columns(2)
        with c1:
            origin = st.selectbox("Origin port (pelabuhan asal)", cats["Origin_Port"])
            dest = st.selectbox("Destination port (pelabuhan tujuan)", cats["Destination_Port"])
            mode = st.selectbox("Moda transportasi", cats["Transport_Mode"])
            product = st.selectbox("Kategori produk", cats["Product_Category"])
            weather = st.selectbox("Kondisi cuaca", cats["Weather_Condition"])
        with c2:
            distance = st.number_input(
                "Jarak pengiriman (km)",
                min_value=0.0,
                max_value=float(max(nums["Distance_km"]["max"] * 2, 1.0)),
                value=nums["Distance_km"]["median"],
                step=100.0,
            )
            weight = st.number_input(
                "Berat muatan (MT)",
                min_value=0.0,
                max_value=float(max(nums["Weight_MT"]["max"] * 2, 1.0)),
                value=nums["Weight_MT"]["median"],
                step=5.0,
            )
            fuel = st.number_input(
                "Fuel price index",
                min_value=0.0,
                max_value=float(max(nums["Fuel_Price_Index"]["max"] * 2, 1.0)),
                value=nums["Fuel_Price_Index"]["median"],
                step=0.1,
            )
            geo = st.number_input(
                "Geopolitical risk score (0-10)",
                min_value=0.0,
                max_value=10.0,
                value=min(max(nums["Geopolitical_Risk_Score"]["median"], 0.0), 10.0),
                step=0.1,
            )
            carrier = st.number_input(
                "Carrier reliability score (0.50-1.00)",
                min_value=0.0,
                max_value=1.0,
                value=min(max(nums["Carrier_Reliability_Score"]["median"], 0.0), 1.0),
                step=0.01,
            )
        main_model = st.selectbox(
            "Model utama untuk hasil prediksi",
            model_names,
            index=model_names.index(best_model),
            help="Default: model dengan F1-Score tertinggi.",
        )
        submitted = st.form_submit_button("Prediksi")

    if submitted:
        inputs = {
            "Origin_Port": origin,
            "Destination_Port": dest,
            "Transport_Mode": mode,
            "Product_Category": product,
            "Weather_Condition": weather,
            "Distance_km": float(distance),
            "Weight_MT": float(weight),
            "Fuel_Price_Index": float(fuel),
            "Geopolitical_Risk_Score": float(geo),
            "Carrier_Reliability_Score": float(carrier),
        }
        result = mu.predict_one(bundle, inputs)
        main = result[main_model]

        st.markdown("### Hasil prediksi")
        if main["pred"] == 1:
            st.error(f"**{main_model}**: pengiriman ini diprediksi **MENGALAMI disruption**.")
        else:
            st.success(f"**{main_model}**: pengiriman ini diprediksi **TIDAK mengalami disruption**.")

        rows = []
        for name, r in result.items():
            rows.append(
                {
                    "Model": name,
                    "Prediksi": "Disruption" if r["pred"] == 1 else "No Disruption",
                    "Probabilitas disruption": (
                        f"{r['proba']:.1%}" if r["proba"] is not None else "- (SVM tidak memberi probabilitas)"
                    ),
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True)

        votes = sum(r["pred"] for r in result.values())
        st.caption(f"{votes} dari {len(result)} model memprediksi disruption.")
        if weather == "Hurricane":
            st.info(
                "Catatan: pada dataset ini seluruh pengiriman dengan cuaca Hurricane berstatus disruption "
                "(Bab IV.H laporan), sehingga model hampir selalu memprediksi disruption untuk cuaca tersebut."
            )

    st.caption(
        "Prediksi bersifat probabilistik dan dilatih dari data simulasi; gunakan sebagai alat bantu "
        "skrining risiko, bukan kepastian."
    )

# --------------------------------------------------------------------------
# TAB 2 - Evaluasi
# --------------------------------------------------------------------------
with tab_eval:
    st.subheader("Metode evaluasi")
    st.markdown(
        f"""
Data dibagi **{bundle['n_train']:,} data latih** dan **{bundle['n_test']:,} data uji**
(75% : 25%, `random_state=4`, `stratify=y`). Karena ini **klasifikasi biner**, evaluasi memakai
**confusion matrix**, **accuracy**, **precision**, **recall**, dan **F1-score**
(bukan MAE/RMSE yang untuk regresi).

- **Accuracy**: persentase prediksi yang benar dari seluruh data uji.
- **Precision**: dari yang diprediksi *disruption*, berapa persen yang benar-benar disruption.
- **Recall**: dari seluruh disruption yang sebenarnya, berapa persen yang berhasil terdeteksi.
- **F1-score**: rata-rata harmonik precision dan recall.
- **Baseline** (selalu menebak kelas mayoritas): **{bundle['baseline_test']:.1%}**.
        """
    )

    show = metrics.copy()
    for c in ["Accuracy", "Precision", "Recall", "F1-Score"]:
        show[c] = show[c].round(4)
    st.dataframe(show, hide_index=True)

    best_acc = metrics.sort_values("Accuracy", ascending=False).iloc[0]
    best_rec = metrics.sort_values("Recall", ascending=False).iloc[0]
    best_pre = metrics.sort_values("Precision", ascending=False).iloc[0]
    st.markdown(
        f"""
**Penjelasan angka:** accuracy tertinggi dicapai **{best_acc['Model']}** ({best_acc['Accuracy']:.2%}),
recall tertinggi **{best_rec['Model']}** ({best_rec['Recall']:.2%}), dan precision tertinggi
**{best_pre['Model']}** ({best_pre['Precision']:.2%}). Berdasarkan F1-score, model terbaik adalah
**{best_model}**. Pada kasus supply chain, recall penting karena disruption yang lolos (False Negative)
berarti risiko tidak terdeteksi, sedangkan precision penting agar tim tidak membuang sumber daya
untuk peringatan palsu (False Positive).
        """
    )

    st.markdown("#### Confusion matrix (data uji)")
    cols = st.columns(len(details))
    for col, (name, d) in zip(cols, details.items()):
        with col:
            fig, ax = plt.subplots(figsize=(3.6, 3.2))
            cm = d["cm"]
            ax.imshow(cm, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(
                        j,
                        i,
                        str(int(cm[i, j])),
                        ha="center",
                        va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black",
                        fontsize=13,
                    )
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["No", "Yes"])
            ax.set_yticklabels(["No", "Yes"])
            ax.set_xlabel("Prediksi")
            ax.set_ylabel("Aktual")
            title = f"{name} (K={bundle['best_k']})" if name == "KNN" else name
            ax.set_title(title)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with st.expander("Classification report lengkap"):
        for name, d in details.items():
            st.markdown(f"**{name}**")
            st.code(d["report"])

    st.markdown("#### Error rate KNN untuk berbagai nilai K")
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ks = list(range(1, len(bundle["error_rate"]) + 1))
    ax.plot(ks, bundle["error_rate"], marker="o", markersize=4, linestyle="--")
    ax.axvline(bundle["best_k"], color="red", linestyle=":", label=f"K terbaik = {bundle['best_k']}")
    ax.set_xlabel("K")
    ax.set_ylabel("Error rate")
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("Visualisasi Decision Tree (max_depth = 2)"):
        pipe_dt = bundle["pipes"]["Decision Tree"]
        fig, ax = plt.subplots(figsize=(11, 5))
        plot_tree(
            pipe_dt.named_steps["clf"],
            feature_names=mu.tree_feature_names(pipe_dt),
            class_names=["No Disruption", "Disruption"],
            filled=True,
            rounded=True,
            fontsize=8,
            ax=ax,
        )
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# --------------------------------------------------------------------------
# TAB 3 - Diagnosis fit
# --------------------------------------------------------------------------
with tab_fit:
    st.subheader("Underfit, overfit, atau good fit?")
    st.markdown(
        """
Cara menilainya: bandingkan **akurasi data latih** dengan **akurasi data uji** (dan rata-rata
**5-fold cross validation** sebagai pembanding yang lebih stabil).

- **Overfit**: akurasi train jauh lebih tinggi daripada test (selisih >= 5 poin persentase).
- **Underfit**: akurasi train pun nyaris sama dengan baseline tebak-kelas-mayoritas (< 3 poin di atasnya).
- **Good fit**: akurasi train dan test berdekatan dan di atas baseline.

*Ini aturan praktis (heuristik) untuk keperluan praktikum, bukan uji statistik.*
        """
    )

    fit_rows = []
    for name, d in details.items():
        fit_rows.append(
            {
                "Model": name,
                "Akurasi train": round(d["train_acc"], 4),
                "Akurasi test": round(d["test_acc"], 4),
                "Selisih (train - test)": round(d["gap"], 4),
                "CV 5-fold (rata-rata)": round(d["cv_mean"], 4),
                "CV (std)": round(d["cv_std"], 4),
                "Baseline": round(bundle["baseline_train"], 4),
                "Diagnosis": d["fit_label"],
            }
        )
    st.dataframe(pd.DataFrame(fit_rows), hide_index=True)

    fig, ax = plt.subplots(figsize=(7, 3.4))
    names = list(details.keys())
    x = range(len(names))
    w = 0.38
    ax.bar([i - w / 2 for i in x], [details[n]["train_acc"] for n in names], w, label="Train")
    ax.bar([i + w / 2 for i in x], [details[n]["test_acc"] for n in names], w, label="Test")
    ax.axhline(bundle["baseline_train"], color="red", linestyle="--", linewidth=1, label="Baseline")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Accuracy")
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    for name, d in details.items():
        st.markdown(f"**{name} - {d['fit_label']}.** {d['fit_reason']}")

    st.info(
        "Catatan: nilai K pada KNN dipilih berdasarkan error rate di data uji, sehingga akurasi test KNN "
        "cenderung sedikit optimistis. Akurasi cross validation menjadi pembanding yang lebih adil. "
        "Selain itu, akurasi seluruh model berhenti di sekitar 70-72% karena variasi disruption di luar "
        "cuaca sangat acak pada data simulasi ini, bukan karena model kurang dilatih."
    )

# --------------------------------------------------------------------------
# TAB 4 - Data
# --------------------------------------------------------------------------
with tab_data:
    st.subheader("Ringkasan dataset")
    m1, m2, m3 = st.columns(3)
    m1.metric("Jumlah baris", f"{bundle['n_total']:,}")
    m2.metric("Proporsi disruption", f"{bundle['disruption_rate']:.1%}")
    m3.metric("Data latih / uji", f"{bundle['n_train']:,} / {bundle['n_test']:,}")
    st.dataframe(df.head(20), hide_index=True)
    st.markdown("**Fitur yang dipakai model:** " + ", ".join(mu.FEATURES))
    st.markdown("**Target:** `Disruption_Occurred`")
