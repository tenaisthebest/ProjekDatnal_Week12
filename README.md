# Deploy Klasifikasi Disruption Supply Chain (Streamlit)

Aplikasi Streamlit untuk bagian **Classification** (KNN, Decision Tree, SVM) dari proyek
Global Supply Chain Risk 2026 - Kelompok 6, IS388 Data Analysis Practicum Week 13.

## Isi folder

| File | Fungsi |
|---|---|
| `app.py` | Halaman Streamlit (Prediksi, Evaluasi Model, Diagnosis Fit, Data) |
| `model_utils.py` | Training + evaluasi (setting sama dengan notebook Week 12) |
| `requirements.txt` | Daftar library |
| `data/` | **Taruh file CSV dataset di sini** |
| `run_windows.bat` / `run_mac_linux.sh` | Sekali klik: install + jalankan |

## A. Jalankan di komputer (lokal)

1. Taruh `global_supply_chain_risk_2026.csv` (nama boleh `... (1).csv`) di folder `data/`.
2. Windows: klik dua kali `run_windows.bat`.
   Mac/Linux: `./run_mac_linux.sh`
3. Browser terbuka di `http://localhost:8501`. Pertama kali ada loading 10-40 detik (model dilatih).

Cara manual:
```
pip install -r requirements.txt
streamlit run app.py
```
Butuh Python 3.9 atau lebih baru.

## B. Deploy ke Streamlit Community Cloud (dapat link publik)

1. Buat akun GitHub, lalu repository baru (public), mis. `supply-chain-classification`.
2. Pastikan CSV sudah ada di `data/` (dataset CC0, boleh di-publish), lalu upload semua isi folder ini
   ke repo. Lewat web: **Add file > Upload files**, drag semua file dan folder `data/`, `.streamlit/`, **Commit**.
   Lewat terminal:
   ```
   git init
   git add .
   git commit -m "deploy classification"
   git branch -M main
   git remote add origin https://github.com/USERNAME/supply-chain-classification.git
   git push -u origin main
   ```
3. Buka https://share.streamlit.io, login dengan GitHub, klik **Create app**
   (atau **New app**) > pilih repo.
4. Isi: **Repository** = repo kamu, **Branch** = `main`, **Main file path** = `app.py`.
5. Klik **Deploy**. Tunggu 2-5 menit (install library + training).
6. Salin URL `https://NAMA-APP.streamlit.app` untuk laporan.

Jika app "tertidur" (tidak dibuka beberapa hari), klik **Yes, get this app back up**.

## Troubleshooting

| Gejala | Solusi |
|---|---|
| "Belum ada file .csv di folder data" | Taruh CSV di `data/` atau upload lewat sidebar |
| "Kolom berikut tidak ditemukan" | Pakai file asli `global_supply_chain_risk_2026.csv` |
| `streamlit` tidak dikenali | Pakai `python -m streamlit run app.py` |
| Error di Streamlit Cloud | Cek **Manage app > logs**; pastikan `data/*.csv` dan `requirements.txt` ikut ter-push |
