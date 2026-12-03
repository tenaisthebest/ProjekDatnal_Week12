# Classification Deployment — Streamlit

Folder awal untuk menyiapkan deployment model klasifikasi Supply Chain Risk menggunakan Streamlit.

## Struktur
- `app.py`: antarmuka aplikasi Streamlit.
- `train_model.py`: template training dan penyimpanan pipeline SVM.
- `requirements.txt`: library yang dibutuhkan.
- `data/`: tempat menyimpan dataset CSV.
- `models/`: tempat menyimpan model pipeline hasil training.

## Sebelum dijalankan
1. Masukkan dataset CSV ke folder `data/`.
2. Buka `train_model.py`, lalu sesuaikan nama file, fitur, dan preprocessing agar SAMA dengan notebook final.
3. Jalankan `python train_model.py` untuk menghasilkan `models/svm_pipeline.pkl`.
4. Sesuaikan form dan nama kolom pada `app.py` agar sama persis dengan fitur model.
5. Jalankan aplikasi dengan `streamlit run app.py`.

## Deploy ke Streamlit Community Cloud
Upload isi folder ini ke repository GitHub. Pastikan `app.py` dan `requirements.txt` berada di root repository, lalu pilih `app.py` sebagai Main file path saat membuat aplikasi.

## Catatan penting
File dataset dan model belum disertakan karena perlu memakai dataset serta hasil training final milik kelompok. Kode training dan input pada aplikasi masih berupa template yang wajib dicocokkan dengan notebook final sebelum deployment.
