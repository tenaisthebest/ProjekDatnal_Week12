#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
PY=python3
command -v python3 >/dev/null 2>&1 || PY=python
if [ ! -x ".venv/bin/python" ]; then
  echo "[1/3] Membuat virtual environment..."
  $PY -m venv .venv
fi
source .venv/bin/activate
echo "[2/3] Menginstall library (pertama kali agak lama)..."
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
echo "[3/3] Menjalankan aplikasi..."
python -m streamlit run app.py
