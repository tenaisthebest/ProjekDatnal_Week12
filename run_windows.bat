@echo off
setlocal
cd /d "%~dp0"
set PY=python
where python >nul 2>nul || set PY=py
if not exist ".venv\Scripts\python.exe" (
  echo [1/3] Membuat virtual environment...
  %PY% -m venv .venv
)
call ".venv\Scripts\activate.bat"
echo [2/3] Menginstall library (pertama kali agak lama)...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
echo [3/3] Menjalankan aplikasi... browser akan terbuka otomatis.
python -m streamlit run app.py
pause
