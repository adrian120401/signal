@echo off
setlocal
if not exist .venv\Scripts\python.exe (
  py -3.11 -m venv .venv
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m scripts.download_models || exit /b 1
pytest || exit /b 1
python -m PyInstaller --noconfirm --clean build.spec || exit /b 1
echo Build generado en dist\SIGNAL
endlocal
