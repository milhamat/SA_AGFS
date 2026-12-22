@echo off
setlocal
cd /d "%~dp0"
title SA-AGFS - eksperimen revisi
if not exist rev_outputs2 mkdir rev_outputs2
set "ACT=%USERPROFILE%\anaconda3\Scripts\activate.bat"
set FOUND=
for %%E in (main tf2 base) do (
  if not defined FOUND (
    call "%ACT%" %%E >nul 2>&1
    python -c "import xgboost, sklearn, sys; sys.exit(0 if (xgboost.__version__=='2.1.4' and sklearn.__version__=='1.6.1') else 1)" >nul 2>&1 && set FOUND=%%E
  )
)
if not defined FOUND (
  echo Python dengan xgboost 2.1.4 dan scikit-learn 1.6.1 tidak ditemukan.
  echo not found > rev_outputs2\python_not_found.txt
  pause
  exit /b 1
)
echo Environment: %FOUND%
echo %FOUND% > rev_outputs2\environment.txt
python -c "import platform,numpy,pandas,sklearn,xgboost,joblib;print(platform.python_version(),numpy.__version__,pandas.__version__,sklearn.__version__,xgboost.__version__,joblib.__version__)" >> rev_outputs2\environment.txt
python revision_run.py
echo.
echo Selesai. Jendela ini boleh ditutup.
pause
