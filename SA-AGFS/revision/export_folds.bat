@echo off
setlocal
cd /d "%~dp0"
title SA-AGFS - export folds
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" main
python export_folds.py > rev_outputs2\folds_log.txt 2>&1
echo finished >> rev_outputs2\folds_log.txt
