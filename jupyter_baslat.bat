@echo off
rem Jupyter Notebook'u bu proje klasorunde baslatir (cift tiklayarak calistir)
cd /d "%~dp0"
"%USERPROFILE%\Python312\python.exe" -m notebook
pause
