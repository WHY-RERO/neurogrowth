@echo off
cd /d "%~dp0"
start "" /b cmd /c "timeout /t 4 /nobreak >nul & start http://127.0.0.1:8787"
".venv\Scripts\neurogrowth.exe" serve --autostart --tick 1
