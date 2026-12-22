@echo off
chcp 65001 >nul
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" -m unittest discover -s tests -v
echo.
echo Press Enter to close...
pause >nul
