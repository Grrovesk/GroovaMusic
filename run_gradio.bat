@echo off
setlocal

wsl.exe bash -lc "cd /mnt/e/GroovaMusic && source venv/bin/activate && python app.py"

echo.
echo Press any key to close this window.
pause >nul
