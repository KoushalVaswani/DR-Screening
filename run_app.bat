@echo off
REM Starts the web app on Windows. Uses "python -m" so it also works when pip.exe / uvicorn.exe are blocked.
cd /d "%~dp0"
python -m pip install -q -r requirements.txt
echo.
echo Open http://localhost:8000 in your browser (press Ctrl+C to stop)
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
