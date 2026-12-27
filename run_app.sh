#!/usr/bin/env bash
cd "$(dirname "$0")"
python3 -m pip install -q -r requirements.txt
echo "Open http://localhost:8000 in your browser (Ctrl+C to stop)"
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
