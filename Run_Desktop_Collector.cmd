@echo off
cd /d "%~dp0"
.\.venv\Scripts\python.exe tools\desktop_collector.py --mode full --max-rounds 140
