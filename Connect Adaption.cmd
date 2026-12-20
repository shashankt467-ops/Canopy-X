@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -B connect_adaption.py
if errorlevel 1 pause
