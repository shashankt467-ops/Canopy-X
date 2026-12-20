@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%CD%\.runtime"
if exist ".venv\Scripts\python.exe" goto localenv
python -c "import flask, numpy, PIL, scipy, onnxruntime, soundfile" >nul 2>&1
if not errorlevel 1 goto ready
echo Creating a local Python environment for Canopy X...
python -m venv .venv || goto failed
:localenv
".venv\Scripts\python.exe" -c "import flask, numpy, PIL, scipy, onnxruntime, soundfile" >nul 2>&1
if errorlevel 1 ".venv\Scripts\python.exe" -m pip install -r requirements.txt
".venv\Scripts\python.exe" server.py
if errorlevel 1 goto failed
exit /b 0
:ready
python server.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Check that Python 3.12 and the dependencies in requirements.txt are installed.
pause
exit /b 1
