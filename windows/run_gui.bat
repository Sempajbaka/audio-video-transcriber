@echo off
rem Launcher for the offline Transcriber GUI (Windows).
rem Prefers the project venv python (has onnx dependencies); falls back to pythonw on PATH.
setlocal
set "ROOT=%~dp0.."
set "PYW=%ROOT%\transcriber\.venv\Scripts\pythonw.exe"
if not exist "%PYW%" set "PYW=%ROOT%\transcriber\.venv\Scripts\python.exe"
if not exist "%PYW%" set "PYW=pythonw.exe"
start "Transcriber" "%PYW%" "%~dp0transcriber_gui.py" %*
endlocal
