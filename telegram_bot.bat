@echo off
rem Launcher for the Transcriber Telegram bot (long polling; Ctrl+C to stop).
rem Requires transcriber\telegram_token.txt (token from @BotFather).
setlocal
set "ROOT=%~dp0"
set "PY=%ROOT%transcriber\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python.exe"
"%PY%" -m transcriber.tgbot
pause
endlocal
