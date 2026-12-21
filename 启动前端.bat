@echo off
title TJagent
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -m perception.serve %*
if errorlevel 1 pause
