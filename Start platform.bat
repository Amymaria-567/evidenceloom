@echo off
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
title EvidenceLoom
".venv\Scripts\python.exe" -m research_platform.server --open
pause
