@echo off
cd /d "%~dp0.."
echo RSI V1 Batch 1 review - close this window or press Ctrl+C to stop
python tools\batch1_review_server.py %*
pause
