@echo off
rem One CMD window: TRAIN only (pipeline resume at stage 44), no download, hard stop 23:30.
rem Stages 35-43 are skipped: their 6h/channel raw corpus was deleted by the
rem committed 07.12 retention policy (PROGRESS_AND_STEPS) and is re-downloadable only.
title VSSC training window - stages 44,45,20,21,27,30 until 23:30
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\window_runner.ps1" -Deadline 23:30 -SkipCoro -TrainArgs "-u scripts\run_all_v2.py --from 44"
echo.
echo Runner exited. Press any key to close.
pause >nul
