@echo off
rem One CMD window: TRAIN (full pipeline) + CORO (coronagraph pull), hard stop 23:30.
rem Double-click this file, or run it from a terminal. Keep the window open.
title VSSC window runner - TRAIN + CORO until 23:30
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\window_runner.ps1" -Deadline 23:30
echo.
echo Runner exited. Press any key to close.
pause >nul
