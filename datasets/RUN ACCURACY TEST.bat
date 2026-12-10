@echo off
setlocal
title VesselPath accuracy test (AVT dataset)
rem Runs the VesselPath accuracy test on every AVT case, one at a time, and writes a report per case
rem plus SUMMARY_REPORT.txt into the AVT_results folder next to this file. No STL files are written.
rem Safe to close and run again: finished cases are kept and skipped.
set "HERE=%~dp0"
set "PY=%HERE%..\VesselPath\Slicer\bin\PythonSlicer.exe"
if not exist "%PY%" goto :no_python
set "VP_PYTHON=%PY%"
set "TOTALSEG_HOME_DIR=%HERE%..\VesselPath\models\totalsegmentator"
set "TOTALSEG_WEIGHTS_PATH=%HERE%..\VesselPath\models\totalsegmentator\weights"
set "PIP_NO_CACHE_DIR=1"
set "TEMP=%HERE%..\VesselPath\setup\tmp"
set "TMP=%HERE%..\VesselPath\setup\tmp"
if not exist "%TEMP%" mkdir "%TEMP%"
echo Keep the laptop plugged in and the lid open. The screen may turn off; the test keeps running.
echo.
"%PY%" "%HERE%run_avt_test.py" %*
echo.
pause
exit /b

:no_python
echo Could not find Slicer's Python at:
echo   %HERE%..\VesselPath\Slicer\bin\PythonSlicer.exe
pause
exit /b 1
