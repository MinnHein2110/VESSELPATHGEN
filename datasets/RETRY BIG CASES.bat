@echo off
setlocal
title VesselPath - retry the big AVT cases
rem Retries the cases that failed, runs the ones not done yet, and runs again every case whose result was made
rem with an older version (each case once). The AI runs in memory-sized pieces: as many as the free memory
rem needs, halved again whenever a piece still runs out of memory. Scans over 60 million voxels are first
rem cropped to the body. Each report shows how the case was split and compares accuracy near the cuts with the
rem rest of the scan (the join check is built in now).
rem Safe to close and run again: finished cases are kept.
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
echo Keep the laptop plugged in and the lid open. Close other big programs (browser, Slicer) while this runs.
echo.
"%PY%" "%HERE%run_avt_test.py" --retry-failed %*
echo.
pause
exit /b

:no_python
echo Could not find Slicer's Python at:
echo   %HERE%..\VesselPath\Slicer\bin\PythonSlicer.exe
pause
exit /b 1
