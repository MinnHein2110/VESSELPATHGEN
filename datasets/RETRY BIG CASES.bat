@echo off
setlocal
title VesselPath - retry the big AVT cases
rem 1) Seam check: runs 3 finished long scans again in big-scan mode and compares with their normal run
rem    (results: AVT_results_seamcheck\SEAM_CHECK_REPORT.txt)
rem 2) Retries the cases that failed and runs the ones not done yet. Scans over 60 million voxels run in
rem    big-scan mode: cropped to the body, AI in 3 chunks with the joins re-labelled, less memory in VesselPath.
rem Safe to close and run again: finished parts are kept.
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
echo ===== Step 1 of 2: seam check on 3 finished cases =====
"%PY%" "%HERE%run_seam_check.py" --cases 3
echo.
echo ===== Step 2 of 2: retry the failed cases and run the rest =====
"%PY%" "%HERE%run_avt_test.py" --retry-failed %*
echo.
pause
exit /b

:no_python
echo Could not find Slicer's Python at:
echo   %HERE%..\VesselPath\Slicer\bin\PythonSlicer.exe
pause
exit /b 1
