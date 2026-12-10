@echo off
setlocal
title Download AVT dataset
rem Downloads the AVT aorta CT dataset (about 6.3 GB) into the AVT folder next to this file.
rem Safe to close and run again: it continues where it stopped and skips finished parts.
set "HERE=%~dp0"
set "PY=%HERE%..\VesselPath\Slicer\bin\PythonSlicer.exe"
if exist "%PY%" goto :run
where python >nul 2>nul
if errorlevel 1 goto :no_python
set "PY=python"

:run
echo Downloading the AVT dataset into "%HERE%AVT"
echo You can close this window at any time and run it again later to continue.
echo.
"%PY%" "%HERE%download_avt.py" %*
echo.
pause
exit /b

:no_python
echo Could not find Python. Expected Slicer's copy at:
echo   %HERE%..\VesselPath\Slicer\bin\PythonSlicer.exe
pause
exit /b 1
