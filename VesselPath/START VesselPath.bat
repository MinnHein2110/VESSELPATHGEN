@echo off
setlocal
rem Starts 3D Slicer with the VesselPath add-on, keeping temp files and AI models in this folder.
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
if not exist "%ROOT%\Slicer\Slicer.exe" goto :no_slicer
if not exist "%ROOT%\setup\tmp" mkdir "%ROOT%\setup\tmp"
set "TEMP=%ROOT%\setup\tmp"
set "TMP=%ROOT%\setup\tmp"
set "PIP_NO_CACHE_DIR=1"
set "TOTALSEG_HOME_DIR=%ROOT%\models\totalsegmentator"
set "TOTALSEG_WEIGHTS_PATH=%ROOT%\models\totalsegmentator\weights"
set "VESSELPATH_ROOT=%ROOT%"
start "" "%ROOT%\Slicer\Slicer.exe" --additional-module-path "%ROOT%\addon\VesselPath" --python-code "slicer.util.selectModule('VesselPath')"
exit /b 0

:no_slicer
echo 3D Slicer is not installed in this folder yet. Double-click SETUP.bat first.
pause
exit /b 1
