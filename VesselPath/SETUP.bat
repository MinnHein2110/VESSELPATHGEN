@echo off
setlocal EnableExtensions
title VesselPath setup
rem =====================================================================
rem  VesselPath setup. Installs into THIS folder:
rem    3D Slicer (official stable build from download.slicer.org)
rem    SlicerVMTK + TotalSegmentator + SegmentEditorExtraEffects extensions
rem    PyTorch + TotalSegmentator AI models
rem  Safe to run again: finished steps are skipped. Logs: setup\logs\
rem =====================================================================
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "SLICER_DIR=%ROOT%\Slicer"
set "LOGDIR=%ROOT%\setup\logs"
set "LOG=%LOGDIR%\setup.log"
set "INSTALLER=%ROOT%\setup\Slicer-stable-installer.exe"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"
if not exist "%ROOT%\setup\tmp" mkdir "%ROOT%\setup\tmp"
if not exist "%ROOT%\models\totalsegmentator\weights" mkdir "%ROOT%\models\totalsegmentator\weights"

rem Keep big temporary files on this drive instead of C:
set "TEMP=%ROOT%\setup\tmp"
set "TMP=%ROOT%\setup\tmp"
set "PIP_NO_CACHE_DIR=1"
set "TOTALSEG_HOME_DIR=%ROOT%\models\totalsegmentator"
set "TOTALSEG_WEIGHTS_PATH=%ROOT%\models\totalsegmentator\weights"

echo [%date% %time%] setup started in "%ROOT%" >> "%LOG%"
echo.
echo   VesselPath setup - everything is installed into:
echo     %ROOT%
echo.

if exist "%SLICER_DIR%\Slicer.exe" goto :have_slicer

echo   [1/4] Downloading 3D Slicer stable from download.slicer.org ...
curl.exe -L --fail --retry 3 -o "%INSTALLER%" "https://download.slicer.org/download?os=win&stability=release"
if errorlevel 1 goto :download_failed
for %%A in ("%INSTALLER%") do echo [%date% %time%] downloaded installer: %%~zA bytes >> "%LOG%"

echo   Checking the installer's digital signature ...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$s = Get-AuthenticodeSignature -LiteralPath $env:INSTALLER; Write-Output ('signature: ' + $s.Status + ' / ' + $s.SignerCertificate.Subject); if ($s.Status -eq 'HashMismatch') { exit 2 } else { exit 0 }" >> "%LOG%" 2>&1
if errorlevel 2 goto :bad_signature

echo   [2/4] Installing 3D Slicer into this folder. Takes a few minutes; Windows may ask for permission.
start "" /wait "%INSTALLER%" /S /D=%SLICER_DIR%
if not exist "%SLICER_DIR%\Slicer.exe" goto :install_failed
echo [%date% %time%] 3D Slicer installed >> "%LOG%"
goto :extensions

:have_slicer
echo   [1/4] [2/4] 3D Slicer is already installed here - skipping download.
echo [%date% %time%] Slicer already present >> "%LOG%"

:extensions
echo   [3/4] Installing SlicerVMTK, TotalSegmentator and Python packages ...
start "" /wait "%SLICER_DIR%\Slicer.exe" --no-splash --no-main-window --python-script "%ROOT%\setup\install_parts.py" "%ROOT%" 1
echo   [4/4] Installing PyTorch and the TotalSegmentator AI models.
echo         This is the big download - it can take 10 to 40 minutes. Please wait.
start "" /wait "%SLICER_DIR%\Slicer.exe" --no-splash --no-main-window --python-script "%ROOT%\setup\install_parts.py" "%ROOT%" 2

if not exist "%LOGDIR%\SETUP_OK.txt" goto :finished_with_problems
echo [%date% %time%] setup finished OK >> "%LOG%"
echo.
echo   DONE. Start the program by double-clicking:  START VesselPath.bat
echo.
pause
exit /b 0

:finished_with_problems
echo [%date% %time%] setup finished with problems >> "%LOG%"
echo.
echo   Setup finished with problems. Details are in setup\logs - tell Claude, it can read them.
echo.
pause
exit /b 1

:download_failed
echo [%date% %time%] ERROR: download failed >> "%LOG%"
echo   ERROR: download failed. Check the internet connection and run SETUP.bat again.
pause
exit /b 1

:bad_signature
echo [%date% %time%] ERROR: installer signature check failed >> "%LOG%"
echo   ERROR: the downloaded installer is damaged or modified - not installing it.
del "%INSTALLER%" >nul 2>&1
pause
exit /b 1

:install_failed
echo [%date% %time%] ERROR: Slicer.exe not found after install >> "%LOG%"
echo   ERROR: 3D Slicer did not install. Details: setup\logs\setup.log
pause
exit /b 1
