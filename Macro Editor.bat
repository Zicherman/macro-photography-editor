@echo off
setlocal
cd /d "%~dp0"
set "HOME_DIR=%LOCALAPPDATA%\MacroEditor"
set "VENV=%HOME_DIR%\venv"
set "PY=%VENV%\Scripts\python.exe"
if exist "%PY%" goto packages

echo First run: preparing Macro Editor. This happens once.
set "BASE="
for %%V in (3.12 3.13 3.11 3.10) do if not defined BASE py -%%V -c "" >nul 2>nul && set "BASE=py -%%V"
if not defined BASE python -c "import sys; sys.exit(not (3,10) <= sys.version_info[:2] <= (3,13))" >nul 2>nul && set "BASE=python"
if not defined BASE (
  echo.
  echo Python 3.10 to 3.13 was not found on this computer.
  echo Install Python 3.12 from python.org, then open this file again.
  pause
  exit /b 1
)
if not exist "%HOME_DIR%" mkdir "%HOME_DIR%"
%BASE% -m venv "%VENV%" || goto failed

:packages
fc /b requirements.txt "%VENV%\installed.txt" >nul 2>nul && goto run
echo Installing components. This can take a few minutes.
"%PY%" -m pip install --disable-pip-version-check -r requirements.txt || goto failed
copy /y requirements.txt "%VENV%\installed.txt" >nul

:run
start "" "%VENV%\Scripts\pythonw.exe" -m macro_editor.app %*
exit /b 0

:failed
echo.
echo Setup did not finish. Take a photo of this window and send it to Claude.
pause
exit /b 1
