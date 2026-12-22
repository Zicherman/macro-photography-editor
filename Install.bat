@echo off
setlocal
cd /d "%~dp0"
set "HOME_DIR=%LOCALAPPDATA%\MacroEditor"
set "APP=%HOME_DIR%\app"
set "VENV=%HOME_DIR%\venv"
set "PY=%VENV%\Scripts\python.exe"
if not exist "macro_editor\app.py" (
  echo Extract the whole ZIP file first, then open Install.bat from the extracted folder.
  pause
  exit /b 1
)
if exist "%PY%" goto copyapp

echo Preparing Macro Editor. This happens once.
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

:copyapp
echo Copying the program.
robocopy "macro_editor" "%APP%\macro_editor" /MIR /XD __pycache__ >nul
if errorlevel 8 goto failed
copy /y requirements.txt "%APP%\requirements.txt" >nul || goto failed

fc /b requirements.txt "%VENV%\installed.txt" >nul 2>nul && goto shortcut
echo Installing components. This can take a few minutes.
"%PY%" -m pip install --disable-pip-version-check -r requirements.txt || goto failed
copy /y requirements.txt "%VENV%\installed.txt" >nul

:shortcut
echo Creating the shortcuts.
powershell -NoProfile -ExecutionPolicy Bypass -Command "$w = New-Object -ComObject WScript.Shell; foreach ($d in 'Desktop','Programs') { $s = $w.CreateShortcut((Join-Path ([Environment]::GetFolderPath($d)) 'Macro Editor.lnk')); $s.TargetPath = $env:VENV + '\Scripts\pythonw.exe'; $s.Arguments = '-m macro_editor.app'; $s.WorkingDirectory = $env:APP; $s.IconLocation = $env:APP + '\macro_editor\assets\icon.ico,0'; $s.Save() }"
if errorlevel 1 echo The shortcut could not be created. The program itself is installed.

start "" /d "%APP%" "%VENV%\Scripts\pythonw.exe" -m macro_editor.app
echo Done. From now on, open Macro Editor from the icon on the desktop.
timeout /t 6 >nul
exit /b 0

:failed
echo.
echo Setup did not finish. Take a photo of this window and send it to Claude.
pause
exit /b 1
