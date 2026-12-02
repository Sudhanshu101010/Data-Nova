@echo off
setlocal
title Lumina - starting
cd /d "%~dp0"

set "PORT=8000"
if not "%LUMINA_PORT%"=="" set "PORT=%LUMINA_PORT%"

rem --- Already running? Just open it. ---
curl -s -o nul --max-time 3 http://127.0.0.1:%PORT%/api/status
if not errorlevel 1 (
  echo   Lumina is already running on http://127.0.0.1:%PORT%
  start "" http://127.0.0.1:%PORT%
  timeout /t 3 /nobreak >nul
  exit /b 0
)

rem --- Find a Python 3 interpreter. Plain "python" may be Python 2 on this PC. ---
set "PY="
py -3 -c "import sys" >nul 2>nul
if not errorlevel 1 set "PY=py -3"
if not defined PY (
  python -c "import sys; raise SystemExit(0 if sys.version_info[0]==3 else 1)" >nul 2>nul
  if not errorlevel 1 set "PY=python"
)
if not defined PY (
  python3 -c "import sys" >nul 2>nul
  if not errorlevel 1 set "PY=python3"
)
if not defined PY (
  echo   Python 3 was not found on this PC.
  echo   Install Python 3.10+ from https://www.python.org/downloads/ and try again.
  pause
  exit /b 1
)
for /f "delims=" %%v in ('%PY% -c "import platform;print(platform.python_version())"') do echo   Using Python %%v  ^(%%PY%%^)

echo.
echo   Lumina - AI data analyst
echo   Starting on http://127.0.0.1:%PORT%
echo.

rem --- Start the server in its own window; keep it open while you use the app. ---
start "Lumina server (keep this window open)" cmd /k "%PY% app.py"

rem --- Wait until the server actually answers, then open the browser. ---
set /a tries=0
:waitloop
set /a tries+=1
curl -s -o nul --max-time 2 http://127.0.0.1:%PORT%/api/status
if not errorlevel 1 goto ready
if %tries% geq 45 goto failed
timeout /t 1 /nobreak >nul
goto waitloop

:ready
echo   Ready - opening your browser...
start "" http://127.0.0.1:%PORT%
timeout /t 3 /nobreak >nul
exit /b 0

:failed
echo   The server did not start. Check the "Lumina server" window for the error.
pause
exit /b 1
