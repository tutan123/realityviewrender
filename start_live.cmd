@echo off
setlocal
pushd "%~dp0"
set "PY=python"
if exist python.local.txt set /p "PY="<python.local.txt
if defined DRIVERENDER_PYTHON set "PY=%DRIVERENDER_PYTHON%"
"%PY%" -s -u live_view.py %*
set "RESULT=%ERRORLEVEL%"
popd
exit /b %RESULT%
