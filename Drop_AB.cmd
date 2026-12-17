@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
if "%~1"=="" (
    echo Drag audio files or a folder onto this script.
    goto failed
)
call setup.cmd || goto failed
:next
".venv\Scripts\python.exe" run.py --mode ab --speech "%~f1" || goto failed
shift
if not "%~1"=="" goto next
start "" "%CD%\output"
popd
pause
exit /b 0
:failed
popd
pause
exit /b 1
