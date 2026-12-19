@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0" || exit /b 1

where conda.bat >nul 2>&1
if errorlevel 1 (
    echo Conda was not found on PATH.
    goto failed
)

call conda.bat activate jsbsim
if errorlevel 1 goto failed
if not defined CONDA_PREFIX goto failed

"%CONDA_PREFIX%\python.exe" -X utf8 -B "%~dp0dogfight2\launch_dogfight2.py" --replay-workbench
if errorlevel 1 goto failed

popd
exit /b 0

:failed
popd
echo Check the jsbsim Conda environment and DOGFIGHT2_DIR in .env.
pause
exit /b 1
