@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
pushd "%~dp0" || exit /b 1

where conda.bat >nul 2>&1
if errorlevel 1 (
    echo PATH 中找不到 Conda。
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
echo 请检查 Conda 环境 jsbsim 及 .env 中的 DOGFIGHT2_DIR 配置。
echo 按任意键关闭窗口。
pause >nul
exit /b 1
