@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
set "PY=C:\AI\pi-H3\python\python.exe"
if not exist "%PY%" (
    echo 未找到 pi-H3 Python，请检查路径 %PY%
    popd
    pause
    exit /b 1
)
"%PY%" -B -X utf8 "scripts\film_search.py" serve --open
set "CODE=%ERRORLEVEL%"
popd
if not "%CODE%"=="0" (
    echo 本地检索未能正常运行。请查看上方提示。
    pause
)
exit /b %CODE%
