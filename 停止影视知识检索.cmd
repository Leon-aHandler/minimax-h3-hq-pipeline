@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
"C:\AI\pi-H3\python\python.exe" -B -X utf8 "scripts\film_search.py" stop
popd
exit /b
