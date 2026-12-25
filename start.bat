@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"

if not exist "venv\Scripts\python.exe" (
    echo 未找到虚拟环境，请先双击 setup.bat 完成首次设置。
    pause
    exit /b 1
)

"venv\Scripts\python.exe" app.py %*
set "code=%ERRORLEVEL%"
if not "%code%"=="0" (
    echo.
    echo 手势鼠标已结束，退出代码 %code%。请查看上面的提示。
    pause
)
exit /b %code%
