@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"

"venv\Scripts\python.exe" diagnose_pinch.py %*
set "code=%ERRORLEVEL%"
echo.
if not "%code%"=="0" (
    echo 诊断失败，请查看上面的提示。
) else (
    echo 诊断完成，结果保存在 logs\pinch_diagnosis.txt。
)
pause
exit /b %code%
