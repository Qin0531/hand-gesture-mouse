@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"

if not exist "venv\Scripts\python.exe" (
    echo [1/3] 正在创建 Python 3.12 虚拟环境...
    py -3.12 -m venv venv
    if errorlevel 1 goto :error
)

echo [2/3] 正在检查依赖...
"venv\Scripts\python.exe" -c "import mediapipe, cv2, numpy, pytest" >nul 2>nul
if errorlevel 1 (
    echo 正在通过清华镜像安装依赖，首次可能需要几分钟...
    "venv\Scripts\python.exe" -m pip install --disable-pip-version-check --prefer-binary --retries 1 --timeout 20 -i "https://pypi.tuna.tsinghua.edu.cn/simple" -r requirements.txt
    if errorlevel 1 (
        echo.
        echo 清华镜像下载失败，正在改用官方 PyPI 重试...
        "venv\Scripts\python.exe" -m pip install --disable-pip-version-check --prefer-binary --retries 3 --timeout 30 -i "https://pypi.org/simple" -r requirements.txt
        if errorlevel 1 goto :error
    )
)

echo [3/3] 正在检查手部模型...
"venv\Scripts\python.exe" -c "from gesture_mouse.tracker import ensure_model; ensure_model('models/hand_landmarker.task'); print('模型已就绪')"
if errorlevel 1 goto :error

echo.
echo 设置完成。双击 start.bat 开始使用。
pause
exit /b 0

:error
echo.
echo 设置失败。请查看上面的错误信息。
pause
exit /b 1
