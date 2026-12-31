@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 杀戮尖塔 Bot 安装程序
echo ============================================================
echo   杀戮尖塔 Bot 安装程序
echo ============================================================
echo.

where py >nul 2>nul
if errorlevel 1 (
    where python >nul 2>nul
    if errorlevel 1 (
        echo [错误] 没找到 Python。
        echo 请先装 Python 3.9+：https://www.python.org/downloads/
        echo 安装时务必勾选 "Add Python to PATH"
        pause
        exit /b 1
    )
    set PY=python
) else (
    set PY=py
)

%PY% -m venv venv
if errorlevel 1 (
    echo [错误] 创建虚拟环境失败
    pause
    exit /b 1
)

echo 正在安装依赖（首次需要 1~3 分钟）...
call venv\Scripts\activate.bat
python -m pip install --upgrade pip -q
pip install -r requirements.txt
if errorlevel 1 (
    echo [错误] 依赖安装失败，请检查网络后重试
    pause
    exit /b 1
)

REM 桌面快捷方式
set SHORTCUT=%USERPROFILE%\Desktop\启动Bot.lnk
set SCRIPT_DIR=%~dp0
powershell -NoProfile -Command "$ws = New-Object -ComObject WScript.Shell; $s = $ws.CreateShortcut('%SHORTCUT%'); $s.TargetPath = '%SCRIPT_DIR%启动Bot.bat'; $s.WorkingDirectory = '%SCRIPT_DIR%'; $s.IconLocation = 'shell32.dll,12'; $s.Save()"

echo.
echo ============================================================
echo   安装完成！桌面已生成"启动Bot"快捷方式
echo ============================================================
echo.
pause
