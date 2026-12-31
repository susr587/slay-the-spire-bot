@echo off
rem 双击启动杀戮尖塔 Bot 控制台（无黑窗口）
cd /d "%~dp0"
if exist "venv\Scripts\pythonw.exe" (
    start "" "venv\Scripts\pythonw.exe" bot_gui.py
    exit /b 0
)
where pythonw >nul 2>nul
if %errorlevel%==0 (
    start "" pythonw bot_gui.py
) else (
    start "" python bot_gui.py
)
