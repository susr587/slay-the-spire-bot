@echo off
chcp 65001 >nul
cd /d "%~dp0"
setlocal
set PYTHONUTF8=1
if exist "venv\Scripts\python.exe" set "PATH=%CD%\venv\Scripts;%PATH%"
echo === 一键自检：编译 - 契约 - 冒烟 ===
python -m py_compile slay_the_spire_bot.py card_vision.py stats_summary.py tools_registry.py map_vision.py bot_gui.py stability_test.py
if errorlevel 1 goto :fail
echo [1/3] 编译检查通过
python test_contract.py
if errorlevel 1 goto :fail
echo [2/3] 契约测试通过
python card_vision.py --test
if errorlevel 1 goto :fail
echo [3/3] 冒烟测试通过
python _tmp_intent_test.py
if errorlevel 1 goto :fail
python -m unittest test_regression
if errorlevel 1 goto :fail
echo === 全部通过 ===
exit /b 0
:fail
echo === 自检失败，禁止继续改动 ===
exit /b 1
