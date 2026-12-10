@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PYTHON_EXE=python"
if exist ".venv\Scripts\python.exe" set "PYTHON_EXE=.venv\Scripts\python.exe"
if exist "venv\Scripts\python.exe" set "PYTHON_EXE=venv\Scripts\python.exe"

echo ========================================================
echo   КоррАналитика v3 — запуск локального сервера
echo   URL: http://127.0.0.1:8000
echo   База SQLite (app.db) и ML-модели загрузятся автоматически
echo ========================================================
echo.

"%PYTHON_EXE%" -c "import uvicorn, fastapi" >nul 2>&1
if errorlevel 1 (
    echo [ОШИБКА] Не найдены fastapi/uvicorn. Установите зависимости:
    echo   pip install -r requirements.txt -r requirements-web.txt
    echo.
    pause
    exit /b 1
)

start "" /b cmd /c "timeout /t 2 /nobreak >nul && start "" "http://127.0.0.1:8000""
"%PYTHON_EXE%" -m uvicorn server:app --host 127.0.0.1 --port 8000
pause