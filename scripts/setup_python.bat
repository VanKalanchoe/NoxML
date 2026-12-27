@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
set "PY_DIR=%SCRIPT_DIR%..\python"
set "VENV_DIR=%PY_DIR%\.venv"
set "READY_MARKER=%VENV_DIR%\.noxml_ready"
set "LOCK_MARKER=%VENV_DIR%\.noxml_installing"

echo [NoxML] Setting up isolated Python virtual environment in "%VENV_DIR%"...
if exist "%READY_MARKER%" del /f /q "%READY_MARKER%" >nul 2>&1

if not exist "%VENV_DIR%\Scripts\python.exe" (
    python -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [NoxML][ERROR] Failed to create Python venv. Ensure Python 3.10+ is on PATH.
        pause
        exit /b 1
    )
)

echo installing>"%LOCK_MARKER%"

"%VENV_DIR%\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :fail

"%VENV_DIR%\Scripts\python.exe" -m pip install -e "%PY_DIR%[train]"
if errorlevel 1 goto :fail

echo [NoxML] Verifying installed packages (numpy, torch, gymnasium, noxml)...
"%VENV_DIR%\Scripts\python.exe" -c "import numpy, torch, gymnasium, noxml"
if errorlevel 1 goto :fail

if exist "%LOCK_MARKER%" del /f /q "%LOCK_MARKER%" >nul 2>&1
echo ready>"%READY_MARKER%"

echo [NoxML] Python training environment ready!
echo [NoxML] Activate with: "%VENV_DIR%\Scripts\activate.bat"
echo [NoxML] Run PPO with:  "%VENV_DIR%\Scripts\noxml-ppo.exe" --port 5005 --export policy.nml
endlocal
exit /b 0

:fail
if exist "%LOCK_MARKER%" del /f /q "%LOCK_MARKER%" >nul 2>&1
if exist "%READY_MARKER%" del /f /q "%READY_MARKER%" >nul 2>&1
echo [NoxML][ERROR] Failed to install NoxML Python training dependencies.
pause
endlocal
exit /b 1
