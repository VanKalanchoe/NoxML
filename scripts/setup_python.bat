@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
set "PY_DIR=%SCRIPT_DIR%..\python"
set "VENV_DIR=%PY_DIR%\.venv"

echo [NoxML] Setting up isolated Python virtual environment in "%VENV_DIR%"...
if not exist "%VENV_DIR%\Scripts\python.exe" (
    python -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [NoxML][ERROR] Failed to create Python venv. Ensure Python 3.10+ is on PATH.
        exit /b 1
    )
)

"%VENV_DIR%\Scripts\python.exe" -m pip install --upgrade pip
"%VENV_DIR%\Scripts\python.exe" -m pip install -e "%PY_DIR%[train]"
if errorlevel 1 (
    echo [NoxML][ERROR] Failed to install NoxML Python training dependencies.
    exit /b 1
)

echo [NoxML] Python training environment ready!
echo [NoxML] Activate with: "%VENV_DIR%\Scripts\activate.bat"
echo [NoxML] Run PPO with:  "%VENV_DIR%\Scripts\noxml-ppo.exe" --port 5005 --export policy.nml
endlocal
