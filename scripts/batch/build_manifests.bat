@echo off
setlocal
set "EXP_DIR=%~dp0.."
cd /d "%EXP_DIR%"
call .venv\Scripts\activate.bat
python scripts\run_build_manifests.py --config config.yaml
endlocal
