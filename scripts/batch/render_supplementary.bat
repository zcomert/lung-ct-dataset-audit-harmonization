@echo off
setlocal
set "EXP_DIR=%~dp0.."
cd /d "%EXP_DIR%"
call .venv\Scripts\activate.bat
python scripts\run_render_supplementary.py --config config.yaml
endlocal
