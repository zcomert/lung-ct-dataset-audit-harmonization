@echo off
setlocal
set "EXP_DIR=%~dp0.."
cd /d "%EXP_DIR%"
call .venv\Scripts\activate.bat

echo [1/3] Aggregate ...
python scripts\run_aggregate.py --config config.yaml
if errorlevel 1 ( echo aggregate failed & exit /b 1 )

echo [2/3] Stats ...
python scripts\run_stats.py --config config.yaml
if errorlevel 1 ( echo stats failed & exit /b 1 )

echo [3/3] Render ...
python scripts\run_render.py --config config.yaml
if errorlevel 1 ( echo render failed & exit /b 1 )

echo.
echo Done. Tables in tables/, figures in figures/.
endlocal
