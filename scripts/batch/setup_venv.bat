@echo off
REM cnn-experiments venv kurulumu (P6000 / CUDA 11.8)
setlocal

set "EXP_DIR=%~dp0.."
cd /d "%EXP_DIR%"

if exist .venv (
    echo [info] .venv zaten mevcut. Yeniden olusturmak icin once silin.
    goto :verify
)

echo [info] Python venv olusturuluyor: %EXP_DIR%\.venv
python -m venv .venv
if errorlevel 1 (
    echo [error] venv olusturulamadi.
    exit /b 1
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
    echo [error] requirements yuklenemedi.
    exit /b 1
)

:verify
call .venv\Scripts\activate.bat
echo.
echo [verify] Torch / CUDA / GPU kontrolu:
python -c "import torch; print('Torch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); print('cuDNN:', torch.backends.cudnn.version() if torch.cuda.is_available() else 'n/a')"

endlocal
