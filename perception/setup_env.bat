@echo off
setlocal

rem ============================================================
rem  Perception environment setup (Windows, Python 3.12, CUDA 12.8)
rem  - Creates .venv at the repository root if missing
rem  - Installs torch / torchvision / torchaudio from local wheels
rem    in WHEEL_DIR when present, otherwise from the PyTorch index
rem  - Installs the remaining packages, retrying across mirrors
rem  - Safe to run repeatedly: installed packages are skipped
rem ============================================================

set "WHEEL_DIR=%USERPROFILE%\Downloads"
set "TORCH_INDEX=https://download.pytorch.org/whl/cu128"
set "MIRRORS=https://mirrors.aliyun.com/pypi/simple/ https://mirrors.cloud.tencent.com/pypi/simple/ https://pypi.tuna.tsinghua.edu.cn/simple/ https://pypi.org/simple/"
set "ROUNDS=3"
set "PIP_OPTS=--retries 20 --timeout 30 --disable-pip-version-check"

rem Repository root = parent of this script's folder
pushd "%~dp0.."
set "PY=%CD%\.venv\Scripts\python.exe"

echo.
echo [1/5] Checking virtual environment...
if not exist "%PY%" (
    py -3.12 -m venv .venv
    if errorlevel 1 (
        echo ERROR: failed to create .venv with Python 3.12.
        goto :fail
    )
)
echo       OK: %PY%

echo.
echo [2/5] torch
call :install_torch_pkg torch torch-2.8.0+cu128-cp312-cp312-win_amd64.whl torch==2.8.0+cu128 || goto :fail

echo.
echo [3/5] torchvision / torchaudio
call :install_torch_pkg torchvision torchvision-0.23.0+cu128-cp312-cp312-win_amd64.whl torchvision==0.23.0+cu128 || goto :fail
call :install_torch_pkg torchaudio torchaudio-2.8.0+cu128-cp312-cp312-win_amd64.whl torchaudio==2.8.0+cu128 || goto :fail

echo.
echo [4/5] Other packages (versions pinned as in requirements.txt)
call :pip_retry "numpy==2.5.5" "scipy==1.18.1" "pandas==3.1.2" "h5py==3.16.0" "scikit-learn==1.10.0" "librosa==1.0.1" "soundfile==0.14.0" "matplotlib==3.11.2" "tqdm==4.70.1" "jsonschema==4.26.0" || goto :fail

echo.
echo [5/5] Verifying
"%PY%" -c "import torchvision, torchaudio, numpy, scipy, pandas, h5py, sklearn, librosa, soundfile, matplotlib, tqdm, jsonschema; print('      imports: all ok')" || goto :fail
"%PY%" -c "import torch; ok=torch.cuda.is_available(); print('      torch', torch.__version__, '| CUDA available:', ok, '|', torch.cuda.get_device_name(0) if ok else 'no GPU')" || goto :fail

echo.
echo ===== Setup finished successfully =====
popd
pause
exit /b 0

:fail
echo.
echo ===== Setup FAILED. Re-run this script; finished packages will be skipped. =====
popd
pause
exit /b 1


rem ------------------------------------------------------------
rem  :install_torch_pkg <name> <wheel file name> <index spec>
rem ------------------------------------------------------------
:install_torch_pkg
"%PY%" -m pip show %1 >nul 2>&1
if not errorlevel 1 (
    echo       %1 already installed, skipped.
    exit /b 0
)
if exist "%WHEEL_DIR%\%~2" (
    echo       Installing %1 from local wheel: %WHEEL_DIR%\%~2
    call :pip_retry "%WHEEL_DIR%\%~2" || exit /b 1
    exit /b 0
)
echo       Local wheel not found, downloading %1 from the PyTorch index...
call :pip_retry "%~3" --extra-index-url %TORCH_INDEX%
exit /b %errorlevel%


rem ------------------------------------------------------------
rem  :pip_retry <pip install arguments...>
rem  Tries every mirror in MIRRORS, for ROUNDS rounds.
rem ------------------------------------------------------------
:pip_retry
for /l %%R in (1,1,%ROUNDS%) do (
    for %%U in (%MIRRORS%) do (
        echo       round %%R, index %%U
        "%PY%" -m pip install %* -i %%U %PIP_OPTS% && exit /b 0
    )
)
echo ERROR: pip install failed on every mirror.
exit /b 1
