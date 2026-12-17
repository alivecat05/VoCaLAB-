@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    py -3.12 -m venv .venv || goto failed
)
if exist ".venv\vocallab-v1.ready" goto done
"%PY%" -m pip install --upgrade pip || goto failed
"%PY%" -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu || goto failed
"%PY%" -m pip install -r requirements.txt || goto failed
"%PY%" -m pip check || goto failed
"%PY%" -c "import numpy, scipy, soundfile, demucs, torchaudio, onnxruntime, deepfilternet_rs" || goto failed
echo ok>".venv\vocallab-v1.ready"
:done
popd
exit /b 0
:failed
echo Installation failed. Check your connection and 64-bit Python 3.12 with py launcher.
popd
exit /b 1
