@echo off
setlocal EnableExtensions
cd /d "%~dp0"
chcp 65001 >nul

set "PY=%~dp0.venv\Scripts\python.exe"

if not exist "%PY%" (
  echo Creando el entorno virtual .venv ...
  where py >nul 2>&1
  if not errorlevel 1 (
    py -3 -m venv .venv
  ) else (
    python -m venv .venv
  )
  if errorlevel 1 (
    echo No se pudo crear .venv. Instala Python 3.10 o posterior y vuelve a ejecutar este archivo.
    exit /b 1
  )
)

"%PY%" -c "import fastapi, uvicorn, pydantic, numpy, networkx" >nul 2>&1
if errorlevel 1 (
  echo Instalando dependencias de Python...
  "%PY%" -m pip install -r "%~dp0requirements.txt"
  if errorlevel 1 (
    echo pip no pudo instalar requirements.txt.
    exit /b 1
  )
)

if not exist "%~dp0frontend\dist\index.html" (
  echo No esta frontend\dist. Compilando la interfaz con npm run build ...
  where npm >nul 2>&1
  if errorlevel 1 (
    echo Hace falta Node.js 20.19 o posterior. En frontend ejecuta: npm install ^&^& npm run build
    exit /b 1
  )
  pushd "%~dp0frontend"
  if not exist "node_modules\" (
    call npm install
    if errorlevel 1 (
      echo npm install fallo.
      popd
      exit /b 1
    )
  )
  call npm run build
  if errorlevel 1 (
    echo npm run build fallo.
    popd
    exit /b 1
  )
  popd
)

echo BayesLab en http://127.0.0.1:8000
echo Cierra esta ventana o pulsa Ctrl+C para detener el servidor.
start "" /min cmd /c "ping -n 3 127.0.0.1 >nul & start http://127.0.0.1:8000/"
"%PY%" -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000