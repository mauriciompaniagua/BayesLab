#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
ROOT="$(pwd)"

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
else
  echo "Creando el entorno virtual .venv ..."
  if command -v python3 >/dev/null 2>&1; then
    python3 -m venv "$ROOT/.venv"
  else
    python -m venv "$ROOT/.venv"
  fi
  PY="$ROOT/.venv/bin/python"
fi

if ! "$PY" -c "import fastapi, uvicorn, pydantic, numpy, networkx" >/dev/null 2>&1; then
  echo "Instalando dependencias de Python..."
  "$PY" -m pip install -r "$ROOT/requirements.txt"
fi

if [[ ! -f "$ROOT/frontend/dist/index.html" ]]; then
  echo "No esta frontend/dist. Compilando la interfaz con npm run build ..."
  if ! command -v npm >/dev/null 2>&1; then
    echo "Hace falta Node.js 20.19 o posterior. En frontend ejecuta: npm install && npm run build"
    exit 1
  fi
  (
    cd "$ROOT/frontend"
    if [[ ! -d node_modules ]]; then
      npm install
    fi
    npm run build
  )
fi

URL="http://127.0.0.1:8000"
echo "BayesLab en $URL"
echo "Pulsa Ctrl+C para detener el servidor."
(
  sleep 2
  if command -v open >/dev/null 2>&1; then
    open "$URL"
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$URL" >/dev/null 2>&1 || true
  fi
) &

exec "$PY" -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
