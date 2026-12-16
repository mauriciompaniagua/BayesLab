"""Lanzador de BayesLab: arranca Uvicorn y abre el navegador.

Se usa como punto de entrada del ejecutable de PyInstaller, pero también
funciona en desarrollo: ``python scripts/launcher.py``.
"""

from __future__ import annotations

import socket
import sys
import threading
import webbrowser
from pathlib import Path

# Permite ``import src...`` al ejecutar el script directamente en desarrollo.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import uvicorn  # noqa: E402

from src.api.main import app  # noqa: E402

HOST = "127.0.0.1"
FIRST_PORT = 8000
MAX_TRIES = 20


def _port_is_free(port: int) -> bool:
    """Indica si ``HOST:port`` se puede abrir."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((HOST, port))
        except OSError:
            return False
    return True


def find_free_port(start: int = FIRST_PORT, tries: int = MAX_TRIES) -> int:
    """Devuelve el primer puerto libre desde ``start``."""
    for port in range(start, start + tries):
        if _port_is_free(port):
            return port
    raise RuntimeError(f"No hay puertos libres entre {start} y {start + tries - 1}.")


def main() -> None:
    """Elige puerto, programa la apertura del navegador y sirve la app."""
    port = find_free_port()
    url = f"http://{HOST}:{port}"
    print(f"BayesLab en {url}  (cierra esta ventana para detenerlo)")
    threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host=HOST, port=port, log_level="info")


if __name__ == "__main__":
    main()
