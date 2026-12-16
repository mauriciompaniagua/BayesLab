"""Contrato HTTP de /api/hmm/solve."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.main import app

CLIENT = TestClient(app)
MODELO = {
    "estados": ["Lluvioso", "Soleado"],
    "observaciones": ["Paraguas", "Sin"],
    "pi": [0.6, 0.4],
    "A": [[0.7, 0.3], [0.4, 0.6]],
    "B": [[0.9, 0.1], [0.2, 0.8]],
}
SEQ = [["Paraguas", "Sin", "Paraguas"]]


def _post(tipo: str, **extra):
    return CLIENT.post("/api/hmm/solve", json={"tipo": tipo, "modelo": MODELO, "secuencias": SEQ, **extra})


def test_evaluacion_usa_forward() -> None:
    r = _post("evaluacion")
    assert r.status_code == 200
    body = r.json()
    assert body["algoritmo"] == "Forward" and body["explicacion"]
    assert 0 < body["resultados"][0]["probabilidad"] < 1


def test_decodificacion_usa_viterbi() -> None:
    body = _post("decodificacion").json()
    assert body["algoritmo"] == "Viterbi"
    assert body["resultados"][0]["estados"] == ["Lluvioso", "Soleado", "Lluvioso"]


def test_aprendizaje_usa_baum_welch() -> None:
    body = _post("aprendizaje", max_iter=20).json()
    assert body["algoritmo"] == "Baum-Welch"
    assert body["iteraciones"] == len(body["historial"])
    assert sum(body["modelo"]["pi"]) == pytest.approx(1.0)


def test_error_de_validacion_400() -> None:
    malo = {**MODELO, "A": [[0.5, 0.4], [0.4, 0.6]]}
    r = CLIENT.post("/api/hmm/solve", json={"tipo": "evaluacion", "modelo": malo, "secuencias": SEQ})
    assert r.status_code == 400 and "A debe sumar 1" in r.json()["detail"]
    r = CLIENT.post("/api/hmm/solve", json={"tipo": "evaluacion", "modelo": MODELO, "secuencias": [["Nieve"]]})
    assert r.status_code == 400 and "alfabeto" in r.json()["detail"]


def test_tipo_invalido_422() -> None:
    assert _post("otro").status_code == 422
