"""Contrato HTTP de validación, guardado e inferencia."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import app

SI = "Sí"
NO = "No"
CLIENT = TestClient(app)


def _red_clasica() -> dict[str, object]:
    """Arma la red Lluvia -> CespedMojado <- Rociador.

    Returns:
        Cuerpo JSON aceptado por los endpoints de red.
    """
    return {
        "nodes": [
            {"name": "Lluvia", "states": [SI, NO], "position": {"x": 120, "y": 40}},
            {"name": "Rociador", "states": [SI, NO], "position": {"x": 40, "y": 180}},
            {"name": "CespedMojado", "states": [SI, NO], "position": {"x": 200, "y": 180}},
        ],
        "edges": [
            {"parent": "Lluvia", "child": "CespedMojado"},
            {"parent": "Rociador", "child": "CespedMojado"},
        ],
        "cpts": [
            {"node": "Lluvia", "values": [0.2, 0.8]},
            {"node": "Rociador", "values": [0.1, 0.9]},
            {
                "node": "CespedMojado",
                "values": [
                    [[0.99, 0.01], [0.90, 0.10]],
                    [[0.90, 0.10], [0.00, 1.00]],
                ],
            },
        ],
    }


def test_valida_la_red_clasica() -> None:
    """Una red de tres nodos con CPT que suman 1 responde 200."""
    response = CLIENT.post("/api/network/validate", json=_red_clasica())
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["node_count"] == 3
    assert body["edge_count"] == 2
    assert body["nodes"] == ["Lluvia", "Rociador", "CespedMojado"]


def test_rechaza_un_ciclo() -> None:
    """Césped -> Lluvia cierra el DAG y responde 400."""
    payload = _red_clasica()
    payload["edges"].append({"parent": "CespedMojado", "child": "Lluvia"})
    response = CLIENT.post("/api/network/validate", json=payload)
    assert response.status_code == 400
    body = response.json()
    assert body["ok"] is False
    assert body["error"] == "cycle"
    assert "ciclo" in body["detail"]


def test_rechaza_una_cpt_que_no_suma_uno() -> None:
    """Una fila que suma 0.7 es un error de validación, no de esquema."""
    payload = _red_clasica()
    payload["cpts"][0]["values"] = [0.5, 0.2]
    response = CLIENT.post("/api/network/validate", json=payload)
    assert response.status_code == 400
    assert response.json()["error"] == "validation"
    assert "Lluvia" in response.json()["detail"]


def test_rechaza_una_red_de_dos_nodos() -> None:
    """El mínimo de tres nodos se informa con 400."""
    payload = _red_clasica()
    payload["nodes"] = payload["nodes"][:2]
    payload["edges"] = []
    payload["cpts"] = payload["cpts"][:2]
    response = CLIENT.post("/api/network/validate", json=payload)
    assert response.status_code == 400
    assert "3" in response.json()["detail"]
    assert "10" in response.json()["detail"]


def test_esquema_incompleto_responde_422() -> None:
    """Falta el cuerpo de la red: el fallo es de esquema."""
    response = CLIENT.post("/api/network/validate", json={"nodes": []})
    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "schema"
    assert body["errors"]


def test_guarda_json_descargable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """El guardado escribe el archivo y devuelve el mismo JSON."""
    monkeypatch.setenv("BAYESLAB_NETWORK_DIR", str(tmp_path))
    response = CLIENT.post("/api/network/save", json=_red_clasica())
    assert response.status_code == 200
    body = response.json()
    written = tmp_path / body["filename"]
    assert written.is_file()
    stored = json.loads(written.read_text(encoding="utf-8"))
    assert stored == body["network"]
    assert json.loads(body["network_json"]) == stored
    assert stored["nodes"][0]["cpt"]["values"] == [0.2, 0.8]
    assert "Sí" in body["network_json"]


def test_infiere_lluvia_dado_cesped_mojado() -> None:
    """P(Lluvia = Sí | Césped = Sí) es 101/141 y el log elimina Rociador."""
    response = CLIENT.post(
        "/api/infer",
        json={"network": _red_clasica(), "query": {"query_variables": ["Lluvia"], "evidence": {"CespedMojado": SI}}},
    )
    assert response.status_code == 200
    body = response.json()
    distribution = body["distribution"]
    assert distribution["variables"] == ["Lluvia"]
    assert distribution["states"]["Lluvia"] == [SI, NO]
    by_state = {cell["assignment"]["Lluvia"]: cell["probability"] for cell in distribution["cells"]}
    assert by_state[SI] == pytest.approx(101 / 141, abs=1e-4)
    assert by_state[NO] == pytest.approx(40 / 141, abs=1e-4)
    assert sum(distribution["values"]) == pytest.approx(1.0, abs=1e-4)
    assert body["elimination_order"] == ["Rociador"]
    assert body["steps"][0]["variable"] == "Rociador"
    assert body["steps"][0]["output_variables"] == ["Lluvia"]


def test_evidencia_con_estado_invalido_responde_400() -> None:
    """Un estado que no está en el dominio no produce una distribución."""
    response = CLIENT.post(
        "/api/infer",
        json={
            "network": _red_clasica(),
            "query": {"query_variables": ["Lluvia"], "evidence": {"CespedMojado": "Tal vez"}},
        },
    )
    assert response.status_code == 400
    assert "Tal vez" in response.json()["detail"]


def test_cors_permite_el_frontend_local() -> None:
    """El preflight de Vite en el puerto 5173 recibe el origen de vuelta."""
    response = CLIENT.options(
        "/api/infer",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_ruta_desconocida_sigue_siendo_404() -> None:
    """El manejador genérico no convierte un 404 en un error interno."""
    response = CLIENT.get("/api/no-existe")
    assert response.status_code == 404
