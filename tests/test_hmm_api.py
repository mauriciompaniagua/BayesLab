"""Contrato HTTP de /api/hmm/solve."""

from __future__ import annotations

import numpy as np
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


# ------------------------------------------------------- auditoría: casos límite
CERO = {
    "estados": ["a", "b"],
    "observaciones": ["x", "y"],
    "pi": [1, 0],
    "A": [[1, 0], [0, 1]],
    "B": [[1, 0], [0, 1]],
}
UNIFORME = {
    "estados": ["a", "b"],
    "observaciones": ["x", "y"],
    "pi": [0.5, 0.5],
    "A": [[0.5, 0.5], [0.5, 0.5]],
    "B": [[0.5, 0.5], [0.5, 0.5]],
}


def _solve(tipo: str, modelo=MODELO, secuencias=SEQ, **extra):
    return CLIENT.post(
        "/api/hmm/solve",
        json={"tipo": tipo, "modelo": modelo, "secuencias": secuencias, **extra},
    )


def test_evaluacion_prob_cero_responde_200_con_aviso() -> None:
    r = _solve("evaluacion", CERO, [["y"]])
    assert r.status_code == 200
    res = r.json()["resultados"][0]
    assert res["probabilidad"] == 0.0 and res["log_verosimilitud"] is None
    assert "probabilidad 0" in res["aviso"]
    assert "probabilidad 0" in r.json()["aviso"]


def test_decodificacion_prob_cero_responde_200_con_estados_null() -> None:
    r = _solve("decodificacion", CERO, [["y"]])
    assert r.status_code == 200
    res = r.json()["resultados"][0]
    assert res["estados"] is None and res["probabilidad"] == 0.0
    assert res["log_probabilidad"] is None and "probabilidad 0" in res["aviso"]


def test_sin_aviso_cuando_la_probabilidad_es_positiva() -> None:
    for tipo in ("evaluacion", "decodificacion"):
        cuerpo = _solve(tipo).json()
        assert cuerpo.get("aviso") is None
        assert cuerpo["resultados"][0].get("aviso") is None


def test_aprendizaje_historial_final_es_el_del_modelo_devuelto() -> None:
    cuerpo = _solve("aprendizaje", max_iter=3, tol=1e-12).json()
    evaluado = _solve("evaluacion", cuerpo["modelo"]).json()["resultados"][0]
    assert cuerpo["historial"][-1] == pytest.approx(evaluado["log_verosimilitud"], abs=1e-9)


SEQ_SIM = [list("xyxxyyxxxy")] * 3


def test_aprendizaje_simetrico_sin_semilla_avisa() -> None:
    cuerpo = _solve("aprendizaje", UNIFORME, SEQ_SIM).json()
    assert "simétrico" in cuerpo["aviso"] and "semilla" in cuerpo["aviso"]


def test_aprendizaje_con_semilla_rompe_simetria_y_no_avisa() -> None:
    cuerpo = _solve("aprendizaje", UNIFORME, SEQ_SIM, semilla=7).json()
    assert cuerpo.get("aviso") is None
    B = np.array(cuerpo["modelo"]["B"])
    assert not np.allclose(B[0], B[1], atol=1e-3)
    otra = _solve("aprendizaje", UNIFORME, SEQ_SIM, semilla=7).json()
    assert otra["modelo"]["B"] == cuerpo["modelo"]["B"]


def test_aprendizaje_modelo_asimetrico_sin_semilla_no_avisa() -> None:
    assert _solve("aprendizaje", max_iter=5).json().get("aviso") is None


@pytest.mark.parametrize(
    "extra",
    [{"max_iter": 1001}, {"tol": 1e-13}, {"semilla": -1}],
)
def test_limites_de_parametros_dan_422(extra) -> None:
    assert _solve("aprendizaje", **extra).status_code == 422


def test_limites_de_parametros_en_el_borde_son_validos() -> None:
    assert _solve("aprendizaje", max_iter=1000, tol=1e-12).status_code == 200


def test_limite_de_secuencias_y_observaciones() -> None:
    una = ["Paraguas"]
    assert _solve("evaluacion", secuencias=[una] * 100).status_code == 200
    assert _solve("evaluacion", secuencias=[una] * 101).status_code == 422
    assert _solve("evaluacion", secuencias=[["Sin"] * 5000]).status_code == 200
    assert _solve("evaluacion", secuencias=[["Sin"] * 5001]).status_code == 422
