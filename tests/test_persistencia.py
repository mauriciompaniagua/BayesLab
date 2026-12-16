"""Persistencia JSON: round-trip con cualquier orden de aristas y formato ``cpts``."""

from __future__ import annotations

import itertools
import json
import random
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.core.bayesian_net import BayesianNetwork
from src.core.inference import VariableEliminationEngine

RAIZ = Path(__file__).resolve().parents[1]
REDES = sorted((RAIZ / "data" / "test_networks").glob("*.json"))
CLIENT = TestClient(app)


def _red_aleatoria(semilla: int) -> BayesianNetwork:
    """DAG aleatorio de 3 a 10 nodos, con aristas insertadas en orden barajado."""
    rng = random.Random(semilla)
    gen = np.random.default_rng(semilla)
    n = rng.randint(3, 10)
    nombres = [f"V{i}" for i in range(n)]
    red = BayesianNetwork()
    for nombre in nombres:
        red.add_node(nombre, [f"e{k}" for k in range(rng.randint(2, 3))])
    posibles = [(nombres[i], nombres[j]) for i in range(n) for j in range(i + 1, n)]
    aristas = [a for a in posibles if rng.random() < 0.4]
    # Un hijo con varios padres insertados al revés es el caso que fallaba.
    rng.shuffle(aristas)
    aristas.sort(key=lambda a: a[1] != nombres[-1])
    for padre, hijo in aristas:
        red.add_edge(padre, hijo)
    for nombre in nombres:
        forma = tuple(
            len(red.graph.nodes[v]["states"]) for v in red._parents(nombre) + [nombre]
        )
        red.set_cpt(nombre, gen.dirichlet(np.ones(forma[-1]), size=forma[:-1]))
    return red


def _consulta(red: BayesianNetwork, semilla: int) -> tuple[list[str], dict[str, str]]:
    rng = random.Random(1000 + semilla)
    nodos = list(red.graph.nodes)
    elegidos = rng.sample(nodos, min(3, len(nodos)))
    consulta = elegidos[:1]
    evidencia = {v: red.graph.nodes[v]["states"][0] for v in elegidos[1:]}
    return consulta, evidencia


def _posterior(red: BayesianNetwork, consulta, evidencia) -> np.ndarray:
    return VariableEliminationEngine(red).query(consulta, evidencia).values


@pytest.mark.parametrize("semilla", range(12))
def test_roundtrip_redes_aleatorias(semilla: int, tmp_path: Path) -> None:
    red = _red_aleatoria(semilla)
    consulta, evidencia = _consulta(red, semilla)
    ruta = tmp_path / "red.json"
    red.save_json(str(ruta))
    cargada = BayesianNetwork.load_json(str(ruta))
    assert set(cargada.graph.edges) == set(red.graph.edges)
    for nodo in red.graph.nodes:
        assert cargada._parents(nodo) == red._parents(nodo)
    np.testing.assert_allclose(
        _posterior(cargada, consulta, evidencia),
        _posterior(red, consulta, evidencia),
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize("semilla", range(12))
def test_archivo_antiguo_con_aristas_reordenadas(semilla: int) -> None:
    """Un archivo cuyas CPT usan otro orden de padres se alinea al cargarlo."""
    red = _red_aleatoria(semilla)
    consulta, evidencia = _consulta(red, semilla)
    doc = red.to_dict()
    # El serializador anterior ordenaba las aristas por nodo origen.
    doc["edges"] = [{"parent": p, "child": c} for p, c in sorted(red.graph.edges)]
    cargada = BayesianNetwork.from_dict(json.loads(json.dumps(doc)))
    np.testing.assert_allclose(
        _posterior(cargada, consulta, evidencia),
        _posterior(red, consulta, evidencia),
        rtol=0,
        atol=1e-12,
    )


def test_save_api_aristas_inversas_se_puede_recargar(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("BAYESLAB_NETWORK_DIR", str(tmp_path))
    cpt_c = [0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.1, 0.9]
    red = {
        "nodes": [{"name": x, "states": ["s", "n"]} for x in "ABC"],
        "edges": [{"parent": "B", "child": "C"}, {"parent": "A", "child": "C"}],
        "cpts": [
            {"node": "A", "values": [0.5, 0.5]},
            {"node": "B", "values": [0.3, 0.7]},
            {"node": "C", "values": cpt_c, "variables": ["B", "A", "C"]},
        ],
    }
    r = CLIENT.post("/api/network/save", json=red)
    assert r.status_code == 200
    cuerpo = r.json()
    consulta = {"query_variables": ["C"], "evidence": {"A": "s"}}
    original = CLIENT.post("/api/infer", json={"network": red, "query": consulta}).json()

    desde_dict = BayesianNetwork.from_dict(cuerpo["network"])
    desde_disco = BayesianNetwork.load_json(cuerpo["path"])
    for cargada in (desde_dict, desde_disco):
        valores = _posterior(cargada, ["C"], {"A": "s"})
        np.testing.assert_allclose(
            valores, original["distribution"]["values"], rtol=0, atol=1e-12
        )


# ---------------------------------------------------------------- formato cpts
def _conjunta(red: BayesianNetwork, consulta: list[str], evidencia: dict[str, str]):
    """Posterior por enumeración de la conjunta, sin usar el motor."""
    nodos = list(red.graph.nodes)
    estados = [red.graph.nodes[n]["states"] for n in nodos]
    fact = red.factors()
    forma = tuple(len(e) for e in estados)
    pos = {n: i for i, n in enumerate(nodos)}
    dest = [
        tuple(range(len(red.graph.nodes[consulta[0]]["states"])))
    ]
    salida = np.zeros(len(estados[pos[consulta[0]]]))
    for idx in itertools.product(*[range(k) for k in forma]):
        if any(estados[pos[v]][idx[pos[v]]] != s for v, s in evidencia.items()):
            continue
        p = 1.0
        for f in fact:
            p *= f.values[tuple(idx[pos[v]] for v in f.variables)]
        salida[idx[pos[consulta[0]]]] += p
    return salida / salida.sum()


@pytest.mark.parametrize("ruta", REDES, ids=lambda p: p.name)
def test_load_json_formato_cpts_coincide_con_la_conjunta(ruta: Path) -> None:
    red = BayesianNetwork.load_json(str(ruta))
    nodos = list(red.graph.nodes)
    consulta = [nodos[-1]]
    evidencia = {nodos[0]: red.graph.nodes[nodos[0]]["states"][0]}
    obtenido = VariableEliminationEngine(red).query(consulta, evidencia).values
    esperado = _conjunta(red, consulta, evidencia)
    np.testing.assert_allclose(obtenido, esperado, rtol=0, atol=1e-10)


def _ejemplo() -> dict:
    return json.loads((REDES[0]).read_text(encoding="utf-8"))


def test_load_json_cpt_corrupta_en_cpts_da_error(tmp_path: Path) -> None:
    doc = _ejemplo()
    doc["cpts"][0]["values"] = [0.9, 0.9]
    ruta = tmp_path / "mala.json"
    ruta.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="no suma 1"):
        BayesianNetwork.load_json(str(ruta))


def test_from_dict_cpts_incompletas_da_error() -> None:
    doc = _ejemplo()
    doc["cpts"] = doc["cpts"][:-1]
    with pytest.raises(ValueError, match="Faltan las CPT"):
        BayesianNetwork.from_dict(doc)


def test_from_dict_claves_desconocidas_dan_error() -> None:
    doc = _ejemplo()
    doc["tablas"] = doc.pop("cpts")
    with pytest.raises(ValueError, match="tablas"):
        BayesianNetwork.from_dict(doc)


def test_from_dict_cpt_repetida_o_de_nodo_ajeno_da_error() -> None:
    doc = _ejemplo()
    doc["cpts"].append(dict(doc["cpts"][0]))
    with pytest.raises(ValueError, match="repetida"):
        BayesianNetwork.from_dict(doc)
    doc = _ejemplo()
    doc["cpts"][0]["node"] = "Inexistente"
    with pytest.raises(ValueError, match="no están en la red"):
        BayesianNetwork.from_dict(doc)
