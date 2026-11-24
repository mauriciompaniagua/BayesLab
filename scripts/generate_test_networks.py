"""Genera las redes de prueba de BayesLab y resuelve una consulta en cada una.

Cada red se construye con ``BayesianNetwork``, se comprueba como DAG con CPT
válidas y se escribe en ``data/test_networks/`` con el cuerpo que aceptan
``POST /api/network/validate`` y ``POST /api/infer``: nodos, aristas y una
CPT por nodo. Después el script recarga ese JSON por el mismo contrato y
consulta ``VariableEliminationEngine``.

La posterior se contrasta con la enumeración de la conjunta. En la red del
aspersor, además, se exige la fracción conocida 101/141.

Uso, desde la raíz del proyecto::

    python scripts/generate_test_networks.py
"""

from __future__ import annotations

import itertools
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.main import NetworkPayload, build_network
from src.core.bayesian_net import BayesianNetwork
from src.core.factor import Factor
from src.core.inference import VariableEliminationEngine

OUTPUT_DIR = PROJECT_ROOT / "data" / "test_networks"
SUM_TOLERANCE = 1e-12
POSTERIOR_TOLERANCE = 1e-9

SI = "Sí"
NO = "No"
ALERTA = "Alerta"
NORMAL = "Normal"
BINARIO = [SI, NO]
SENSOR = [ALERTA, NORMAL]


@dataclass(frozen=True, slots=True)
class QuerySpec:
    """Consulta que queda como referencia de una red.

    Attributes:
        variables: Variables de la distribución pedida.
        evidence: Estados observados.
        expression: Lectura de la consulta para el reporte.
    """

    variables: list[str]
    evidence: dict[str, str]
    expression: str


@dataclass(frozen=True, slots=True)
class NetworkSpec:
    """Red de prueba, su archivo y la consulta oficial.

    Attributes:
        filename: Nombre del JSON dentro de ``data/test_networks``.
        title: Título corto del reporte.
        summary: Topología en una línea.
        node_count: Cantidad de nodos exigida.
        network: Red ya validada por el núcleo.
        query: Consulta que se resuelve por eliminación de variables.
        closed_form: Texto con una fracción exacta, si existe.
    """

    filename: str
    title: str
    summary: str
    node_count: int
    network: BayesianNetwork
    query: QuerySpec
    closed_form: str | None = None


def _distribution(*probabilities: float) -> list[float]:
    """Exige que una fila de la CPT sume 1 antes de guardarla.

    Args:
        probabilities: Probabilidades de los estados, en orden del dominio.

    Returns:
        La misma fila como lista de ``float``.

    Raises:
        ValueError: Si la fila no suma 1 dentro de ``1e-12``.
    """
    row = [float(value) for value in probabilities]
    if abs(sum(row) - 1.0) > SUM_TOLERANCE:
        raise ValueError(f"Una fila de la CPT suma {sum(row)} y no 1.")
    return row


def _cpt_one_parent(rows: list[tuple[float, float]]) -> list[list[float]]:
    """Arma una CPT binaria de un padre: ``values[padre][hijo]``.

    Args:
        rows: ``(P(primer estado), P(segundo estado))`` por estado del padre.

    Returns:
        Tabla anidada con forma ``(padres, hijo)``.
    """
    return [_distribution(*row) for row in rows]


def _cpt_two_parents(
    rows: list[list[tuple[float, float]]],
) -> list[list[list[float]]]:
    """Arma una CPT binaria de dos padres: ``values[p1][p2][hijo]``.

    Args:
        rows: Filas indexadas por el primer padre y, dentro, por el segundo.

    Returns:
        Tabla anidada con forma ``(padre1, padre2, hijo)``.
    """
    return [[_distribution(*cell) for cell in row] for row in rows]


def _cpt_three_parents(
    blocks: list[list[list[tuple[float, float]]]],
) -> list[list[list[list[float]]]]:
    """Arma una CPT binaria de tres padres: ``values[p1][p2][p3][hijo]``.

    Args:
        blocks: Celdas indexadas por los tres padres, en ese orden.

    Returns:
        Tabla anidada con forma ``(padre1, padre2, padre3, hijo)``.
    """
    return [
        [[_distribution(*cell) for cell in plane] for plane in block]
        for block in blocks
    ]


def _place(x: float, y: float) -> dict[str, float]:
    """Devuelve una posición de lienzo.

    Args:
        x: Coordenada horizontal.
        y: Coordenada vertical.

    Returns:
        Diccionario ``{"x", "y"}`` aceptado por ``add_node``.
    """
    return {"x": x, "y": y}


def _sprinkler() -> NetworkSpec:
    """Red clásica Lluvia -> Césped mojado <- Rociador.

    Las CPT son las de las pruebas del motor. Con ellas,
    ``P(Lluvia = Sí | Césped = Sí) = 101/141``.

    Returns:
        Especificación de la red de 3 nodos.
    """
    network = BayesianNetwork()
    network.add_node("Lluvia", BINARIO, _place(200, 40))
    network.add_node("Rociador", BINARIO, _place(40, 40))
    network.add_node("CespedMojado", BINARIO, _place(120, 220))
    network.add_edge("Lluvia", "CespedMojado")
    network.add_edge("Rociador", "CespedMojado")
    network.set_cpt("Lluvia", _distribution(0.2, 0.8))
    network.set_cpt("Rociador", _distribution(0.1, 0.9))
    # Ejes: Lluvia, Rociador, CespedMojado. Índice 0 = Sí, 1 = No.
    network.set_cpt(
        "CespedMojado",
        _cpt_two_parents(
            [
                [(0.99, 0.01), (0.90, 0.10)],
                [(0.90, 0.10), (0.00, 1.00)],
            ]
        ),
    )
    return NetworkSpec(
        filename="red_01_aspersor_3.json",
        title="Aspersor clásico",
        summary="Lluvia -> CespedMojado <- Rociador",
        node_count=3,
        network=network,
        query=QuerySpec(
            variables=["Lluvia"],
            evidence={"CespedMojado": SI},
            expression="P(Lluvia | CespedMojado = Sí)",
        ),
        closed_form="P(Sí) = 101/141; P(No) = 40/141",
    )


def _alarm() -> NetworkSpec:
    """Red de alarma: Robo y Terremoto disparan Alarma, y esta una llamada.

    Las probabilidades son las de Russell y Norvig para robo, terremoto,
    alarma y la llamada de John, aquí como un solo vecino.

    Returns:
        Especificación de la red de 4 nodos.
    """
    network = BayesianNetwork()
    network.add_node("Robo", BINARIO, _place(40, 40))
    network.add_node("Terremoto", BINARIO, _place(280, 40))
    network.add_node("Alarma", BINARIO, _place(160, 200))
    network.add_node("LlamadaVecinos", BINARIO, _place(160, 360))
    network.add_edge("Robo", "Alarma")
    network.add_edge("Terremoto", "Alarma")
    network.add_edge("Alarma", "LlamadaVecinos")
    network.set_cpt("Robo", _distribution(0.001, 0.999))
    network.set_cpt("Terremoto", _distribution(0.002, 0.998))
    # Ejes: Robo, Terremoto, Alarma.
    network.set_cpt(
        "Alarma",
        _cpt_two_parents(
            [
                [(0.95, 0.05), (0.94, 0.06)],
                [(0.29, 0.71), (0.001, 0.999)],
            ]
        ),
    )
    # Ejes: Alarma, LlamadaVecinos.
    network.set_cpt(
        "LlamadaVecinos",
        _cpt_one_parent([(0.90, 0.10), (0.05, 0.95)]),
    )
    return NetworkSpec(
        filename="red_02_alarma_4.json",
        title="Alarma de robo",
        summary="Robo -> Alarma <- Terremoto; Alarma -> LlamadaVecinos",
        node_count=4,
        network=network,
        query=QuerySpec(
            variables=["Robo"],
            evidence={"LlamadaVecinos": SI},
            expression="P(Robo | LlamadaVecinos = Sí)",
        ),
    )


def _hiring() -> NetworkSpec:
    """Cinco nodos: estudio, examen, estrés, referencias y contratación.

    ``Referencias`` es el quinto nodo. Entra a ``Contratacion`` junto con el
    examen y el estrés. El estudio previo es padre del examen y del estrés.

    Returns:
        Especificación de la red de 5 nodos.
    """
    network = BayesianNetwork()
    network.add_node("EstudioPrevio", BINARIO, _place(180, 20))
    network.add_node("ExamenAprobado", BINARIO, _place(20, 180))
    network.add_node("EstresLaboral", BINARIO, _place(180, 180))
    network.add_node("Referencias", BINARIO, _place(360, 180))
    network.add_node("Contratacion", BINARIO, _place(180, 360))
    network.add_edge("EstudioPrevio", "ExamenAprobado")
    network.add_edge("EstudioPrevio", "EstresLaboral")
    network.add_edge("ExamenAprobado", "Contratacion")
    network.add_edge("EstresLaboral", "Contratacion")
    network.add_edge("Referencias", "Contratacion")
    network.set_cpt("EstudioPrevio", _distribution(0.60, 0.40))
    network.set_cpt("Referencias", _distribution(0.50, 0.50))
    network.set_cpt(
        "ExamenAprobado",
        _cpt_one_parent([(0.80, 0.20), (0.30, 0.70)]),
    )
    network.set_cpt(
        "EstresLaboral",
        _cpt_one_parent([(0.25, 0.75), (0.55, 0.45)]),
    )
    # Ejes: ExamenAprobado, EstresLaboral, Referencias, Contratacion.
    # Dentro de cada bloque, índice 0 = Sí y 1 = No.
    network.set_cpt(
        "Contratacion",
        _cpt_three_parents(
            [
                [
                    [(0.70, 0.30), (0.55, 0.45)],
                    [(0.90, 0.10), (0.80, 0.20)],
                ],
                [
                    [(0.25, 0.75), (0.10, 0.90)],
                    [(0.40, 0.60), (0.20, 0.80)],
                ],
            ]
        ),
    )
    return NetworkSpec(
        filename="red_03_contratacion_5.json",
        title="Contratación",
        summary=(
            "EstudioPrevio -> ExamenAprobado -> Contratacion; "
            "EstudioPrevio -> EstresLaboral -> Contratacion; "
            "Referencias -> Contratacion"
        ),
        node_count=5,
        network=network,
        query=QuerySpec(
            variables=["Contratacion"],
            evidence={"ExamenAprobado": SI},
            expression="P(Contratacion | ExamenAprobado = Sí)",
        ),
    )


def _diagnosis() -> NetworkSpec:
    """Cadena de diagnóstico: un contagio se bifurca y converge en el diagnóstico.

    La forma es ``N1 -> N2 -> N4``, ``N1 -> N3 -> N5`` y ``N4, N5 -> N6``.

    Returns:
        Especificación de la red de 6 nodos.
    """
    network = BayesianNetwork()
    network.add_node("Contagio", BINARIO, _place(200, 20))
    network.add_node("InfeccionViral", BINARIO, _place(40, 160))
    network.add_node("InfeccionBacteriana", BINARIO, _place(360, 160))
    network.add_node("Fiebre", BINARIO, _place(40, 300))
    network.add_node("Tos", BINARIO, _place(360, 300))
    network.add_node("Diagnostico", BINARIO, _place(200, 460))
    network.add_edge("Contagio", "InfeccionViral")
    network.add_edge("Contagio", "InfeccionBacteriana")
    network.add_edge("InfeccionViral", "Fiebre")
    network.add_edge("InfeccionBacteriana", "Tos")
    network.add_edge("Fiebre", "Diagnostico")
    network.add_edge("Tos", "Diagnostico")
    network.set_cpt("Contagio", _distribution(0.15, 0.85))
    network.set_cpt(
        "InfeccionViral",
        _cpt_one_parent([(0.80, 0.20), (0.05, 0.95)]),
    )
    network.set_cpt(
        "InfeccionBacteriana",
        _cpt_one_parent([(0.30, 0.70), (0.10, 0.90)]),
    )
    network.set_cpt(
        "Fiebre",
        _cpt_one_parent([(0.90, 0.10), (0.15, 0.85)]),
    )
    network.set_cpt(
        "Tos",
        _cpt_one_parent([(0.85, 0.15), (0.20, 0.80)]),
    )
    # Ejes: Fiebre, Tos, Diagnostico.
    network.set_cpt(
        "Diagnostico",
        _cpt_two_parents(
            [
                [(0.95, 0.05), (0.60, 0.40)],
                [(0.55, 0.45), (0.05, 0.95)],
            ]
        ),
    )
    return NetworkSpec(
        filename="red_04_diagnostico_6.json",
        title="Diagnóstico médico",
        summary=(
            "Contagio -> InfeccionViral -> Fiebre; "
            "Contagio -> InfeccionBacteriana -> Tos; "
            "Fiebre, Tos -> Diagnostico"
        ),
        node_count=6,
        network=network,
        query=QuerySpec(
            variables=["Diagnostico"],
            evidence={"Contagio": SI},
            expression="P(Diagnostico | Contagio = Sí)",
        ),
    )


def _sensors() -> NetworkSpec:
    """Diez sensores en tres rombos en serie.

    ``S1`` alimenta dos ramas que se reúnen en ``S4``, ``S7`` y ``S10``.
    Cada convergencia tiene dos padres, así que la anchura de árbol queda en 2.

    Returns:
        Especificación de la red de 10 nodos.
    """
    network = BayesianNetwork()
    positions = {
        "S1": _place(200, 20),
        "S2": _place(60, 130),
        "S3": _place(340, 130),
        "S4": _place(200, 240),
        "S5": _place(60, 350),
        "S6": _place(340, 350),
        "S7": _place(200, 460),
        "S8": _place(60, 570),
        "S9": _place(340, 570),
        "S10": _place(200, 680),
    }
    for name, position in positions.items():
        network.add_node(name, SENSOR, position)
    edges = [
        ("S1", "S2"),
        ("S1", "S3"),
        ("S2", "S4"),
        ("S3", "S4"),
        ("S4", "S5"),
        ("S4", "S6"),
        ("S5", "S7"),
        ("S6", "S7"),
        ("S7", "S8"),
        ("S7", "S9"),
        ("S8", "S10"),
        ("S9", "S10"),
    ]
    for parent, child in edges:
        network.add_edge(parent, child)

    network.set_cpt("S1", _distribution(0.25, 0.75))
    single_parent = {
        "S2": [(0.85, 0.15), (0.10, 0.90)],
        "S3": [(0.75, 0.25), (0.08, 0.92)],
        "S5": [(0.80, 0.20), (0.12, 0.88)],
        "S6": [(0.70, 0.30), (0.15, 0.85)],
        "S8": [(0.88, 0.12), (0.10, 0.90)],
        "S9": [(0.78, 0.22), (0.12, 0.88)],
    }
    for name, rows in single_parent.items():
        network.set_cpt(name, _cpt_one_parent(rows))

    # Ejes de S4: S2, S3. Ejes de S7: S5, S6. Ejes de S10: S8, S9.
    # Cada celda es P(Alerta), P(Normal) dado (padre1, padre2).
    network.set_cpt(
        "S4",
        _cpt_two_parents(
            [
                [(0.95, 0.05), (0.72, 0.28)],
                [(0.68, 0.32), (0.04, 0.96)],
            ]
        ),
    )
    network.set_cpt(
        "S7",
        _cpt_two_parents(
            [
                [(0.93, 0.07), (0.70, 0.30)],
                [(0.66, 0.34), (0.05, 0.95)],
            ]
        ),
    )
    network.set_cpt(
        "S10",
        _cpt_two_parents(
            [
                [(0.97, 0.03), (0.74, 0.26)],
                [(0.69, 0.31), (0.03, 0.97)],
            ]
        ),
    )
    return NetworkSpec(
        filename="red_05_sensores_10.json",
        title="Sensores industriales",
        summary="S1 -> {S2, S3} -> S4 -> {S5, S6} -> S7 -> {S8, S9} -> S10",
        node_count=10,
        network=network,
        query=QuerySpec(
            variables=["S10"],
            evidence={"S1": ALERTA},
            expression="P(S10 | S1 = Alerta)",
        ),
    )


def _cybersecurity() -> NetworkSpec:
    """Resiliencia de un protocolo post-cuántico, del hardware al protocolo.

    Diez variables binarias. Las CPT usan el orden de padres con el que se
    agregan las aristas: el primer padre es el eje más lento.

    Returns:
        Especificación de la red de 10 nodos.
    """
    bajo, alto = "Bajo", "Alto"
    estable, inestable = "Estable", "Inestable"
    estandar, post = "Estandar", "PostCuantica"
    baja, alta = "Baja", "Alta"
    ausente, detectado = "Ausente", "Detectado"
    exito, fallo = "Exito", "Fallo"
    protegido, vulnerable = "Protegido", "Vulnerable"
    seguro, comprometido = "Seguro", "Comprometido"
    cifrado_seguro, vulnerado = "Seguro", "Vulnerado"
    robusto, fragil = "Robusto", "Fragil"

    network = BayesianNetwork()
    # El orden de alta hace que ``graph.edges`` enumere, para cada hijo, los
    # padres en el orden de los ejes de su CPT.
    network.add_node("DecoherenciaCuantica", [estable, inestable], _place(40, 190))
    network.add_node("RuidoTermico", [bajo, alto], _place(40, 16))
    network.add_node("TasaErrorTransito", [baja, alta], _place(160, 364))
    network.add_node("ExposicionMitM", [protegido, vulnerable], _place(760, 16))
    network.add_node("AtaqueSideChannel", [ausente, detectado], _place(520, 16))
    network.add_node("FalloValidacion", [exito, fallo], _place(280, 538))
    network.add_node("IntrusionPerimetro", [seguro, comprometido], _place(640, 190))
    network.add_node("CompromisoCifrado", [cifrado_seguro, vulnerado], _place(460, 712))
    network.add_node("DimensionClave", [estandar, post], _place(280, 16))
    network.add_node("ResilienciaProtocolo", [robusto, fragil], _place(280, 886))

    edges = [
        ("DecoherenciaCuantica", "TasaErrorTransito"),
        ("RuidoTermico", "DecoherenciaCuantica"),
        ("RuidoTermico", "TasaErrorTransito"),
        ("TasaErrorTransito", "FalloValidacion"),
        ("ExposicionMitM", "IntrusionPerimetro"),
        ("AtaqueSideChannel", "IntrusionPerimetro"),
        ("FalloValidacion", "CompromisoCifrado"),
        ("IntrusionPerimetro", "CompromisoCifrado"),
        ("CompromisoCifrado", "ResilienciaProtocolo"),
        ("DimensionClave", "FalloValidacion"),
        ("DimensionClave", "ResilienciaProtocolo"),
    ]
    for parent, child in edges:
        network.add_edge(parent, child)

    network.set_cpt("RuidoTermico", _distribution(0.72, 0.28))
    network.set_cpt(
        "DecoherenciaCuantica",
        _cpt_one_parent(
            [
                (0.88, 0.12),
                (0.22, 0.78),
            ]
        ),
    )
    network.set_cpt("DimensionClave", _distribution(0.35, 0.65))
    # Ejes: DecoherenciaCuantica, RuidoTermico, TasaErrorTransito.
    network.set_cpt(
        "TasaErrorTransito",
        _cpt_two_parents(
            [
                [(0.94, 0.06), (0.58, 0.42)],
                [(0.36, 0.64), (0.07, 0.93)],
            ]
        ),
    )
    network.set_cpt("AtaqueSideChannel", _distribution(0.82, 0.18))
    # Ejes: TasaErrorTransito, DimensionClave, FalloValidacion.
    network.set_cpt(
        "FalloValidacion",
        _cpt_two_parents(
            [
                [(0.91, 0.09), (0.97, 0.03)],
                [(0.28, 0.72), (0.63, 0.37)],
            ]
        ),
    )
    network.set_cpt("ExposicionMitM", _distribution(0.77, 0.23))
    # Ejes: ExposicionMitM, AtaqueSideChannel, IntrusionPerimetro.
    network.set_cpt(
        "IntrusionPerimetro",
        _cpt_two_parents(
            [
                [(0.98, 0.02), (0.74, 0.26)],
                [(0.41, 0.59), (0.06, 0.94)],
            ]
        ),
    )
    # Ejes: FalloValidacion, IntrusionPerimetro, CompromisoCifrado.
    network.set_cpt(
        "CompromisoCifrado",
        _cpt_two_parents(
            [
                [(0.99, 0.01), (0.46, 0.54)],
                [(0.52, 0.48), (0.04, 0.96)],
            ]
        ),
    )
    # Ejes: CompromisoCifrado, DimensionClave, ResilienciaProtocolo.
    network.set_cpt(
        "ResilienciaProtocolo",
        _cpt_two_parents(
            [
                [(0.71, 0.29), (0.95, 0.05)],
                [(0.11, 0.89), (0.43, 0.57)],
            ]
        ),
    )
    return NetworkSpec(
        filename="red_06_ciberseguridad_10.json",
        title="Ciberseguridad post-cuántica",
        summary=(
            "RuidoTermico -> DecoherenciaCuantica -> TasaErrorTransito -> "
            "FalloValidacion -> CompromisoCifrado -> ResilienciaProtocolo; "
            "DimensionClave -> {FalloValidacion, ResilienciaProtocolo}; "
            "ExposicionMitM, AtaqueSideChannel -> IntrusionPerimetro -> CompromisoCifrado"
        ),
        node_count=10,
        network=network,
        query=QuerySpec(
            variables=["ResilienciaProtocolo"],
            evidence={"RuidoTermico": alto, "AtaqueSideChannel": detectado},
            expression=(
                "P(ResilienciaProtocolo | RuidoTermico = Alto, "
                "AtaqueSideChannel = Detectado)"
            ),
        ),
    )


def _assert_core(network: BayesianNetwork, node_count: int) -> None:
    """Comprueba tamaño, aciclicidad y que cada fila de CPT sume 1.

    Args:
        network: Red construida con el núcleo.
        node_count: Cantidad de nodos que debe tener.

    Raises:
        ValueError: Si el tamaño, el DAG o alguna CPT no cumplen.
    """
    actual = network.graph.number_of_nodes()
    if actual != node_count:
        raise ValueError(f"Se esperaban {node_count} nodos y hay {actual}.")
    if not nx.is_directed_acyclic_graph(network.graph):
        raise ValueError("La red no es un DAG.")
    factors = network.factors()
    if len(factors) != node_count:
        raise ValueError("Hay nodos sin CPT.")
    for factor in factors:
        sums = np.sum(factor.values, axis=-1)
        if np.any(np.abs(sums - 1.0) > SUM_TOLERANCE):
            rendered = np.array2string(np.asarray(sums), precision=12)
            names = ", ".join(factor.variables)
            raise ValueError(f"La CPT de ({names}) no suma 1. Sumas: {rendered}.")
        if np.any(factor.values < -SUM_TOLERANCE):
            raise ValueError(f"La CPT de {factor.variables} tiene valores negativos.")


def _api_payload(network: BayesianNetwork) -> dict[str, Any]:
    """Traduce la red al cuerpo JSON de los endpoints de red.

    ``values`` conserva la forma ``(*padres, nodo)``. ``variables`` fija el
    orden de esos ejes.

    Args:
        network: Red con una CPT en cada nodo.

    Returns:
        Documento con ``nodes``, ``edges`` y ``cpts``.

    Raises:
        ValueError: Si algún nodo no tiene CPT.
    """
    document = network.to_dict()
    factors = network.factors()
    nodes: list[dict[str, Any]] = []
    cpts: list[dict[str, Any]] = []
    for node, factor in zip(document["nodes"], factors, strict=True):
        cpt = node["cpt"]
        if cpt is None:
            raise ValueError(f"El nodo {node['name']!r} no tiene CPT.")
        if cpt["variables"] != factor.variables:
            raise ValueError(f"Los ejes de la CPT de {node['name']!r} no coinciden.")
        nodes.append(
            {
                "name": node["name"],
                "states": node["states"],
                "position": node["position"],
            }
        )
        cpts.append(
            {
                "node": node["name"],
                "variables": list(factor.variables),
                "values": factor.values.tolist(),
            }
        )
    return {"nodes": nodes, "edges": document["edges"], "cpts": cpts}


def _reload(payload: dict[str, Any]) -> BayesianNetwork:
    """Vuelve a construir la red con el validador de la API.

    Args:
        payload: JSON leído del archivo escrito.

    Returns:
        Red aceptada por ``NetworkPayload`` y por ``BayesianNetwork``.
    """
    return build_network(NetworkPayload.model_validate(payload))


def _same_network(left: BayesianNetwork, right: BayesianNetwork) -> None:
    """Comprueba que la red recargada conserve nodos, aristas y CPT.

    Args:
        left: Red original.
        right: Red reconstruida desde el JSON.

    Raises:
        ValueError: Si la estructura o alguna tabla difiere.
    """
    left_doc = left.to_dict()
    right_doc = right.to_dict()
    if [node["name"] for node in left_doc["nodes"]] != [
        node["name"] for node in right_doc["nodes"]
    ]:
        raise ValueError("El orden de los nodos cambió al recargar el JSON.")
    if left_doc["edges"] != right_doc["edges"]:
        raise ValueError("Las aristas cambiaron al recargar el JSON.")
    for original, loaded in zip(left_doc["nodes"], right_doc["nodes"]):
        if original["states"] != loaded["states"]:
            raise ValueError(f"Los estados de {original['name']!r} cambiaron.")
        if original["cpt"]["variables"] != loaded["cpt"]["variables"]:
            raise ValueError(f"Los ejes de la CPT de {original['name']!r} cambiaron.")
        if not np.allclose(
            original["cpt"]["values"],
            loaded["cpt"]["values"],
            atol=SUM_TOLERANCE,
            rtol=0.0,
        ):
            raise ValueError(f"La CPT de {original['name']!r} cambió al recargar.")


def _enumerated_posterior(
    network: BayesianNetwork,
    query: str,
    evidence: dict[str, str],
) -> dict[str, float]:
    """Calcula la posterior sumando la conjunta de todas las asignaciones.

    Args:
        network: Red binaria o, en general, discreta y pequeña.
        query: Variable consultada.
        evidence: Estados observados.

    Returns:
        Probabilidad de cada estado de ``query`` dado ``evidence``.

    Raises:
        ValueError: Si la evidencia tiene probabilidad 0.
    """
    names = list(network.graph.nodes)
    domains = [list(network.graph.nodes[name]["states"]) for name in names]
    factors = network.factors()
    totals = {
        state: 0.0 for state in network.graph.nodes[query]["states"]
    }
    for combo in itertools.product(*domains):
        assignment = dict(zip(names, combo))
        if any(assignment[name] != state for name, state in evidence.items()):
            continue
        probability = 1.0
        for factor in factors:
            coords = tuple(
                factor.domain[variable].index(assignment[variable])
                for variable in factor.variables
            )
            probability *= float(factor.values[coords])
        totals[assignment[query]] += probability
    mass = sum(totals.values())
    if mass <= 0.0:
        raise ValueError("La evidencia tiene probabilidad 0.")
    return {state: value / mass for state, value in totals.items()}


def _posterior_rows(factor: Factor) -> list[tuple[str, float]]:
    """Alinea cada estado de la consulta con su probabilidad.

    Args:
        factor: Posterior de una sola variable.

    Returns:
        Parejas ``(estado, probabilidad)`` en el orden del dominio.

    Raises:
        ValueError: Si el factor no es una distribución univariada.
    """
    if len(factor.variables) != 1:
        raise ValueError("La referencia oficial es una consulta de una variable.")
    variable = factor.variables[0]
    return [
        (state, float(probability))
        for state, probability in zip(
            factor.domain[variable],
            factor.values.reshape(-1),
            strict=True,
        )
    ]


def _write_network(spec: NetworkSpec) -> tuple[Path, BayesianNetwork, Factor, list[str]]:
    """Valida, guarda y consulta una red.

    Args:
        spec: Red y consulta oficial.

    Returns:
        Ruta del JSON, red recargada, posterior y orden de eliminación.

    Raises:
        ValueError: Si la red, el archivo o la posterior no cuadran.
    """
    _assert_core(spec.network, spec.node_count)
    payload = _api_payload(spec.network)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / spec.filename
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    loaded_payload = json.loads(path.read_text(encoding="utf-8"))
    loaded = _reload(loaded_payload)
    _assert_core(loaded, spec.node_count)
    _same_network(spec.network, loaded)

    engine = VariableEliminationEngine(loaded)
    posterior, steps = engine.query(
        spec.query.variables,
        spec.query.evidence,
        return_log=True,
    )
    rows = _posterior_rows(posterior)
    total = sum(probability for _state, probability in rows)
    if abs(total - 1.0) > POSTERIOR_TOLERANCE:
        raise ValueError(f"La posterior de {spec.filename} suma {total}.")

    enumerated = _enumerated_posterior(
        loaded,
        spec.query.variables[0],
        spec.query.evidence,
    )
    for state, probability in rows:
        if abs(probability - enumerated[state]) > POSTERIOR_TOLERANCE:
            raise ValueError(
                f"Eliminación y enumeración difieren en {spec.filename}: "
                f"{state} -> {probability} frente a {enumerated[state]}."
            )
    if spec.filename == "red_01_aspersor_3.json":
        by_state = dict(rows)
        if abs(by_state[SI] - 101 / 141) > POSTERIOR_TOLERANCE:
            raise ValueError("P(Lluvia = Sí | Césped = Sí) no es 101/141.")
        if abs(by_state[NO] - 40 / 141) > POSTERIOR_TOLERANCE:
            raise ValueError("P(Lluvia = No | Césped = Sí) no es 40/141.")
    return path, loaded, posterior, [step.variable for step in steps]


def _field(label: str, value: str) -> None:
    """Imprime una fila del reporte con la etiqueta alineada.

    Args:
        label: Nombre del campo.
        value: Contenido.
    """
    print(f"  {label:<14}{value}")


def _print_report(
    index: int,
    total: int,
    spec: NetworkSpec,
    path: Path,
    posterior: Factor,
    elimination_order: list[str],
) -> None:
    """Imprime la posterior de una red como referencia de consola.

    Args:
        index: Número de red, empezando en 1.
        total: Cantidad de redes del lote.
        spec: Metadatos de la red.
        path: Archivo escrito.
        posterior: Distribución devuelta por el motor.
        elimination_order: Variables ocultas, en el orden de eliminación.
    """
    relative = path.relative_to(PROJECT_ROOT).as_posix()
    rows = _posterior_rows(posterior)
    variable = posterior.variables[0]
    vector = [probability for _state, probability in rows]
    names = ", ".join(spec.network.graph.nodes)
    condition = ", ".join(
        f"{name} = {state}" for name, state in spec.query.evidence.items()
    )
    order = ", ".join(elimination_order) or "(sin variables ocultas)"
    print(f"[{index}/{total}] {spec.title}")
    _field("Archivo", relative)
    _field(f"Nodos ({spec.node_count})", names)
    _field("Topología", spec.summary)
    _field("Consulta", spec.query.expression)
    _field("Orden VE", order)
    _field("Vector", repr(vector))
    for state, probability in rows:
        _field(
            "",
            f"P({variable} = {state} | {condition}) = {probability!r}",
        )
    _field("Suma", f"{sum(vector):.12f}")
    if spec.closed_form:
        _field("Forma exacta", spec.closed_form)
    _field("Contraste", "eliminación de variables = enumeración conjunta")
    print()


def main() -> None:
    """Genera las redes de prueba, las guarda y publica sus posteriores."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    specs = [
        _sprinkler(),
        _alarm(),
        _hiring(),
        _diagnosis(),
        _sensors(),
        _cybersecurity(),
    ]
    counts = [spec.node_count for spec in specs]
    if counts != [3, 4, 5, 6, 10, 10]:
        raise ValueError(f"Los tamaños deben ser 3, 4, 5, 6, 10 y 10; hay {counts}.")
    if len({spec.filename for spec in specs}) != len(specs):
        raise ValueError("Hay dos redes con el mismo nombre de archivo.")

    print("BayesLab — referencia oficial de las redes de prueba")
    print("Motor: VariableEliminationEngine")
    print("JSON: payload de POST /api/network/validate y POST /api/infer")
    print("Ejes de cada CPT: padres, en el orden de las aristas, y el nodo al final.")
    print()

    for index, spec in enumerate(specs, start=1):
        _path, _loaded, posterior, order = _write_network(spec)
        _print_report(index, len(specs), spec, _path, posterior, order)

    written = ", ".join(str(count) for count in counts)
    print(
        f"Listo: {len(specs)} redes ({written} nodos) en "
        f"{OUTPUT_DIR.relative_to(PROJECT_ROOT).as_posix()}/"
    )


if __name__ == "__main__":
    main()
