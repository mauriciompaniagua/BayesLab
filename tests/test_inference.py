"""Pruebas del motor de eliminación de variables.

La red es Lluvia -> CespedMojado <- Rociador. Lluvia y Rociador son
independientes. Con estas CPT:

    P(Lluvia = Sí) = 1/5
    P(Rociador = Sí) = 1/10
    P(Cesped = Sí | Sí, Sí) = 0.99
    P(Cesped = Sí | Sí, No) = 0.90
    P(Cesped = Sí | No, Sí) = 0.90
    P(Cesped = Sí | No, No) = 0

la posterior de referencia es:

    P(Cesped = Sí, Lluvia = Sí) = (1/5) * (909/1000) = 909/5000
    P(Cesped = Sí) = 1269/5000
    P(Lluvia = Sí | Cesped = Sí) = 909/1269 = 101/141
    P(Lluvia = No | Cesped = Sí) = 40/141
"""

from __future__ import annotations

import itertools
import math
import random

import networkx as nx
import numpy as np
import pytest

from src.core.bayesian_net import BayesianNetwork
from src.core.inference import VariableEliminationEngine

SI = "Sí"
NO = "No"
LLUVIA = "Lluvia"
ROCIADOR = "Rociador"
CESPED = "CespedMojado"

# P(Lluvia = Sí | CespedMojado = Sí) y su complemento.
P_LLUVIA_SI_DADO_CESPED = 101 / 141
P_LLUVIA_NO_DADO_CESPED = 40 / 141
TOLERANCIA = 1e-4


def _red_cesped() -> BayesianNetwork:
    """Construye la red clásica de tres nodos con las CPT de referencia.

    Returns:
        Red Lluvia -> CespedMojado <- Rociador.
    """
    red = BayesianNetwork()
    red.add_node(LLUVIA, [SI, NO])
    red.add_node(ROCIADOR, [SI, NO])
    red.add_node(CESPED, [SI, NO])
    red.add_edge(LLUVIA, CESPED)
    red.add_edge(ROCIADOR, CESPED)
    red.set_cpt(LLUVIA, [0.2, 0.8])
    red.set_cpt(ROCIADOR, [0.1, 0.9])
    # Ejes: Lluvia, Rociador, CespedMojado. Índice 0 = Sí, 1 = No.
    red.set_cpt(
        CESPED,
        [
            [[0.99, 0.01], [0.90, 0.10]],
            [[0.90, 0.10], [0.00, 1.00]],
        ],
    )
    return red


def _red_evidencia_imposible() -> BayesianNetwork:
    """Igual que la red clásica, pero el rociador nunca está encendido.

    Returns:
        Red en la que ``P(Rociador = Sí) = 0``.
    """
    red = _red_cesped()
    red.set_cpt(ROCIADOR, [0.0, 1.0])
    return red


def _joint(red: BayesianNetwork) -> dict[tuple[str, str, str], float]:
    """Enumera la conjunta multiplicando las CPT celda a celda.

    Args:
        red: Red de Lluvia, Rociador y CespedMojado.

    Returns:
        Probabilidad de cada asignación ``(Lluvia, Rociador, Cesped)``.
    """
    cpts = {factor.variables[-1]: factor for factor in red.factors()}
    joint: dict[tuple[str, str, str], float] = {}
    for lluvia in (SI, NO):
        for rociador in (SI, NO):
            for cesped in (SI, NO):
                assignment = {LLUVIA: lluvia, ROCIADOR: rociador, CESPED: cesped}
                probability = 1.0
                for factor in cpts.values():
                    probability *= factor.get_value(assignment)
                joint[(lluvia, rociador, cesped)] = probability
    return joint


@pytest.fixture
def red() -> BayesianNetwork:
    """Red de césped mojado usada por las consultas válidas.

    Returns:
        Red de tres nodos con CPT completas.
    """
    return _red_cesped()


@pytest.fixture
def motor(red: BayesianNetwork) -> VariableEliminationEngine:
    """Motor construido sobre la red de césped mojado.

    Args:
        red: Red entregada por el fixture.

    Returns:
        Motor listo para consultar.
    """
    return VariableEliminationEngine(red)


def test_probabilidad_de_lluvia_dado_cesped_mojado(
    motor: VariableEliminationEngine,
    red: BayesianNetwork,
) -> None:
    """P(Lluvia | Cesped = Sí) coincide con la fracción 101/141 y con la enumeración."""
    resultado = motor.query([LLUVIA], {CESPED: SI})
    conjunta = _joint(red)
    evidencia = sum(probability for (_lluvia, _rociador, cesped), probability in conjunta.items() if cesped == SI)
    esperado_si = (
        sum(
            probability
            for (lluvia, _rociador, cesped), probability in conjunta.items()
            if lluvia == SI and cesped == SI
        )
        / evidencia
    )
    esperado_no = (
        sum(
            probability
            for (lluvia, _rociador, cesped), probability in conjunta.items()
            if lluvia == NO and cesped == SI
        )
        / evidencia
    )

    assert resultado.variables == [LLUVIA]
    assert resultado.domain[LLUVIA] == [SI, NO]
    assert resultado.get_value({LLUVIA: SI}) == pytest.approx(esperado_si, abs=TOLERANCIA)
    assert resultado.get_value({LLUVIA: NO}) == pytest.approx(esperado_no, abs=TOLERANCIA)
    assert resultado.get_value({LLUVIA: SI}) == pytest.approx(
        P_LLUVIA_SI_DADO_CESPED,
        abs=TOLERANCIA,
    )
    assert resultado.get_value({LLUVIA: NO}) == pytest.approx(
        P_LLUVIA_NO_DADO_CESPED,
        abs=TOLERANCIA,
    )
    assert sum(resultado.values) == pytest.approx(1.0, abs=TOLERANCIA)


def test_el_orden_explicito_no_cambia_la_posterior(
    motor: VariableEliminationEngine,
) -> None:
    """Dos órdenes de las variables ocultas producen la misma marginal de Lluvia."""
    heuristica = motor.query([LLUVIA], {})
    primero_cesped = motor.query([LLUVIA], {}, [CESPED, ROCIADOR])
    primero_rociador = motor.query([LLUVIA], {}, [ROCIADOR, CESPED])

    assert heuristica.get_value({LLUVIA: SI}) == pytest.approx(0.2, abs=TOLERANCIA)
    assert primero_cesped.get_value({LLUVIA: SI}) == pytest.approx(0.2, abs=TOLERANCIA)
    assert primero_rociador.get_value({LLUVIA: SI}) == pytest.approx(0.2, abs=TOLERANCIA)
    assert [step.variable for step in motor.last_log] == [ROCIADOR, CESPED]


def test_la_heuristica_elimina_primero_el_menor_grado(
    motor: VariableEliminationEngine,
) -> None:
    """CespedMojado y Rociador tienen grado 2; el nombre desempató a favor del césped."""
    motor.query([LLUVIA], {})
    assert [step.variable for step in motor.last_log] == [CESPED, ROCIADOR]


def test_rociador_sin_el_cesped_no_informa_sobre_lluvia(
    motor: VariableEliminationEngine,
) -> None:
    """Sin observar el césped, Lluvia y Rociador quedan independientes."""
    resultado = motor.query([LLUVIA], {ROCIADOR: NO})
    assert resultado.get_value({LLUVIA: SI}) == pytest.approx(0.2, abs=TOLERANCIA)
    assert resultado.get_value({LLUVIA: NO}) == pytest.approx(0.8, abs=TOLERANCIA)


def test_consulta_conjunta_condicionada(
    motor: VariableEliminationEngine,
    red: BayesianNetwork,
) -> None:
    """P(Lluvia, Rociador | Cesped = Sí) conserva el orden de ejes pedido."""
    resultado = motor.query([ROCIADOR, LLUVIA], {CESPED: SI})
    conjunta = _joint(red)
    evidencia = sum(probability for (*_padres, cesped), probability in conjunta.items() if cesped == SI)

    assert resultado.variables == [ROCIADOR, LLUVIA]
    assert motor.last_log == []
    for rociador in (SI, NO):
        for lluvia in (SI, NO):
            esperado = conjunta[(lluvia, rociador, SI)] / evidencia
            obtenido = resultado.get_value({ROCIADOR: rociador, LLUVIA: lluvia})
            assert obtenido == pytest.approx(esperado, abs=TOLERANCIA)


def test_el_log_muestra_el_factor_intermedio(motor: VariableEliminationEngine) -> None:
    """Al eliminar Rociador queda P(Cesped = Sí | Lluvia), sin normalizar."""
    _resultado, log = motor.query([LLUVIA], {CESPED: SI}, return_log=True)
    assert len(log) == 1
    paso = log[0]
    assert paso.variable == ROCIADOR
    assert paso.input_scopes == ((ROCIADOR,), (LLUVIA, ROCIADOR))
    assert paso.output.variables == [LLUVIA]
    assert paso.output.get_value({LLUVIA: SI}) == pytest.approx(0.909, abs=TOLERANCIA)
    assert paso.output.get_value({LLUVIA: NO}) == pytest.approx(0.09, abs=TOLERANCIA)
    assert motor.last_log[0].variable == ROCIADOR


def test_la_consulta_no_modifica_las_cpt(
    motor: VariableEliminationEngine,
    red: BayesianNetwork,
) -> None:
    """Leer la posterior deja intacta la red que se serializaría."""
    antes = red.to_dict()
    motor.query([LLUVIA], {CESPED: SI})
    assert red.to_dict() == antes


def test_consulta_a_variable_inexistente(motor: VariableEliminationEngine) -> None:
    """Una variable fuera de la red no se puede consultar."""
    with pytest.raises(ValueError, match="Niebla"):
        motor.query(["Niebla"], {})


def test_evidencia_con_estado_invalido(motor: VariableEliminationEngine) -> None:
    """El estado observado tiene que pertenecer al dominio del nodo."""
    with pytest.raises(ValueError, match="Tal vez"):
        motor.query([LLUVIA], {CESPED: "Tal vez"})


def test_evidencia_con_variable_inexistente(motor: VariableEliminationEngine) -> None:
    """La evidencia tampoco puede nombrar un nodo ausente."""
    with pytest.raises(ValueError, match="Nube"):
        motor.query([LLUVIA], {"Nube": SI})


def test_consulta_y_evidencia_no_pueden_compartir_variable(
    motor: VariableEliminationEngine,
) -> None:
    """Una variable no se consulta y se observa a la vez."""
    with pytest.raises(ValueError, match="Lluvia"):
        motor.query([LLUVIA], {LLUVIA: SI})


def test_orden_de_eliminacion_invalido(motor: VariableEliminationEngine) -> None:
    """El orden tiene que ser exactamente el conjunto de variables ocultas."""
    with pytest.raises(ValueError, match="elimination_order"):
        motor.query([LLUVIA], {CESPED: SI}, [LLUVIA])
    with pytest.raises(ValueError, match="elimination_order"):
        motor.query([LLUVIA], {}, [CESPED, CESPED])


def test_evidencia_de_probabilidad_cero() -> None:
    """P(Rociador = Sí) = 0 deja indefinida la condicional."""
    motor = VariableEliminationEngine(_red_evidencia_imposible())
    with pytest.raises(ValueError, match="probabilidad 0"):
        motor.query([LLUVIA], {ROCIADOR: SI})


def test_red_sin_cpt_no_crea_el_motor() -> None:
    """El constructor exige una CPT en cada nodo."""
    red = BayesianNetwork()
    red.add_node(LLUVIA, [SI, NO])
    red.add_node(ROCIADOR, [SI, NO])
    red.add_node(CESPED, [SI, NO])
    with pytest.raises(ValueError, match="CPT"):
        VariableEliminationEngine(red)


def test_tipos_invalidos(motor: VariableEliminationEngine) -> None:
    """Los argumentos que no respetan el contrato fallan antes de operar."""
    with pytest.raises(TypeError):
        VariableEliminationEngine(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        motor.query(LLUVIA, {})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        motor.query([LLUVIA], [])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="al menos una"):
        motor.query([], {})


# ---------------------------------------------------------------------------
# Orden min-degree por defecto: el grafo de trabajo excluye la evidencia.
# ---------------------------------------------------------------------------


def _orden_anterior(red: BayesianNetwork, ocultas: list[str]) -> list[str]:
    """Reproduce el orden min-degree previo a la corrección, solo para comparar.

    Ese orden dejaba los nodos de evidencia en el grafo (contaban en el grado y
    creaban adyacencias falsas) y al eliminar una variable solo conectaba a los
    vecinos ocultos.

    Args:
        red: Red consultada.
        ocultas: Variables que se eliminan.

    Returns:
        Las variables ocultas en el orden que producía el código anterior.
    """
    grafo = red.graph
    moral = nx.Graph()
    moral.add_nodes_from(grafo.nodes)
    moral.add_edges_from(grafo.edges)
    for hijo in grafo.nodes:
        padres = list(grafo.predecessors(hijo))
        for i, izquierda in enumerate(padres):
            for derecha in padres[i + 1 :]:
                moral.add_edge(izquierda, derecha)
    restantes = set(ocultas)
    orden: list[str] = []
    while restantes:
        nombre = min(restantes, key=lambda nodo: (int(moral.degree(nodo)), nodo))
        orden.append(nombre)
        vecinos = [nodo for nodo in moral.neighbors(nombre) if nodo in restantes]
        for i, izquierda in enumerate(vecinos):
            for derecha in vecinos[i + 1 :]:
                moral.add_edge(izquierda, derecha)
        moral.remove_node(nombre)
        restantes.remove(nombre)
    return orden


def _max_celdas(motor: VariableEliminationEngine, red: BayesianNetwork) -> int:
    """Mayor producto (en celdas) que construyó la última consulta.

    El producto de cada paso tiene como alcance la unión de ``input_scopes``.

    Args:
        motor: Motor que ya terminó una consulta.
        red: Red consultada, para leer el tamaño de cada dominio.

    Returns:
        Número de celdas del factor intermedio más grande.
    """
    tamanos = {n: len(red.graph.nodes[n]["states"]) for n in red.graph.nodes}
    return max(
        math.prod(tamanos[v] for v in set().union(*paso.input_scopes))
        for paso in motor.last_log
    )


def _posterior_por_enumeracion(
    red: BayesianNetwork,
    consulta: list[str],
    evidencia: dict[str, str],
) -> dict[tuple[str, ...], float]:
    """Calcula ``P(consulta | evidencia)`` sumando la conjunta completa.

    Args:
        red: Red con todas sus CPT.
        consulta: Variables consultadas.
        evidencia: Estados observados.

    Returns:
        Probabilidad normalizada de cada combinación de estados de la consulta.
    """
    nombres = list(red.graph.nodes)
    factores = red.factors()
    dominios = [list(red.graph.nodes[n]["states"]) for n in nombres]
    suma: dict[tuple[str, ...], float] = {}
    for combo in itertools.product(*dominios):
        asignacion = dict(zip(nombres, combo, strict=True))
        if any(asignacion[n] != e for n, e in evidencia.items()):
            continue
        p = 1.0
        for factor in factores:
            p *= factor.get_value(asignacion)
        clave = tuple(asignacion[n] for n in consulta)
        suma[clave] = suma.get(clave, 0.0) + p
    total = sum(suma.values())
    return {clave: valor / total for clave, valor in suma.items()}


def _posterior_del_motor(
    motor: VariableEliminationEngine,
    consulta: list[str],
    evidencia: dict[str, str],
    orden: list[str] | None,
) -> dict[tuple[str, ...], float]:
    """Consulta al motor y devuelve la posterior como diccionario.

    Args:
        motor: Motor sobre la red.
        consulta: Variables consultadas.
        evidencia: Estados observados.
        orden: Orden explícito o ``None`` para el heurístico.

    Returns:
        Probabilidad de cada combinación de estados de la consulta.
    """
    factor = motor.query(consulta, evidencia, orden)
    dominios = [factor.domain[n] for n in consulta]
    return {
        combo: factor.get_value(dict(zip(consulta, combo, strict=True)))
        for combo in itertools.product(*dominios)
    }


def _red_regresion_orden() -> BayesianNetwork:
    """Red fija hallada con una búsqueda aleatoria (semilla 80, 6 nodos).

    Aristas: A->B, A->F, B->E, C->D, C->F, D->E. Con la consulta ``A`` y la
    evidencia ``B, E, F`` quedan ocultas C y D. El orden anterior elimina C
    primero y construye un producto sobre {A, C, D}; el nuevo elimina D primero
    porque, sin los nodos de evidencia, D solo tiene a C de vecino.

    Returns:
        Red binaria con CPT fijas.
    """
    red = BayesianNetwork()
    for nombre in "ABCDEF":
        red.add_node(nombre, [SI, NO])
    for padre, hijo in [("A", "B"), ("A", "F"), ("B", "E"), ("C", "D"), ("C", "F"), ("D", "E")]:
        red.add_edge(padre, hijo)
    red.set_cpt("A", [0.3, 0.7])
    red.set_cpt("C", [0.6, 0.4])
    red.set_cpt("B", [[0.8, 0.2], [0.25, 0.75]])
    red.set_cpt("D", [[0.1, 0.9], [0.7, 0.3]])
    # Ejes: A, C, F.
    red.set_cpt("F", [[[0.9, 0.1], [0.4, 0.6]], [[0.5, 0.5], [0.15, 0.85]]])
    # Ejes: B, D, E.
    red.set_cpt("E", [[[0.95, 0.05], [0.3, 0.7]], [[0.6, 0.4], [0.2, 0.8]]])
    return red


def test_regresion_el_orden_nuevo_evita_un_factor_mas_grande() -> None:
    """Con evidencia B, E, F el orden viejo cuesta 8 celdas y el nuevo 4."""
    red = _red_regresion_orden()
    motor = VariableEliminationEngine(red)
    consulta, evidencia = ["A"], {"B": SI, "E": SI, "F": NO}

    assert _orden_anterior(red, ["C", "D"]) == ["C", "D"]
    motor.query(consulta, evidencia)
    assert [paso.variable for paso in motor.last_log] == ["D", "C"]
    nuevo = _max_celdas(motor, red)
    motor.query(consulta, evidencia, _orden_anterior(red, ["C", "D"]))
    viejo = _max_celdas(motor, red)

    assert (viejo, nuevo) == (8, 4)


def test_el_orden_por_defecto_devuelve_solo_las_ocultas() -> None:
    """Sin la evidencia, D (vecino solo de C) sale antes que C, que ve a A y D."""
    red = _red_regresion_orden()
    motor = VariableEliminationEngine(red)
    orden = motor._default_elimination_order(["C", "D"], {"B": SI, "E": SI, "F": NO})
    assert orden == ["D", "C"]


def _red_aleatoria(semilla: int) -> BayesianNetwork:
    """Genera un DAG aleatorio de 4 a 8 nodos con CPT positivas.

    Args:
        semilla: Semilla del generador.

    Returns:
        Red con nodos de dos o tres estados y CPT normalizadas.
    """
    azar = random.Random(semilla)
    cantidad = azar.randint(4, 8)
    nombres = [f"V{i}" for i in range(cantidad)]
    red = BayesianNetwork()
    for nombre in nombres:
        red.add_node(nombre, ["a", "b"] if azar.random() < 0.6 else ["a", "b", "c"])
    for i in range(cantidad):
        for j in range(i + 1, cantidad):
            if azar.random() < 0.3:
                red.add_edge(nombres[i], nombres[j])
    for nombre in nombres:
        padres = list(red.graph.predecessors(nombre))
        forma = [len(red.graph.nodes[p]["states"]) for p in padres]
        forma.append(len(red.graph.nodes[nombre]["states"]))
        tabla = np.random.default_rng(azar.randrange(10**9)).random(forma) + 0.1
        red.set_cpt(nombre, tabla / tabla.sum(axis=-1, keepdims=True))
    return red


@pytest.mark.parametrize("semilla", range(12))
def test_cualquier_orden_valido_da_la_posterior_de_la_conjunta(semilla: int) -> None:
    """El orden por defecto y varios órdenes aleatorios coinciden con la enumeración."""
    red = _red_aleatoria(semilla)
    azar = random.Random(1000 + semilla)
    nombres = list(red.graph.nodes)
    consulta = azar.sample(nombres, azar.randint(1, 2))
    resto = [n for n in nombres if n not in consulta]
    evidencia = {
        n: azar.choice(red.graph.nodes[n]["states"])
        for n in azar.sample(resto, azar.randint(0, min(3, len(resto))))
    }
    ocultas = [n for n in nombres if n not in consulta and n not in evidencia]
    esperado = _posterior_por_enumeracion(red, consulta, evidencia)
    motor = VariableEliminationEngine(red)

    ordenes: list[list[str] | None] = [None]
    for _ in range(5):
        permutado = list(ocultas)
        azar.shuffle(permutado)
        ordenes.append(permutado)
    for orden in ordenes:
        obtenido = _posterior_del_motor(motor, consulta, evidencia, orden)
        assert obtenido.keys() == esperado.keys()
        for clave, valor in esperado.items():
            assert obtenido[clave] == pytest.approx(valor, abs=1e-9)


def test_la_regresion_coincide_con_la_conjunta_en_todos_los_ordenes() -> None:
    """La red fija da la misma posterior con las dos permutaciones y con la heurística."""
    red = _red_regresion_orden()
    motor = VariableEliminationEngine(red)
    evidencia = {"B": SI, "E": SI, "F": NO}
    esperado = _posterior_por_enumeracion(red, ["A"], evidencia)
    for orden in (None, ["C", "D"], ["D", "C"]):
        obtenido = _posterior_del_motor(motor, ["A"], evidencia, orden)
        for clave, valor in esperado.items():
            assert obtenido[clave] == pytest.approx(valor, abs=1e-9)
