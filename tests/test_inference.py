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
