"""Inferencia exacta por eliminación de variables.

El motor lee las CPT de una :class:`~src.core.bayesian_net.BayesianNetwork`,
las reduce con la evidencia y suma las variables que no se consultan. El
factor devuelto es la distribución normalizada ``P(consulta | evidencia)``.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, overload

import networkx as nx
import numpy as np

# El paquete se importa como ``src.core`` con la raíz del proyecto en sys.path.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PROJECT_ROOT_STR = str(_PROJECT_ROOT)
if _PROJECT_ROOT_STR not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT_STR)

from src.core.bayesian_net import BayesianNetwork
from src.core.factor import Factor


@dataclass(frozen=True, slots=True)
class EliminationStep:
    """Un paso en el que una variable sale de los factores activos.

    Attributes:
        variable: Variable que se marginalizó.
        input_scopes: Alcance de cada factor que entró al producto, en el
            orden de la multiplicación.
        output: Factor que reemplaza a ese producto, ya sin ``variable``.
    """

    variable: str
    input_scopes: tuple[tuple[str, ...], ...]
    output: Factor


class VariableEliminationEngine:
    """Calcula distribuciones condicionales exactas sobre una red discreta.

    Si no se indica un orden, las variables ocultas se eliminan con
    min-degree greedy sobre el grafo moral sin los nodos de evidencia: en
    cada paso sale el de menor grado actual, se conectan todos sus vecinos
    entre sí y se quita el nodo. A igual grado, el desempate es el nombre.

    Attributes:
        bayes_net: Red sobre la que se consulta.
        last_log: Pasos de la última consulta terminada. Queda vacío si la
            consulta falla.
    """

    bayes_net: BayesianNetwork
    last_log: list[EliminationStep]

    def __init__(self, bayes_net: BayesianNetwork) -> None:
        """Prepara el motor con una red que ya tiene todas sus CPT.

        Args:
            bayes_net: Red bayesiana acíclica y con una CPT por nodo.

        Raises:
            TypeError: Si ``bayes_net`` no es una ``BayesianNetwork``.
            ValueError: Si el grafo tiene un ciclo o falta alguna CPT.
        """
        if not isinstance(bayes_net, BayesianNetwork):
            raise TypeError("bayes_net debe ser una BayesianNetwork.")
        self.bayes_net = bayes_net
        self.last_log = []
        self._require_ready_network()

    @overload
    def query(
        self,
        query_variables: list[str],
        evidence: dict[str, str],
        elimination_order: list[str] | None = None,
        *,
        return_log: Literal[False] = False,
    ) -> Factor: ...

    @overload
    def query(
        self,
        query_variables: list[str],
        evidence: dict[str, str],
        elimination_order: list[str] | None = None,
        *,
        return_log: Literal[True],
    ) -> tuple[Factor, list[EliminationStep]]: ...

    def query(
        self,
        query_variables: list[str],
        evidence: dict[str, str],
        elimination_order: list[str] | None = None,
        *,
        return_log: bool = False,
    ) -> Factor | tuple[Factor, list[EliminationStep]]:
        """Calcula ``P(query_variables | evidence)`` por eliminación de variables.

        El procedimiento es el siguiente:

        1. Copia las CPT de la red.
        2. Reduce cada factor con la evidencia.
        3. Elimina las variables que no están en la consulta ni en la evidencia.
        4. Si no hay un orden, usa min-degree greedy con fill-ins sobre el
           grafo moral sin los nodos de evidencia.
        5. Para cada variable oculta, multiplica los factores que la contienen
           y la marginaliza. Ese factor reemplaza a los que entraron al producto.
        6. Multiplica todos los factores que quedan, incluidos los constantes:
           un escalar guarda el peso de la evidencia.
        7. Normaliza el producto. Los ejes del resultado siguen el orden de
           ``query_variables``.

        Args:
            query_variables: Variables de la distribución pedida, en el orden
                de los ejes del factor resultante.
            evidence: Estados observados. Un diccionario vacío no condiciona.
            elimination_order: Permutación de las variables ocultas. ``None``
                pide el orden heurístico.
            return_log: Si es verdadero, el resultado incluye los pasos de
                eliminación además del factor.

        Returns:
            Factor normalizado sobre ``query_variables``. Con ``return_log``,
            una pareja ``(factor, pasos)``.

        Raises:
            TypeError: Si los argumentos no tienen el tipo esperado.
            ValueError: Si la consulta, la evidencia o el orden no son válidos
                en esta red, o si la evidencia tiene probabilidad 0.
        """
        self.last_log = []
        self._require_ready_network()
        hidden = self._hidden_variables(query_variables, evidence)
        order = (
            self._default_elimination_order(hidden, evidence)
            if elimination_order is None
            else elimination_order
        )
        self._validate_elimination_order(order, hidden)

        factors = [
            factor.factor_reduce(evidence) for factor in self.bayes_net.factors()
        ]
        log: list[EliminationStep] = []
        for variable in order:
            factors, step = self._eliminate_variable(factors, variable)
            log.append(step)

        posterior = self._posterior(factors, query_variables)
        self.last_log = log
        if return_log:
            return posterior, list(log)
        return posterior

    def _require_ready_network(self) -> None:
        """Exige un DAG en el que cada nodo tenga CPT.

        Raises:
            ValueError: Si el grafo tiene un ciclo o falta alguna CPT.
        """
        if not nx.is_directed_acyclic_graph(self.bayes_net.graph):
            raise ValueError("La red debe ser un grafo dirigido acíclico.")
        self.bayes_net.factors()

    def _hidden_variables(
        self,
        query_variables: list[str],
        evidence: dict[str, str],
    ) -> list[str]:
        """Calcula las variables que hay que sumar.

        Args:
            query_variables: Variables que deben permanecer.
            evidence: Variables observadas, que también se conservan fuera
                del conjunto a eliminar porque ya fueron reducidas.

        Returns:
            Variables de la red que no están en la consulta ni en la evidencia,
            en el orden de registro de los nodos.

        Raises:
            TypeError: Si la consulta o la evidencia no tienen el tipo esperado.
            ValueError: Si falta una variable, un estado no existe, hay
                nombres repetidos o una variable está en ambos papeles.
        """
        if not isinstance(query_variables, list) or any(
            not isinstance(name, str) for name in query_variables
        ):
            raise TypeError("query_variables debe ser una lista de nombres.")
        if not query_variables:
            raise ValueError("La consulta debe incluir al menos una variable.")
        if len(query_variables) != len(set(query_variables)):
            raise ValueError("Las variables de consulta no pueden repetirse.")
        if not isinstance(evidence, dict) or any(
            not isinstance(name, str) or not isinstance(state, str)
            for name, state in evidence.items()
        ):
            raise TypeError("evidence debe ser un diccionario de variable a estado.")

        nodes = list(self.bayes_net.graph.nodes)
        node_set = set(nodes)
        missing_query = [name for name in query_variables if name not in node_set]
        if missing_query:
            formatted = ", ".join(repr(name) for name in missing_query)
            raise ValueError(
                f"La consulta menciona variables que no pertenecen a la red: {formatted}."
            )

        for name, state in evidence.items():
            if name not in node_set:
                raise ValueError(
                    f"La variable de evidencia {name!r} no pertenece a la red."
                )
            states = list(self.bayes_net.graph.nodes[name]["states"])
            if state not in states:
                raise ValueError(
                    f"El estado {state!r} no pertenece al dominio de {name!r}."
                )

        overlap = [name for name in query_variables if name in evidence]
        if overlap:
            formatted = ", ".join(repr(name) for name in overlap)
            raise ValueError(
                f"Estas variables están en la consulta y en la evidencia: {formatted}."
            )

        kept = set(query_variables) | set(evidence)
        return [name for name in nodes if name not in kept]

    def _default_elimination_order(
        self,
        hidden: list[str],
        evidence: dict[str, str],
    ) -> list[str]:
        """Ordena las variables ocultas con min-degree greedy y fill-ins.

        El grafo de trabajo tiene como nodos todas las variables que no son
        evidencia (consulta y ocultas, también las que queden aisladas). Sus
        aristas salen del alcance de cada CPT sin las variables de evidencia:
        es el grafo moral sin los nodos de evidencia. En cada paso se elige la
        variable oculta de menor grado actual; a igual grado, el desempate es
        el nombre. Al elegirla se conectan entre sí todos sus vecinos, ocultos
        o de consulta, y se quita el nodo.

        Args:
            hidden: Variables que se van a eliminar.
            evidence: Variables observadas; no forman parte del grafo.

        Returns:
            Las variables de ``hidden``, en el orden greedy de eliminación.
        """
        working = nx.Graph()
        working.add_nodes_from(
            name for name in self.bayes_net.graph.nodes if name not in evidence
        )
        for factor in self.bayes_net.factors():
            scope = [name for name in factor.variables if name not in evidence]
            for index, left in enumerate(scope):
                for right in scope[index + 1 :]:
                    working.add_edge(left, right)

        remaining = set(hidden)
        order: list[str] = []
        while remaining:
            name = min(remaining, key=lambda node: (int(working.degree(node)), node))
            order.append(name)
            neighbors = list(working.neighbors(name))
            for index, left in enumerate(neighbors):
                for right in neighbors[index + 1 :]:
                    working.add_edge(left, right)
            working.remove_node(name)
            remaining.remove(name)
        return order

    def _validate_elimination_order(self, order: list[str], hidden: list[str]) -> None:
        """Comprueba que el orden sea una permutación de las variables ocultas.

        Args:
            order: Orden recibido o calculado.
            hidden: Variables que realmente hay que eliminar.

        Raises:
            TypeError: Si ``order`` no es una lista de nombres.
            ValueError: Si sobra, falta o se repite alguna variable.
        """
        if not isinstance(order, list) or any(not isinstance(name, str) for name in order):
            raise TypeError("elimination_order debe ser una lista de nombres.")
        if len(order) != len(set(order)) or set(order) != set(hidden):
            expected = ", ".join(repr(name) for name in sorted(hidden))
            raise ValueError(
                "elimination_order debe contener exactamente las variables a "
                f"eliminar ({expected}), sin repetir ninguna."
            )

    def _eliminate_variable(
        self,
        factors: list[Factor],
        variable: str,
    ) -> tuple[list[Factor], EliminationStep]:
        """Multiplica los factores que contienen ``variable`` y la suma.

        Args:
            factors: Factores activos.
            variable: Variable oculta de este paso.

        Returns:
            La lista activa actualizada y el registro del paso.

        Raises:
            ValueError: Si ningún factor contiene la variable.
        """
        selected = [factor for factor in factors if variable in factor.variables]
        if not selected:
            raise ValueError(f"Ningún factor activo contiene la variable {variable!r}.")
        marginalized = _multiply(selected).factor_marginalize(variable)
        remaining = [factor for factor in factors if variable not in factor.variables]
        remaining.append(marginalized)
        step = EliminationStep(
            variable=variable,
            input_scopes=tuple(tuple(factor.variables) for factor in selected),
            output=marginalized,
        )
        return remaining, step

    def _posterior(self, factors: list[Factor], query_variables: list[str]) -> Factor:
        """Multiplica lo que queda y lo normaliza en el orden de la consulta.

        Args:
            factors: Factores después de eliminar las variables ocultas.
            query_variables: Ejes que debe tener la distribución.

        Returns:
            Distribución condicional normalizada.

        Raises:
            ValueError: Si el producto no cubre la consulta o la evidencia
                tiene probabilidad 0.
        """
        ordered = _with_variable_order(_multiply(factors), query_variables)
        try:
            return ordered.normalize()
        except ValueError as error:
            raise ValueError(
                "La evidencia tiene probabilidad 0, así que la distribución "
                "condicional no está definida."
            ) from error


def _multiply(factors: list[Factor]) -> Factor:
    """Multiplica una lista no vacía de factores de izquierda a derecha.

    Args:
        factors: Factores activos, en el orden en que se combinan.

    Returns:
        Producto acumulado.

    Raises:
        ValueError: Si no hay factores.
    """
    if not factors:
        raise ValueError("No hay factores que multiplicar.")
    product = factors[0]
    for factor in factors[1:]:
        product = product.factor_product(factor)
    return product


def _with_variable_order(factor: Factor, variables: list[str]) -> Factor:
    """Reordena los ejes de ``factor`` para que coincidan con ``variables``.

    Args:
        factor: Factor cuyo alcance debe ser exactamente ``variables``.
        variables: Orden de ejes pedido por la consulta.

    Returns:
        Factor con ese orden de variables.

    Raises:
        ValueError: Si el alcance del factor no es el de la consulta.
    """
    if factor.variables == variables:
        return factor
    missing = [name for name in variables if name not in factor.variables]
    unexpected = [name for name in factor.variables if name not in variables]
    if missing or unexpected:
        raise ValueError(
            "El factor resultante no cubre exactamente la consulta. "
            f"Resultado: {factor.variables}. Consulta: {variables}."
        )
    permutation = tuple(factor.variables.index(name) for name in variables)
    reordered = np.transpose(factor.values, permutation)
    domain = {name: list(factor.domain[name]) for name in variables}
    return Factor(list(variables), domain, reordered)
