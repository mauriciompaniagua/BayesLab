"""Factores discretos para inferencia por eliminación de variables.

Un factor es una tabla de potenciales definida sobre variables aleatorias
discretas. El eje ``i`` de ``values`` corresponde a ``variables[i]``, y el
índice ``k`` de ese eje corresponde al estado ``domain[variables[i]][k]``.
"""

from __future__ import annotations

import numpy as np


class Factor:
    """Tabla multidimensional de potenciales sobre variables discretas.

    Las operaciones devuelven un factor nuevo y no modifican a los operandos.

    Attributes:
        variables: Nombres de las variables, en el orden de los ejes.
        domain: Estados de cada variable, en el orden de los índices del eje.
        values: Potenciales. ``values.shape[i]`` es la cardinalidad de
            ``variables[i]``. Un factor sin variables guarda un escalar de
            forma ``()``.
    """

    variables: list[str]
    domain: dict[str, list[str]]
    values: np.ndarray

    def __init__(
        self,
        variables: list[str],
        domain: dict[str, list[str]],
        values: np.ndarray,
    ) -> None:
        """Crea un factor y valida que la tabla respete los dominios.

        Args:
            variables: Variables del factor, en el orden de los ejes de
                ``values``.
            domain: Estados posibles de cada variable. El orden de cada lista
                es el orden de los índices de su eje.
            values: Tabla de potenciales. Su forma debe ser exactamente la
                tupla de cardinalidades de ``variables``.

        Raises:
            TypeError: Si ``variables``, ``domain`` o ``values`` no tienen el
                tipo esperado.
            ValueError: Si hay variables duplicadas, dominios vacíos o
                repetidos, si ``values`` contiene ``NaN`` o infinitos, o si
                su forma no coincide con las cardinalidades.
        """
        if not isinstance(variables, list) or any(
            not isinstance(variable, str) for variable in variables
        ):
            raise TypeError("variables debe ser una lista de nombres (str).")
        if len(variables) != len(set(variables)):
            raise ValueError("La lista de variables contiene nombres duplicados.")
        if not isinstance(domain, dict):
            raise TypeError("domain debe ser un diccionario de variable a estados.")

        self.variables = list(variables)
        self.domain = {}
        for variable in self.variables:
            if variable not in domain:
                raise ValueError(
                    f"La variable {variable!r} no tiene entrada en domain."
                )
            states = domain[variable]
            if not isinstance(states, list) or any(
                not isinstance(state, str) for state in states
            ):
                raise TypeError(
                    f"El dominio de {variable!r} debe ser una lista de estados (str)."
                )
            if not states:
                raise ValueError(f"El dominio de {variable!r} está vacío.")
            if len(states) != len(set(states)):
                raise ValueError(
                    f"El dominio de {variable!r} tiene estados duplicados."
                )
            self.domain[variable] = list(states)

        self._index: dict[str, int] = {
            variable: axis for axis, variable in enumerate(self.variables)
        }
        self.values = self._as_values(values)
        self._validate_shape()

    @staticmethod
    def _as_values(values: np.ndarray) -> np.ndarray:
        """Convierte la tabla de entrada en un ``ndarray`` ``float64`` propio.

        Args:
            values: Arreglo, o secuencia numérica convertible a arreglo.

        Returns:
            Copia contigua de tipo ``float64`` con entradas finitas.

        Raises:
            TypeError: Si ``values`` no es numérico.
            ValueError: Si alguna entrada es ``NaN`` o infinita.
        """
        try:
            array = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise TypeError("values debe ser un arreglo numérico.") from error
        array = np.array(array, dtype=np.float64, copy=True)
        if not np.all(np.isfinite(array)):
            raise ValueError("values contiene NaN o infinito.")
        return array

    def _validate_shape(self) -> None:
        """Comprueba que cada eje tenga la cardinalidad de su variable.

        Raises:
            ValueError: Si ``values.shape`` no coincide con los dominios.
        """
        expected_shape = tuple(
            len(self.domain[variable]) for variable in self.variables
        )
        if self.values.shape != expected_shape:
            raise ValueError(
                "La forma de values no coincide con las cardinalidades del "
                f"dominio. Se esperaba {expected_shape} y se recibió "
                f"{self.values.shape}."
            )

    def _state_index(self, variable: str, state: str) -> int:
        """Devuelve el índice del estado dentro del eje de ``variable``.

        Args:
            variable: Variable que pertenece a este factor.
            state: Estado observado o consultado.

        Returns:
            Posición de ``state`` en ``domain[variable]``.

        Raises:
            ValueError: Si la variable no está en el factor o el estado no
                pertenece a su dominio.
        """
        if variable not in self._index:
            raise ValueError(f"La variable {variable!r} no pertenece a este factor.")
        try:
            return self.domain[variable].index(state)
        except ValueError as error:
            raise ValueError(
                f"El estado {state!r} no pertenece al dominio de {variable!r}."
            ) from error

    def _aligned_values(self, target: list[str]) -> np.ndarray:
        """Reordena y expande los ejes para broadcasting sobre ``target``.

        Las variables propias se permutan con ``np.transpose`` al orden en que
        aparecen en ``target``. Cada variable ausente se inserta como un eje
        de tamaño 1 con ``np.expand_dims``, de modo que el producto pueda
        alinear celdas por nombre y no por posición cruda.

        Args:
            target: Orden de ejes del factor destino. Debe incluir todas las
                variables de este factor.

        Returns:
            Vista o copia cuya forma es la de ``target``, con tamaño 1 en las
            variables que este factor no contiene.

        Raises:
            ValueError: Si ``target`` no cubre el alcance de este factor.
        """
        target_set = set(target)
        omitted = [variable for variable in self.variables if variable not in target_set]
        if omitted:
            raise ValueError(
                "No se puede alinear el factor: el alcance destino omite "
                f"{omitted}."
            )

        if not self.variables:
            aligned = np.array(self.values, dtype=np.float64, copy=True)
            for _ in target:
                aligned = np.expand_dims(aligned, axis=0)
            return aligned

        order = [variable for variable in target if variable in self._index]
        permutation = tuple(self._index[variable] for variable in order)
        aligned = np.transpose(self.values, permutation)
        for axis, variable in enumerate(target):
            if variable not in self._index:
                aligned = np.expand_dims(aligned, axis=axis)
        return aligned

    def factor_product(self, other: Factor) -> Factor:
        """Multiplica dos factores sobre la unión de sus variables.

        El alcance del resultado conserva el orden de este factor y, a
        continuación, las variables que solo aparecen en ``other``. Las
        celdas se emparejan por variable y estado: si un factor no menciona
        una variable, su tabla se expande con ejes unitarios y NumPy completa
        el producto por broadcasting.

        Args:
            other: Factor por el cual se multiplica.

        Returns:
            Factor no normalizado definido sobre la unión de los alcances.

        Raises:
            TypeError: Si ``other`` no es un ``Factor``.
            ValueError: Si una variable compartida tiene dominios distintos,
                incluido un orden de estados diferente.
        """
        if not isinstance(other, Factor):
            raise TypeError("other debe ser una instancia de Factor.")

        for variable in self.variables:
            if (
                variable in other._index
                and self.domain[variable] != other.domain[variable]
            ):
                raise ValueError(
                    f"La variable {variable!r} tiene dominios distintos: "
                    f"{self.domain[variable]} y {other.domain[variable]}."
                )

        union = list(self.variables)
        result_domain: dict[str, list[str]] = {
            variable: self.domain[variable] for variable in self.variables
        }
        for variable in other.variables:
            if variable not in self._index:
                union.append(variable)
                result_domain[variable] = other.domain[variable]

        product = self._aligned_values(union) * other._aligned_values(union)
        return Factor(union, result_domain, product)

    def factor_marginalize(self, variable: str) -> Factor:
        """Suma una variable y la elimina del alcance.

        Args:
            variable: Variable que se marginaliza.

        Returns:
            Factor sobre las variables restantes, en su orden original. Si
            era la única variable, el resultado es un factor constante de
            forma ``()``.

        Raises:
            ValueError: Si ``variable`` no pertenece a este factor.
        """
        if variable not in self._index:
            raise ValueError(f"La variable {variable!r} no pertenece a este factor.")

        axis = self._index[variable]
        marginalized = np.sum(self.values, axis=axis)
        remaining = [name for name in self.variables if name != variable]
        remaining_domain = {name: self.domain[name] for name in remaining}
        return Factor(remaining, remaining_domain, marginalized)

    def factor_reduce(self, evidence: dict[str, str]) -> Factor:
        """Restringe el factor a los estados observados.

        Cada variable de este factor presente en ``evidence`` se fija
        seleccionando el corte correspondiente de su eje, y sale del alcance.
        Las claves de ``evidence`` que no pertenecen al factor se ignoran, de
        modo que una misma evidencia global pueda aplicarse a varios factores.

        Args:
            evidence: Mapa de variable observada a estado observado.

        Returns:
            Factor sobre las variables no observadas. Si la evidencia fija
            todas las variables, el resultado es un factor constante.

        Raises:
            TypeError: Si ``evidence`` no es un diccionario.
            ValueError: Si algún estado observado no pertenece al dominio de
                su variable.
        """
        if not isinstance(evidence, dict):
            raise TypeError("evidence debe ser un diccionario de variable a estado.")

        indexer: list[slice | int] = []
        remaining: list[str] = []
        for variable in self.variables:
            if variable in evidence:
                indexer.append(self._state_index(variable, evidence[variable]))
            else:
                indexer.append(slice(None))
                remaining.append(variable)

        reduced = self.values[tuple(indexer)]
        remaining_domain = {variable: self.domain[variable] for variable in remaining}
        return Factor(remaining, remaining_domain, reduced)

    def normalize(self) -> Factor:
        """Escala la tabla para que sus celdas sumen 1.

        Returns:
            Copia del factor cuyas entradas suman ``1.0``.

        Raises:
            ValueError: Si la suma no es finita o no es estrictamente positiva,
                para no dividir por cero ni propagar ``NaN``.
        """
        total = float(np.sum(self.values))
        if not np.isfinite(total) or total <= 0.0:
            raise ValueError(
                "No se puede normalizar el factor: la suma de sus valores no es positiva y finita."
            )
        return Factor(list(self.variables), self.domain, self.values / total)

    def get_value(self, assignment: dict[str, str]) -> float:
        """Devuelve el potencial de una asignación completa de estados.

        Args:
            assignment: Estado de cada variable del factor. Las claves que no
                pertenecen al factor se ignoran.

        Returns:
            Valor almacenado en la celda de esa asignación.

        Raises:
            TypeError: Si ``assignment`` no es un diccionario.
            ValueError: Si falta una variable del factor o algún estado no
                pertenece a su dominio.
        """
        if not isinstance(assignment, dict):
            raise TypeError("assignment debe ser un diccionario de variable a estado.")

        indices: list[int] = []
        for variable in self.variables:
            if variable not in assignment:
                raise ValueError(f"Falta la asignación del estado de {variable!r}.")
            indices.append(self._state_index(variable, assignment[variable]))
        return float(self.values[tuple(indices)])

    def __repr__(self) -> str:
        """Devuelve una representación compacta del alcance y la forma."""
        return f"Factor(variables={self.variables!r}, shape={self.values.shape})"


def _print_factor(title: str, factor: Factor) -> None:
    """Imprime el alcance, la forma y la tabla de un factor.

    Args:
        title: Encabezado de la sección.
        factor: Factor que se muestra.
    """
    print(f"=== {title} ===")
    print(f"variables: {factor.variables}")
    print(f"domain: {factor.domain}")
    print(f"shape: {factor.values.shape}")
    print(factor.values)
    print()


if __name__ == "__main__":
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    np.set_printoptions(precision=4, suppress=True)

    # φ1(Lluvia, Rociador). Eje 0 = Lluvia, eje 1 = Rociador.
    # Orden de estados en cada eje: ["Sí", "No"].
    phi_lluvia_rociador = Factor(
        ["Lluvia", "Rociador"],
        {"Lluvia": ["Sí", "No"], "Rociador": ["Sí", "No"]},
        np.array(
            [
                [0.2, 0.8],
                [0.1, 0.9],
            ],
            dtype=np.float64,
        ),
    )
    # φ2 declara Cesped antes que Rociador a propósito. El producto tiene que
    # transponer ese eje; si solo concatena formas, las celdas no coinciden.
    # φ2(Cesped=Sí, Rociador=Sí) = 0.9, φ2(Cesped=Sí, Rociador=No) = 0.2,
    # φ2(Cesped=No, Rociador=Sí) = 0.1, φ2(Cesped=No, Rociador=No) = 0.8.
    phi_cesped_rociador = Factor(
        ["Cesped", "Rociador"],
        {"Cesped": ["Sí", "No"], "Rociador": ["Sí", "No"]},
        np.array(
            [
                [0.9, 0.2],
                [0.1, 0.8],
            ],
            dtype=np.float64,
        ),
    )

    product = phi_lluvia_rociador.factor_product(phi_cesped_rociador)
    expected_product = np.array(
        [
            [[0.18, 0.02], [0.16, 0.64]],
            [[0.09, 0.01], [0.18, 0.72]],
        ],
        dtype=np.float64,
    )
    # Ejes del producto: 0 = Lluvia, 1 = Rociador, 2 = Cesped.
    # Celda (Sí, No, Sí) = φ1(Sí, No) * φ2(Sí, No) = 0.8 * 0.2 = 0.16.
    np.testing.assert_allclose(product.values, expected_product)
    assert product.variables == ["Lluvia", "Rociador", "Cesped"]

    marginalized = product.factor_marginalize("Rociador")
    expected_marginal = np.array(
        [
            [0.34, 0.66],
            [0.27, 0.73],
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(marginalized.values, expected_marginal)
    assert marginalized.variables == ["Lluvia", "Cesped"]

    observed = marginalized.factor_reduce({"Lluvia": "Sí"})
    np.testing.assert_allclose(observed.values, np.array([0.34, 0.66]))
    assert observed.variables == ["Cesped"]

    point = product.get_value(
        {"Lluvia": "Sí", "Rociador": "No", "Cesped": "Sí"}
    )
    assert np.isclose(point, 0.16)

    normalized = marginalized.normalize()
    np.testing.assert_allclose(np.sum(normalized.values), 1.0)
    np.testing.assert_allclose(normalized.get_value({"Lluvia": "Sí", "Cesped": "Sí"}), 0.17)

    _print_factor("φ1(Lluvia, Rociador)", phi_lluvia_rociador)
    _print_factor("φ2(Cesped, Rociador)", phi_cesped_rociador)
    _print_factor("Producto φ1 × φ2 sobre [Lluvia, Rociador, Cesped]", product)
    print(
        "Celda Lluvia=Sí, Rociador=No, Cesped=Sí: "
        f"{point:.2f}  (cálculo manual 0.8 × 0.2 = 0.16)"
    )
    print()
    _print_factor("Marginal al sumar Rociador", marginalized)
    print("Suma manual sobre Rociador, ejes restantes [Lluvia, Cesped]:")
    print("  Sí, Sí: 0.18 + 0.16 = 0.34")
    print("  Sí, No: 0.02 + 0.64 = 0.66")
    print("  No, Sí: 0.09 + 0.18 = 0.27")
    print("  No, No: 0.01 + 0.72 = 0.73")
    print()
    _print_factor("Reducción con evidencia Lluvia=Sí", observed)
    _print_factor("Marginal normalizado", normalized)
    print("Los ejes coinciden con el cálculo manual.")
