"""Red bayesiana discreta: DAG, estados, CPT y persistencia JSON.

Las tablas de probabilidad condicional se guardan como objetos
:class:`src.core.factor.Factor`. El último eje de cada CPT es el nodo
condicionado; los ejes anteriores son sus padres, en el orden en que se
agregaron las aristas.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

# El paquete se importa como ``src.core`` con la raíz del proyecto en sys.path.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PROJECT_ROOT_STR = str(_PROJECT_ROOT)
if _PROJECT_ROOT_STR not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT_STR)

from src.core.factor import Factor


class CycleError(ValueError):
    """La dependencia que se intentó agregar cerraría un ciclo en el DAG."""


class BayesianNetwork:
    """Red bayesiana sobre variables discretas.

    El grafo es un DAG: cada arista sale del padre y entra al hijo. La red se
    arma nodo a nodo. ``add_node`` impide superar 10 nodos. Guardar la red o
    reconstruirla desde un diccionario exige entre 3 y 10 nodos, inclusive.

    Attributes:
        graph: Grafo dirigido de dependencias.
        MIN_NODES: Cantidad mínima de nodos de una red persistida.
        MAX_NODES: Cantidad máxima de nodos.
    """

    MIN_NODES: int = 3
    MAX_NODES: int = 10
    _SUM_TOLERANCE: float = 1e-5

    graph: nx.DiGraph

    def __init__(self) -> None:
        """Crea una red vacía lista para registrar nodos y dependencias."""
        self.graph = nx.DiGraph()
        self._cpts: dict[str, Factor] = {}

    def add_node(
        self,
        name: str,
        states: list[str],
        position: dict[str, float] | None = None,
    ) -> None:
        """Registra un nodo con sus estados y, si se indica, su posición.

        Args:
            name: Identificador único del nodo.
            states: Estados posibles, en el orden de los índices de su eje.
            position: Coordenadas visuales ``{"x": float, "y": float}``.

        Raises:
            TypeError: Si el nombre, los estados o la posición no tienen el
                tipo esperado.
            ValueError: Si el nombre está repetido, los estados no son
                válidos o la red ya tiene 10 nodos.
        """
        node_name = self._normalize_name(name, "El nombre del nodo")
        node_states = self._normalize_states(states)
        node_position = self._normalize_position(position)
        if node_name in self.graph:
            raise ValueError(f"El nodo {node_name!r} ya existe.")
        if self.graph.number_of_nodes() >= self.MAX_NODES:
            raise ValueError(
                f"No se puede agregar {node_name!r}: la red debe tener entre "
                f"{self.MIN_NODES} y {self.MAX_NODES} nodos y ya contiene "
                f"{self.MAX_NODES}."
            )
        self.graph.add_node(
            node_name,
            states=node_states,
            position=node_position,
        )

    def add_edge(self, parent: str, child: str) -> None:
        """Agrega la dependencia ``parent -> child`` si el grafo sigue acíclico.

        Si el hijo ya tenía CPT, esa tabla correspondía a otros padres y se
        retira. Hay que volver a llamar :meth:`set_cpt` con la forma nueva.
        Una arista rechazada no modifica el grafo ni las CPT.

        Args:
            parent: Nodo condicionante.
            child: Nodo condicionado.

        Raises:
            TypeError: Si algún nombre no es texto.
            ValueError: Si falta un nodo o la arista ya existe.
            CycleError: Si la arista cierra un ciclo, incluido un autoenlace.
        """
        parent_name = self._normalize_name(parent, "El padre")
        child_name = self._normalize_name(child, "El hijo")
        if parent_name not in self.graph or child_name not in self.graph:
            raise ValueError(
                f"No se puede conectar {parent_name!r} -> {child_name!r}: "
                "ambos nodos deben existir."
            )
        if parent_name == child_name:
            raise CycleError(
                f"La dependencia {parent_name!r} -> {child_name!r} es un ciclo."
            )
        if self.graph.has_edge(parent_name, child_name):
            raise ValueError(
                f"La dependencia {parent_name!r} -> {child_name!r} ya existe."
            )

        self.graph.add_edge(parent_name, child_name)
        if not nx.is_directed_acyclic_graph(self.graph):
            self.graph.remove_edge(parent_name, child_name)
            raise CycleError(
                f"La dependencia {parent_name!r} -> {child_name!r} cierra un ciclo. "
                "La red debe permanecer como un grafo dirigido acíclico."
            )
        self._cpts.pop(child_name, None)

    def set_cpt(self, node: str, cpt_values: list[float] | np.ndarray) -> None:
        """Asigna la CPT del nodo como un :class:`Factor`.

        El orden de ejes es ``[*padres, nodo]``. Los padres aparecen en el
        orden en que se agregaron sus aristas. Una lista plana se interpreta
        en orden C de esa forma, con el estado del nodo como índice más
        rápido. Para cada combinación de padres, las probabilidades del nodo
        deben sumar ``1.0`` con tolerancia absoluta ``1e-5``. El ruido
        negativo dentro de esa tolerancia se recorta a 0 y cada fila se
        proyecta al símplice, de modo que la tabla guardada suma ``1.0``.

        Args:
            node: Nodo dueño de la tabla.
            cpt_values: Tabla completa, como arreglo con la forma de los
                dominios o como lista plana.

        Raises:
            TypeError: Si el nodo no es texto o los valores no son numéricos.
            ValueError: Si el nodo no existe, la forma no coincide con los
                dominios, hay valores no finitos o negativos, o alguna
                combinación de padres no suma 1.
        """
        node_name = self._normalize_name(node, "El nodo")
        self._require_node(node_name)
        if not isinstance(cpt_values, (list, np.ndarray)):
            raise TypeError("cpt_values debe ser una lista de números o un ndarray.")

        parents = self._parents(node_name)
        variables = parents + [node_name]
        domain = {variable: list(self._states(variable)) for variable in variables}
        expected_shape = tuple(len(domain[variable]) for variable in variables)
        array = self._as_cpt_array(cpt_values, expected_shape)
        array = self._validate_conditional(node_name, parents, array)
        self._cpts[node_name] = Factor(variables, domain, array)

    def factors(self) -> list[Factor]:
        """Devuelve una copia de cada CPT, en el orden de registro de los nodos.

        Returns:
            Factores independientes de las tablas guardadas en la red.

        Raises:
            ValueError: Si algún nodo todavía no tiene CPT.
        """
        missing = [name for name in self.graph.nodes if name not in self._cpts]
        if missing:
            formatted = ", ".join(repr(name) for name in missing)
            raise ValueError(f"Faltan las CPT de: {formatted}.")
        return [
            Factor(
                list(self._cpts[name].variables),
                self._cpts[name].domain,
                self._cpts[name].values,
            )
            for name in self.graph.nodes
        ]

    def to_dict(self) -> dict[str, Any]:
        """Serializa nodos, posiciones, aristas y CPT.

        Cada CPT guarda ``variables`` en el orden de sus ejes y ``values``
        como lista plana en orden C. ``cpt`` es ``None`` si el nodo todavía
        no tiene tabla.

        Returns:
            Diccionario JSON-compatible.
        """
        nodes: list[dict[str, Any]] = []
        for name in self.graph.nodes:
            attributes = self.graph.nodes[name]
            position = attributes["position"]
            nodes.append(
                {
                    "name": name,
                    "states": list(attributes["states"]),
                    "position": None if position is None else dict(position),
                    "cpt": self._cpt_record(name),
                }
            )
        # Agrupadas por hijo y en el orden de sus padres: ``graph.edges`` las
        # ordena por nodo origen y al recargar cambiaría el orden de los ejes
        # de las CPT.
        edges = [
            {"parent": parent, "child": child}
            for child in self.graph.nodes
            for parent in self.graph.predecessors(child)
        ]
        return {"nodes": nodes, "edges": edges}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BayesianNetwork:
        """Reconstruye una red y vuelve a aplicar las validaciones.

        Args:
            data: Estructura producida por :meth:`to_dict`.

        Returns:
            Red con los mismos nodos, aristas, posiciones y CPT.

        Raises:
            TypeError: Si ``data`` o alguno de sus registros no tiene el tipo
                esperado.
            ValueError: Si el número de nodos está fuera de rango, falta
                información o alguna CPT no es válida.
            CycleError: Si una arista recuperada cierra un ciclo.
        """
        if not isinstance(data, dict):
            raise TypeError("data debe ser un diccionario.")
        if "nodes" not in data or "edges" not in data:
            raise ValueError("El diccionario debe incluir 'nodes' y 'edges'.")
        unknown = sorted(str(key) for key in set(data) - {"nodes", "edges", "cpts"})
        if unknown:
            raise ValueError(
                "El diccionario contiene claves desconocidas: "
                + ", ".join(repr(key) for key in unknown)
                + ". Las permitidas son 'nodes', 'edges' y 'cpts'."
            )
        node_entries = data["nodes"]
        edge_entries = data["edges"]
        if not isinstance(node_entries, list) or not isinstance(edge_entries, list):
            raise TypeError("'nodes' y 'edges' deben ser listas.")
        cls._require_node_count(len(node_entries))

        parsed_nodes = [
            cls._read_node(entry, index) for index, entry in enumerate(node_entries)
        ]
        parsed_edges = [
            cls._read_edge(entry, index) for index, entry in enumerate(edge_entries)
        ]

        external = (
            cls._read_cpt_list(data["cpts"], parsed_nodes) if "cpts" in data else None
        )

        network = cls()
        for name, states, position, _cpt in parsed_nodes:
            network.add_node(name, states, position)
        for parent, child in parsed_edges:
            network.add_edge(parent, child)
        for name, _states, _position, cpt in parsed_nodes:
            if external is not None and name in external:
                if cpt is not None:
                    raise ValueError(
                        f"La CPT de {name!r} aparece en el nodo y en 'cpts'."
                    )
                cpt = external[name]
                if cpt["variables"] is None:
                    cpt = {**cpt, "variables": network._parents(name) + [name]}
            if cpt is not None:
                network._restore_cpt(name, cpt)
        if not nx.is_directed_acyclic_graph(network.graph):
            raise ValueError("La red recuperada no es un DAG.")
        return network

    def save_json(self, filepath: str) -> None:
        """Guarda la red en JSON.

        La red debe tener entre 3 y 10 nodos. El archivo se escribe en UTF-8.

        Args:
            filepath: Ruta del archivo de destino.

        Raises:
            TypeError: Si ``filepath`` no es texto.
            ValueError: Si la red tiene menos de 3 nodos o más de 10.
            OSError: Si el archivo no puede escribirse.
        """
        if not isinstance(filepath, str):
            raise TypeError("filepath debe ser una ruta de texto.")
        self._require_node_count(self.graph.number_of_nodes())
        with open(filepath, "w", encoding="utf-8") as file:
            json.dump(self.to_dict(), file, ensure_ascii=False, indent=2)
            file.write("\n")

    @classmethod
    def load_json(cls, filepath: str) -> BayesianNetwork:
        """Carga una red desde JSON y valida su integridad.

        Args:
            filepath: Ruta de un archivo producido por :meth:`save_json`.

        Returns:
            Red reconstruida. Sus CPT vuelven a pasar la validación de
            probabilidad y su grafo vuelve a comprobarse como DAG.

        Raises:
            TypeError: Si ``filepath`` no es texto.
            ValueError: Si el JSON es ilegible o la red no cumple las
                restricciones de tamaño, aciclicidad o probabilidad.
            CycleError: Si alguna arista del archivo cierra un ciclo.
            OSError: Si el archivo no puede leerse.
        """
        if not isinstance(filepath, str):
            raise TypeError("filepath debe ser una ruta de texto.")
        with open(filepath, encoding="utf-8") as file:
            try:
                data = json.load(file)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"El archivo {filepath!r} no contiene JSON válido."
                ) from error
        return cls.from_dict(data)

    def _cpt_record(self, name: str) -> dict[str, Any] | None:
        """Convierte la CPT de ``name`` en un registro JSON.

        Args:
            name: Nodo consultado.

        Returns:
            ``None`` si no hay CPT. En caso contrario, las variables y la
            lista plana de valores.
        """
        factor = self._cpts.get(name)
        if factor is None:
            return None
        return {
            "variables": list(factor.variables),
            "values": factor.values.reshape(-1).tolist(),
        }

    def _restore_cpt(self, name: str, cpt: dict[str, Any]) -> None:
        """Vuelve a instalar una CPT ya leída del diccionario serializado.

        Si ``variables`` es una permutación de los ejes esperados
        ``[*padres, nodo]`` (con el nodo al final), la tabla se transpone al
        orden de padres de la red: el significado de cada celda no cambia.

        Args:
            name: Nodo dueño de la tabla.
            cpt: Registro con ``variables`` y ``values``.

        Raises:
            ValueError: Si las variables guardadas no son los padres actuales
                del nodo, o la forma de la tabla no coincide con ellas.
        """
        expected = self._parents(name) + [name]
        declared = list(cpt["variables"])
        values = cpt["values"]
        if declared != expected:
            if (
                len(declared) != len(set(declared))
                or declared[-1:] != [name]
                or set(declared) != set(expected)
            ):
                raise ValueError(
                    f"La CPT de {name!r} está definida sobre {declared}, "
                    f"pero la estructura de padres exige {expected}."
                )
            shape = tuple(len(self._states(variable)) for variable in declared)
            try:
                array = np.asarray(values, dtype=np.float64)
            except (TypeError, ValueError) as error:
                raise TypeError("cpt_values debe contener números.") from error
            if array.shape != shape:
                if array.ndim == 1 and array.size == math.prod(shape):
                    array = array.reshape(shape)
                else:
                    raise ValueError(
                        f"La forma de la CPT de {name!r} no coincide con sus "
                        f"variables {declared}. Se esperaba {shape} y se "
                        f"recibió {array.shape}."
                    )
            values = np.transpose(array, [declared.index(v) for v in expected])
        self.set_cpt(name, values)

    def _parents(self, node: str) -> list[str]:
        """Devuelve los padres de ``node`` en el orden de inserción de aristas.

        Args:
            node: Nodo hijo.

        Returns:
            Nombres de los padres.
        """
        return list(self.graph.predecessors(node))

    def _states(self, node: str) -> list[str]:
        """Devuelve los estados almacenados de ``node``.

        Args:
            node: Nodo consultado.

        Returns:
            Copia de la lista de estados.
        """
        return list(self.graph.nodes[node]["states"])

    def _require_node(self, name: str) -> None:
        """Comprueba que ``name`` pertenezca a la red.

        Args:
            name: Nodo buscado.

        Raises:
            ValueError: Si el nodo no está registrado.
        """
        if name not in self.graph:
            raise ValueError(f"El nodo {name!r} no pertenece a la red.")

    @classmethod
    def _require_node_count(cls, count: int) -> None:
        """Exige que ``count`` esté entre 3 y 10 nodos.

        Args:
            count: Número de nodos a comprobar.

        Raises:
            ValueError: Si el tamaño queda fuera del rango permitido.
        """
        if count < cls.MIN_NODES or count > cls.MAX_NODES:
            raise ValueError(
                f"La red debe contener entre {cls.MIN_NODES} y {cls.MAX_NODES} "
                f"nodos (inclusive); se recibieron {count}."
            )

    @staticmethod
    def _as_cpt_array(
        cpt_values: list[float] | np.ndarray,
        expected_shape: tuple[int, ...],
    ) -> np.ndarray:
        """Normaliza la CPT a un arreglo ``float64`` con ``expected_shape``.

        Args:
            cpt_values: Arreglo o lista plana de probabilidades.
            expected_shape: Cardinalidades ``(*padres, nodo)``.

        Returns:
            Arreglo con la forma esperada.

        Raises:
            TypeError: Si los valores no son numéricos.
            ValueError: Si la forma y el número de celdas no coinciden.
        """
        try:
            array = np.asarray(cpt_values, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise TypeError("cpt_values debe contener números.") from error
        if array.shape == expected_shape:
            return array
        flat_size = math.prod(expected_shape)
        if array.ndim == 1 and array.size == flat_size:
            return array.reshape(expected_shape)
        raise ValueError(
            "La forma de la CPT no coincide con los estados del nodo y de sus "
            f"padres. Se esperaba {expected_shape} y se recibió {array.shape}."
        )

    def _validate_conditional(
        self,
        node: str,
        parents: list[str],
        array: np.ndarray,
    ) -> np.ndarray:
        """Comprueba que cada fila de padres sea una distribución y la proyecta.

        Tras rechazar no finitos y negativos fuera de ``_SUM_TOLERANCE``,
        recorta el ruido negativo residual, exige que cada combinación de
        padres sume ``1.0`` dentro de esa tolerancia y renormaliza la fila
        para que la suma sea exactamente ``1.0``.

        Args:
            node: Variable condicionada, situada en el último eje.
            parents: Padres usados en el mensaje de error.
            array: CPT candidata.

        Returns:
            Copia de ``array`` en el símplice: no negativa y con suma ``1.0``
            en cada combinación de padres.

        Raises:
            ValueError: Si hay valores no finitos, negativos, o alguna
                combinación de padres no suma 1 dentro de la tolerancia.
        """
        if not np.all(np.isfinite(array)):
            raise ValueError(f"La CPT de {node!r} contiene valores no finitos.")
        if np.any(array < -self._SUM_TOLERANCE):
            raise ValueError(f"La CPT de {node!r} contiene probabilidades negativas.")
        array = np.clip(array, 0.0, None)
        sums = np.sum(array, axis=-1, keepdims=True)
        if np.any(np.abs(sums - 1.0) > self._SUM_TOLERANCE):
            rendered = np.array2string(
                np.squeeze(sums, axis=-1),
                precision=6,
                suppress_small=True,
            )
            parent_text = ", ".join(parents) if parents else "sin padres"
            raise ValueError(
                f"La CPT de {node!r} no suma 1.0 ± {self._SUM_TOLERANCE:g} "
                f"para cada combinación de padres ({parent_text}). "
                f"Sumas obtenidas: {rendered}."
            )
        array /= sums
        return array

    @staticmethod
    def _normalize_name(name: object, label: str) -> str:
        """Valida un nombre de nodo.

        Args:
            name: Valor recibido.
            label: Sujeto de la frase de error.

        Returns:
            El mismo nombre cuando es un texto no vacío.

        Raises:
            TypeError: Si ``name`` no es un texto no vacío.
        """
        if not isinstance(name, str) or not name.strip():
            raise TypeError(f"{label} debe ser un texto no vacío.")
        return name

    @staticmethod
    def _normalize_states(states: list[str]) -> list[str]:
        """Copia y valida la lista de estados de un nodo.

        Args:
            states: Estados propuestos.

        Returns:
            Copia de los estados.

        Raises:
            TypeError: Si ``states`` no es una lista de textos.
            ValueError: Si la lista está vacía, tiene huecos o repetidos.
        """
        if not isinstance(states, list) or any(
            not isinstance(state, str) for state in states
        ):
            raise TypeError("states debe ser una lista de nombres de estado (str).")
        if not states:
            raise ValueError("El nodo debe tener al menos un estado.")
        if any(not state.strip() for state in states):
            raise ValueError("Los estados no pueden ser cadenas vacías.")
        if len(states) != len(set(states)):
            raise ValueError("Los estados de un nodo deben ser únicos.")
        return list(states)

    @staticmethod
    def _normalize_position(
        position: dict[str, float] | None,
    ) -> dict[str, float] | None:
        """Copia una posición visual con coordenadas numéricas.

        Args:
            position: ``None`` o un diccionario con ``x`` e ``y``.

        Returns:
            ``None`` o un diccionario nuevo con ``x`` e ``y`` en ``float``.

        Raises:
            TypeError: Si la posición no tiene exactamente esas claves
                numéricas.
        """
        if position is None:
            return None
        if not isinstance(position, dict) or set(position) != {"x", "y"}:
            raise TypeError(
                "position debe ser un diccionario con las claves 'x' y 'y'."
            )
        normalized: dict[str, float] = {}
        for key in ("x", "y"):
            value = position[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"position[{key!r}] debe ser un número.")
            normalized[key] = float(value)
        return normalized

    @classmethod
    def _read_node(
        cls,
        entry: object,
        index: int,
    ) -> tuple[str, list[str], dict[str, float] | None, dict[str, Any] | None]:
        """Interpreta un nodo serializado.

        Args:
            entry: Registro de la lista ``nodes``.
            index: Posición del registro, usada en los errores.

        Returns:
            Nombre, estados, posición y CPT. La CPT es ``None`` si el nodo
            todavía no tiene tabla.

        Raises:
            TypeError: Si el registro o la CPT no tienen el tipo esperado.
            ValueError: Si faltan campos o los estados no son válidos.
        """
        if not isinstance(entry, dict):
            raise TypeError(f"El nodo {index} debe ser un diccionario.")
        if "name" not in entry or "states" not in entry:
            raise ValueError(f"El nodo {index} debe incluir 'name' y 'states'.")
        name = cls._normalize_name(entry["name"], f"El nombre del nodo {index}")
        states = cls._normalize_states(entry["states"])
        position = cls._normalize_position(entry.get("position"))
        cpt = cls._read_cpt(entry.get("cpt"), name)
        return name, states, position, cpt

    @staticmethod
    def _read_cpt(cpt: object, node: str) -> dict[str, Any] | None:
        """Interpreta el registro de una CPT.

        Args:
            cpt: Valor serializado, o ``None``.
            node: Nodo dueño de la tabla.

        Returns:
            ``None`` o una copia con ``variables`` y ``values``.

        Raises:
            TypeError: Si la CPT no es un diccionario, ``None`` ni sus campos
                no tienen el tipo esperado.
            ValueError: Si faltan ``variables`` o ``values``.
        """
        if cpt is None:
            return None
        if not isinstance(cpt, dict):
            raise TypeError(f"La CPT de {node!r} debe ser un diccionario o null.")
        if "variables" not in cpt or "values" not in cpt:
            raise ValueError(
                f"La CPT de {node!r} debe incluir 'variables' y 'values'."
            )
        variables = cpt["variables"]
        values = cpt["values"]
        if not isinstance(variables, list) or any(
            not isinstance(variable, str) for variable in variables
        ):
            raise TypeError(
                f"Las variables de la CPT de {node!r} deben ser una lista de textos."
            )
        if not isinstance(values, list):
            raise TypeError(f"Los valores de la CPT de {node!r} deben ser una lista.")
        return {"variables": list(variables), "values": list(values)}

    @classmethod
    def _read_cpt_list(
        cls,
        entries: object,
        parsed_nodes: list[tuple[str, list[str], dict[str, float] | None, Any]],
    ) -> dict[str, dict[str, Any]]:
        """Interpreta la lista ``cpts`` (formato de la API y de ``data/``).

        Cada registro trae ``node``, ``values`` y, opcionalmente,
        ``variables``. Igual que la API, exige una tabla por cada nodo que no
        traiga la suya embebida.

        Args:
            entries: Valor de la clave ``cpts``.
            parsed_nodes: Nodos ya leídos, con su CPT embebida si la tienen.

        Returns:
            CPT por nombre de nodo. ``variables`` es ``None`` si no se declaró.

        Raises:
            TypeError: Si algún registro no tiene el tipo esperado.
            ValueError: Si hay tablas repetidas, de nodos ajenos o faltan.
        """
        if not isinstance(entries, list):
            raise TypeError("'cpts' debe ser una lista.")
        known = {name for name, *_rest in parsed_nodes}
        by_node: dict[str, dict[str, Any]] = {}
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise TypeError(f"La CPT {index} debe ser un diccionario.")
            extra = sorted(set(entry) - {"node", "variables", "values"})
            if extra:
                raise ValueError(
                    f"La CPT {index} contiene claves desconocidas: {extra}."
                )
            if "node" not in entry or "values" not in entry:
                raise ValueError(f"La CPT {index} debe incluir 'node' y 'values'.")
            node = cls._normalize_name(entry["node"], f"El nodo de la CPT {index}")
            if node in by_node:
                raise ValueError(f"La CPT de {node!r} está repetida.")
            declared = entry.get("variables")
            record = (
                {"variables": declared, "values": entry["values"]}
                if declared is not None
                else {"variables": ["_"], "values": entry["values"]}
            )
            checked = cls._read_cpt(record, node)
            assert checked is not None
            by_node[node] = {
                "variables": None if declared is None else checked["variables"],
                "values": checked["values"],
            }
        unknown = [name for name in by_node if name not in known]
        if unknown:
            formatted = ", ".join(repr(name) for name in unknown)
            raise ValueError(f"Hay CPT de nodos que no están en la red: {formatted}.")
        missing = [
            name
            for name, _states, _position, embedded in parsed_nodes
            if embedded is None and name not in by_node
        ]
        if missing:
            formatted = ", ".join(repr(name) for name in missing)
            raise ValueError(f"Faltan las CPT de: {formatted}.")
        return by_node

    @classmethod
    def _read_edge(cls, entry: object, index: int) -> tuple[str, str]:
        """Interpreta una arista serializada.

        Args:
            entry: Registro de la lista ``edges``.
            index: Posición del registro, usada en los errores.

        Returns:
            Par ``(padre, hijo)``.

        Raises:
            TypeError: Si el registro no es un diccionario o los extremos no
                son texto.
            ValueError: Si faltan ``parent`` o ``child``.
        """
        if not isinstance(entry, dict):
            raise TypeError(f"La arista {index} debe ser un diccionario.")
        if "parent" not in entry or "child" not in entry:
            raise ValueError(f"La arista {index} debe incluir 'parent' y 'child'.")
        parent = cls._normalize_name(entry["parent"], f"El padre de la arista {index}")
        child = cls._normalize_name(entry["child"], f"El hijo de la arista {index}")
        return parent, child

    def __repr__(self) -> str:
        """Devuelve el tamaño del grafo y cuántas CPT están asignadas."""
        return (
            f"BayesianNetwork(nodes={self.graph.number_of_nodes()}, "
            f"edges={self.graph.number_of_edges()}, cpts={len(self._cpts)})"
        )


def _expect_error(error_type: type[BaseException], operation: Any) -> None:
    """Ejecuta ``operation`` y exige que lance ``error_type``.

    Args:
        error_type: Excepción esperada.
        operation: Función sin argumentos.

    Raises:
        AssertionError: Si la operación termina sin esa excepción.
    """
    try:
        operation()
    except error_type:
        return
    raise AssertionError(f"Se esperaba {error_type.__name__}.")


def _build_rain_network() -> BayesianNetwork:
    """Crea la red Lluvia -> Rociador, Lluvia -> Cesped, Rociador -> Cesped.

    Returns:
        Red de tres nodos con CPT que suman 1 en cada fila de padres.
    """
    network = BayesianNetwork()
    network.add_node("Lluvia", ["Sí", "No"], {"x": 120.0, "y": 40.0})
    network.add_node("Rociador", ["Sí", "No"], {"x": 40.0, "y": 180.0})
    network.add_node("CespedMojado", ["Sí", "No"], {"x": 200.0, "y": 180.0})
    network.add_edge("Lluvia", "Rociador")
    network.add_edge("Lluvia", "CespedMojado")
    network.add_edge("Rociador", "CespedMojado")
    # P(Lluvia) = [Sí, No]
    network.set_cpt("Lluvia", [0.25, 0.75])
    # Filas: Lluvia = Sí, No. Columnas: Rociador = Sí, No.
    network.set_cpt(
        "Rociador",
        np.array(
            [
                [0.5, 0.5],
                [0.25, 0.75],
            ]
        ),
    )
    # Ejes: Lluvia, Rociador, CespedMojado. Cada vector final suma 1.
    network.set_cpt(
        "CespedMojado",
        np.array(
            [
                [[1.0, 0.0], [0.5, 0.5]],
                [[0.75, 0.25], [0.0, 1.0]],
            ]
        ),
    )
    return network


def _check_constraints(filepath: str) -> None:
    """Comprueba tamaño, ciclo y una CPT que no suma 1.

    Args:
        filepath: Ruta temporal usada para intentar un guardado inválido.
    """
    oversized = BayesianNetwork()
    for index in range(BayesianNetwork.MAX_NODES):
        oversized.add_node(f"N{index}", ["Sí", "No"])
    _expect_error(ValueError, lambda: oversized.add_node("Extra", ["Sí", "No"]))

    partial = BayesianNetwork()
    partial.add_node("Solo", ["Sí", "No"])
    partial.add_node("Otro", ["Sí", "No"])
    _expect_error(ValueError, lambda: partial.save_json(filepath))
    _expect_error(
        ValueError,
        lambda: BayesianNetwork.from_dict(
            {
                "nodes": [
                    {"name": "A", "states": ["a0", "a1"], "position": None, "cpt": None},
                    {"name": "B", "states": ["b0", "b1"], "position": None, "cpt": None},
                ],
                "edges": [],
            }
        ),
    )


if __name__ == "__main__":
    import tempfile

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    network = _build_rain_network()
    with tempfile.TemporaryDirectory() as directory:
        filepath = str(Path(directory) / "lluvia.json")
        network.save_json(filepath)
        loaded = BayesianNetwork.load_json(filepath)
        original = network.to_dict()
        assert loaded.to_dict() == original
        assert nx.is_directed_acyclic_graph(loaded.graph)
        assert list(loaded.graph.edges) == [
            ("Lluvia", "Rociador"),
            ("Lluvia", "CespedMojado"),
            ("Rociador", "CespedMojado"),
        ]

        cesped = next(
            node for node in loaded.to_dict()["nodes"] if node["name"] == "CespedMojado"
        )
        table = np.asarray(cesped["cpt"]["values"], dtype=np.float64).reshape(2, 2, 2)
        np.testing.assert_allclose(table.sum(axis=-1), 1.0)
        # Lluvia=Sí (0), Rociador=No (1), Cesped=Sí (0) quedó en 0.5 tras el JSON.
        assert table[0, 1, 0] == 0.5

        _expect_error(CycleError, lambda: network.add_edge("CespedMojado", "Lluvia"))
        _expect_error(ValueError, lambda: network.set_cpt("Lluvia", [0.2, 0.2]))
        assert network.to_dict() == original
        _check_constraints(str(Path(directory) / "invalida.json"))

    print("Red: Lluvia -> Rociador, Lluvia -> CespedMojado, Rociador -> CespedMojado")
    print(f"Nodos: {list(loaded.graph.nodes)}")
    print(f"Aristas: {list(loaded.graph.edges)}")
    print("CPT de CespedMojado recuperada, ejes [Lluvia, Rociador, CespedMojado]:")
    print(table)
    print("La red cargada desde JSON coincide con la original.")
