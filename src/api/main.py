"""API HTTP para validar redes bayesianas y consultarlas por eliminación de variables.

Los errores de esquema responden ``422``. Los de la red (tamaño, ciclos,
CPT o evidencia) responden ``400`` con un mensaje legible.
"""

from __future__ import annotations

import itertools
import logging
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

# El paquete se importa como ``src`` con la raíz del proyecto en sys.path.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PROJECT_ROOT_STR = str(_PROJECT_ROOT)
if _PROJECT_ROOT_STR not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT_STR)

# Con PyInstaller los recursos (frontend/dist, data/...) viven en sys._MEIPASS.
_FROZEN = bool(getattr(sys, "frozen", False))
_RESOURCE_ROOT = Path(getattr(sys, "_MEIPASS", _PROJECT_ROOT)) if _FROZEN else _PROJECT_ROOT


def _documents_dir() -> Path:
    """Carpeta Documentos del usuario (respeta redirecciones como OneDrive)."""
    if sys.platform == "win32":
        try:
            import ctypes

            # FOLDERID_Documents = {FDD39AD0-238F-46AF-ADB4-6C85480369C7}
            folder_id = (ctypes.c_ubyte * 16)(
                0xD0, 0x9A, 0xD3, 0xFD, 0x8F, 0x23, 0xAF, 0x46,
                0xAD, 0xB4, 0x6C, 0x85, 0x48, 0x03, 0x69, 0xC7,
            )
            path_ptr = ctypes.c_wchar_p()
            res = ctypes.windll.shell32.SHGetKnownFolderPath(
                ctypes.byref(folder_id), 0, None, ctypes.byref(path_ptr)
            )
            if res == 0 and path_ptr.value:
                value = path_ptr.value
                ctypes.windll.ole32.CoTaskMemFree(path_ptr)
                return Path(value)
        except Exception:  # noqa: BLE001 - se cae al valor por defecto
            pass
    return Path.home() / "Documents"

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from typing import Annotated, Literal

from src.core.bayesian_net import BayesianNetwork, CycleError
from src.core.factor import Factor
from src.core.hmm import HMM
from src.core.inference import EliminationStep, VariableEliminationEngine

logger = logging.getLogger("bayeslab.api")

LOCAL_ORIGINS: list[str] = [
    "http://localhost:3000",
    "http://localhost:5173",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173",
]


class PositionModel(BaseModel):
    """Coordenadas visuales de un nodo en el lienzo.

    Attributes:
        x: Posición horizontal.
        y: Posición vertical.
    """

    model_config = ConfigDict(extra="forbid")

    x: float
    y: float


class NodeModel(BaseModel):
    """Nodo discreto recibido desde el cliente.

    Attributes:
        name: Identificador único.
        states: Estados, en el orden de los índices de su eje.
        position: Coordenadas ``(x, y)``. Puede omitirse.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    states: list[str] = Field(..., min_length=1)
    position: PositionModel | None = None

    @field_validator("name")
    @classmethod
    def name_is_visible(cls, name: str) -> str:
        """Rechaza un nombre formado solo por espacios.

        Args:
            name: Texto recibido.

        Returns:
            El mismo nombre cuando contiene algún carácter visible.

        Raises:
            ValueError: Si el nombre está en blanco.
        """
        if not name.strip():
            raise ValueError("El nombre del nodo no puede estar vacío.")
        return name

    @field_validator("states")
    @classmethod
    def states_are_visible(cls, states: list[str]) -> list[str]:
        """Rechaza estados vacíos.

        Args:
            states: Lista recibida.

        Returns:
            La misma lista cuando cada estado tiene texto visible.

        Raises:
            ValueError: Si algún estado está en blanco.
        """
        if any(not state.strip() for state in states):
            raise ValueError("Los estados no pueden ser cadenas vacías.")
        return states


class EdgeModel(BaseModel):
    """Dependencia dirigida de un padre hacia un hijo.

    Attributes:
        parent: Nodo condicionante.
        child: Nodo condicionado.
    """

    model_config = ConfigDict(extra="forbid")

    parent: str = Field(..., min_length=1)
    child: str = Field(..., min_length=1)


class CPTModel(BaseModel):
    """Tabla de probabilidad condicional de un nodo.

    ``values`` puede ser una lista plana en orden C, con el estado del nodo
    como índice más rápido, o un arreglo anidado con forma
    ``(*padres, nodo)``. ``variables`` es opcional: si no viene, se toma el
    orden de las aristas y se agrega el nodo al final.

    Attributes:
        node: Nodo dueño de la tabla.
        values: Probabilidades planas o anidadas.
        variables: Ejes de la tabla, si el cliente los declara.
    """

    model_config = ConfigDict(extra="forbid")

    node: str = Field(..., min_length=1)
    values: Any
    variables: list[str] | None = None

    @field_validator("values")
    @classmethod
    def values_are_numeric(cls, values: Any) -> list[Any]:
        """Exige un árbol de listas numéricas.

        Args:
            values: Valor JSON recibido.

        Returns:
            La misma lista cuando solo contiene números finitos.

        Raises:
            ValueError: Si falta la lista, hay huecos o el contenido no es
                numérico.
        """
        return _numeric_cpt(values)


class NetworkPayload(BaseModel):
    """Red completa enviada por el cliente.

    Attributes:
        nodes: Nodos con sus estados y posición.
        edges: Aristas de padre a hijo.
        cpts: Una tabla por cada nodo que se quiere registrar.
    """

    model_config = ConfigDict(extra="forbid")

    nodes: list[NodeModel]
    edges: list[EdgeModel]
    cpts: list[CPTModel]


class QueryPayload(BaseModel):
    """Consulta de probabilidad condicional.

    Attributes:
        query_variables: Variables de la distribución pedida, en el orden de
            los ejes de la respuesta.
        evidence: Estados observados. Vacío si no se condiciona.
        elimination_order: Orden explícito de las variables ocultas. ``None``
            usa la heurística del motor.
    """

    model_config = ConfigDict(extra="forbid")

    query_variables: list[str] = Field(..., min_length=1)
    evidence: dict[str, str] = Field(default_factory=dict)
    elimination_order: list[str] | None = None


class InferenceRequest(BaseModel):
    """Red vigente más la consulta que se quiere resolver.

    Attributes:
        network: Red sobre la que se infiere.
        query: Variables, evidencia y orden opcional.
    """

    model_config = ConfigDict(extra="forbid")

    network: NetworkPayload
    query: QueryPayload


class ValidationResponse(BaseModel):
    """Resultado de una red que pasó todas las comprobaciones.

    Attributes:
        ok: Siempre verdadero en una respuesta exitosa.
        message: Resumen legible.
        node_count: Cantidad de nodos aceptados.
        edge_count: Cantidad de aristas aceptadas.
        nodes: Nombres en el orden de registro.
    """

    ok: bool = True
    message: str
    node_count: int
    edge_count: int
    nodes: list[str]


class SaveResponse(BaseModel):
    """Archivo escrito en el servidor y su JSON de descarga.

    Attributes:
        ok: Siempre verdadero en una respuesta exitosa.
        filename: Nombre del archivo creado.
        path: Ruta absoluta en el servidor.
        network: Red en el formato persistido por ``BayesianNetwork``.
        network_json: El mismo documento, indentado, listo para descargar.
    """

    ok: bool = True
    filename: str
    path: str
    network: dict[str, Any]
    network_json: str


class ProbabilityCell(BaseModel):
    """Probabilidad de una asignación completa de la consulta.

    Attributes:
        assignment: Estado de cada variable consultada.
        probability: Valor de esa celda.
    """

    assignment: dict[str, str]
    probability: float


class DistributionModel(BaseModel):
    """Distribución normalizada devuelta por el motor.

    Attributes:
        variables: Ejes, en el orden pedido por la consulta.
        states: Estados de cada eje.
        shape: Cardinalidad de cada eje.
        values: Tabla anidada. El último nivel corresponde a la última variable.
        cells: La misma tabla desplegada como asignaciones.
    """

    variables: list[str]
    states: dict[str, list[str]]
    shape: list[int]
    values: Any
    cells: list[ProbabilityCell]


class EliminationStepModel(BaseModel):
    """Un paso de eliminación listo para mostrarse en la interfaz.

    Attributes:
        variable: Variable que se sumó.
        input_scopes: Alcance de cada factor que entró al producto.
        output_variables: Variables del factor resultante.
        output_states: Estados de esas variables.
        output_values: Tabla del factor, todavía sin normalizar la consulta.
    """

    variable: str
    input_scopes: list[list[str]]
    output_variables: list[str]
    output_states: dict[str, list[str]]
    output_values: Any


class InferenceResponse(BaseModel):
    """Posterior y bitácora de la eliminación de variables.

    Attributes:
        ok: Siempre verdadero en una respuesta exitosa.
        distribution: ``P(consulta | evidencia)``.
        elimination_order: Variables ocultas, en el orden en que se sumaron.
        steps: Factores intermedios de cada eliminación.
    """

    ok: bool = True
    distribution: DistributionModel
    elimination_order: list[str]
    steps: list[EliminationStepModel]


def _numeric_cpt(values: Any) -> list[Any]:
    """Comprueba que una CPT sea una lista numérica, plana o anidada.

    Args:
        values: Objeto recibido en JSON.

    Returns:
        La misma lista cuando todos sus elementos son números finitos.

    Raises:
        ValueError: Si la forma no es una lista o aparece un valor no numérico.
    """
    if not isinstance(values, list) or not values:
        raise ValueError("Los valores de la CPT deben ser una lista numérica no vacía.")

    def walk(node: Any) -> None:
        if isinstance(node, list):
            if not node:
                raise ValueError("La CPT no puede contener listas vacías.")
            for item in node:
                walk(item)
            return
        if isinstance(node, bool) or not isinstance(node, int | float):
            raise ValueError("La CPT solo puede contener números.")
        if isinstance(node, float) and not _is_finite(node):
            raise ValueError("La CPT no puede contener valores no finitos.")

    walk(values)
    return values


def _is_finite(value: float) -> bool:
    """Indica si un flotante es finito.

    Args:
        value: Número a comprobar.

    Returns:
        Verdadero cuando no es NaN ni infinito.
    """
    return value == value and value not in {float("inf"), float("-inf")}


def _parents(node: str, edges: list[EdgeModel]) -> list[str]:
    """Recupera los padres de ``node`` en el orden de las aristas.

    Args:
        node: Hijo consultado.
        edges: Aristas en el orden en que se registrarán.

    Returns:
        Nombres de los padres.
    """
    return [edge.parent for edge in edges if edge.child == node]


def _core_dict(payload: NetworkPayload) -> dict[str, Any]:
    """Traduce el payload de la API al diccionario de ``BayesianNetwork``.

    Args:
        payload: Red enviada por el cliente.

    Returns:
        Documento con la CPT de cada nodo embebida, o ``None`` si falta.

    Raises:
        ValueError: Si una CPT está repetida o nombra un nodo inexistente.
    """
    by_node: dict[str, CPTModel] = {}
    for cpt in payload.cpts:
        if cpt.node in by_node:
            raise ValueError(f"La CPT de {cpt.node!r} está repetida.")
        by_node[cpt.node] = cpt

    known = {node.name for node in payload.nodes}
    unknown = [name for name in by_node if name not in known]
    if unknown:
        formatted = ", ".join(repr(name) for name in unknown)
        raise ValueError(f"Hay CPT de nodos que no están en la red: {formatted}.")

    nodes: list[dict[str, Any]] = []
    for node in payload.nodes:
        cpt = by_node.get(node.name)
        position = None if node.position is None else {"x": node.position.x, "y": node.position.y}
        record: dict[str, Any] = {
            "name": node.name,
            "states": list(node.states),
            "position": position,
            "cpt": None,
        }
        if cpt is not None:
            record["cpt"] = {
                "variables": (
                    list(cpt.variables)
                    if cpt.variables is not None
                    else _parents(node.name, payload.edges) + [node.name]
                ),
                "values": cpt.values,
            }
        nodes.append(record)
    edges = [{"parent": edge.parent, "child": edge.child} for edge in payload.edges]
    return {"nodes": nodes, "edges": edges}


def build_network(payload: NetworkPayload) -> BayesianNetwork:
    """Construye la red y exige una CPT válida en cada nodo.

    Args:
        payload: Nodos, aristas y tablas del cliente.

    Returns:
        Red que ya pasó las validaciones del núcleo.

    Raises:
        ValueError: Si falta una CPT, el tamaño no es válido o una tabla no
            suma 1.
        CycleError: Si las aristas cierran un ciclo.
        TypeError: Si algún campo no tiene el tipo que exige el núcleo.
    """
    present = {cpt.node for cpt in payload.cpts}
    missing = [node.name for node in payload.nodes if node.name not in present]
    if missing:
        formatted = ", ".join(repr(name) for name in missing)
        raise ValueError(f"Faltan las CPT de: {formatted}.")
    network = BayesianNetwork.from_dict(_core_dict(payload))
    network.factors()
    return network


def _distribution(factor: Factor) -> DistributionModel:
    """Describe un factor normalizado con tabla y celdas nombradas.

    Args:
        factor: Posterior devuelto por el motor.

    Returns:
        Distribución con estados, valores y una celda por asignación.
    """
    states = {name: list(factor.domain[name]) for name in factor.variables}
    cells: list[ProbabilityCell] = []
    axes = [states[name] for name in factor.variables]
    for combo in itertools.product(*axes):
        assignment = dict(zip(factor.variables, combo, strict=True))
        cells.append(
            ProbabilityCell(
                assignment=assignment,
                probability=factor.get_value(assignment),
            )
        )
    return DistributionModel(
        variables=list(factor.variables),
        states=states,
        shape=list(factor.values.shape),
        values=factor.values.tolist(),
        cells=cells,
    )


def _step_model(step: EliminationStep) -> EliminationStepModel:
    """Convierte un paso del motor en un registro JSON.

    Args:
        step: Paso con el factor intermedio.

    Returns:
        Alcances de entrada y tabla de salida.
    """
    output = step.output
    return EliminationStepModel(
        variable=step.variable,
        input_scopes=[list(scope) for scope in step.input_scopes],
        output_variables=list(output.variables),
        output_states={name: list(output.domain[name]) for name in output.variables},
        output_values=output.values.tolist(),
    )


def _network_directory() -> Path:
    """Devuelve la carpeta donde se guardan las redes.

    ``BAYESLAB_NETWORK_DIR`` reemplaza la carpeta de datos del proyecto.

    Returns:
        Directorio de destino. Se crea si todavía no existe.
    """
    configured = os.environ.get("BAYESLAB_NETWORK_DIR")
    if configured:
        directory = Path(configured)
    elif _FROZEN:
        directory = _documents_dir() / "BayesLab" / "redes"
    else:
        directory = _PROJECT_ROOT / "data" / "networks"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _new_network_path(directory: Path) -> Path:
    """Elige un nombre de archivo que no pise un guardado del mismo segundo.

    Args:
        directory: Carpeta de redes.

    Returns:
        Ruta libre ``red-YYYYMMDD-HHMMSS.json``.
    """
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    candidate = directory / f"red-{stamp}.json"
    suffix = 1
    while candidate.exists():
        candidate = directory / f"red-{stamp}-{suffix}.json"
        suffix += 1
    return candidate


def _error_body(error: str, detail: str, errors: Any = None) -> dict[str, Any]:
    """Arma el JSON común de los errores HTTP.

    Args:
        error: Código corto del tipo de fallo.
        detail: Mensaje para mostrar al usuario.
        errors: Detalle de campos cuando el fallo es de esquema.

    Returns:
        Cuerpo JSON serializable.
    """
    body: dict[str, Any] = {"ok": False, "error": error, "detail": detail}
    if errors is not None:
        body["errors"] = errors
    return body


app = FastAPI(
    title="BayesLab",
    description="Validación de redes bayesianas e inferencia por eliminación de variables.",
    version="0.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=LOCAL_ORIGINS,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(CycleError)
async def handle_cycle(_request: Request, exc: CycleError) -> JSONResponse:
    """Responde 400 cuando una arista cierra un ciclo.

    Args:
        _request: Petición que provocó el fallo.
        exc: Ciclo detectado al construir el DAG.

    Returns:
        JSON con el mensaje del núcleo.
    """
    return JSONResponse(status_code=400, content=_error_body("cycle", str(exc)))


@app.exception_handler(ValueError)
async def handle_value_error(_request: Request, exc: ValueError) -> JSONResponse:
    """Responde 400 cuando la red o la consulta no son válidas.

    Cubre tamaño, dominios, CPT que no suman 1 y evidencia imposible.

    Args:
        _request: Petición que provocó el fallo.
        exc: Error de validación del núcleo o de la API.

    Returns:
        JSON con el mensaje original.
    """
    return JSONResponse(status_code=400, content=_error_body("validation", str(exc)))


@app.exception_handler(TypeError)
async def handle_type_error(_request: Request, exc: TypeError) -> JSONResponse:
    """Responde 400 cuando un valor no tiene el tipo que exige el núcleo.

    Args:
        _request: Petición que provocó el fallo.
        exc: Error de tipo escapado de la validación de esquema.

    Returns:
        JSON con el mensaje original.
    """
    return JSONResponse(status_code=400, content=_error_body("type", str(exc)))


@app.exception_handler(RequestValidationError)
async def handle_schema_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
    """Responde 422 cuando el JSON no cumple los modelos de entrada.

    Args:
        _request: Petición mal formada.
        exc: Errores de Pydantic.

    Returns:
        JSON con un resumen y el detalle por campo.
    """
    return JSONResponse(
        status_code=422,
        content=_error_body(
            "schema",
            "La petición no cumple el esquema esperado.",
            jsonable_encoder(exc.errors()),
        ),
    )


@app.exception_handler(Exception)
async def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
    """Responde 500 sin exponer el rastreo interno.

    Args:
        request: Petición en curso.
        exc: Fallo no clasificado.

    Returns:
        JSON con un mensaje genérico.
    """
    logger.exception("Error no controlado en %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content=_error_body("internal", "Error interno al procesar la red."),
    )


router = APIRouter(prefix="/api")


@router.post("/network/validate", response_model=ValidationResponse)
def validate_network(payload: NetworkPayload) -> ValidationResponse:
    """Comprueba tamaño, aciclicidad y CPT de una red.

    Args:
        payload: Nodos, aristas y tablas.

    Returns:
        Resumen de la red aceptada.

    Raises:
        CycleError: Si una arista cierra un ciclo. La respuesta HTTP es 400.
        ValueError: Si el tamaño o las CPT no son válidos. La respuesta HTTP
            es 400.
    """
    network = build_network(payload)
    count = network.graph.number_of_nodes()
    return ValidationResponse(
        message=f"La red es un DAG válido de {count} nodos y las CPT suman 1.",
        node_count=count,
        edge_count=network.graph.number_of_edges(),
        nodes=list(network.graph.nodes),
    )


@router.post("/network/save", response_model=SaveResponse)
def save_network(payload: NetworkPayload) -> SaveResponse:
    """Valida la red, la escribe en JSON y devuelve el texto para descargarla.

    El archivo usa el formato de ``BayesianNetwork.to_dict``: cada nodo trae
    su CPT embebida.

    Args:
        payload: Red a persistir.

    Returns:
        Ruta del archivo y el JSON indentado.

    Raises:
        CycleError: Si la red no es un DAG. La respuesta HTTP es 400.
        ValueError: Si el tamaño o las CPT no son válidos. La respuesta HTTP
            es 400.
        HTTPException: Si el archivo no puede escribirse.
    """
    network = build_network(payload)
    path = _new_network_path(_network_directory())
    try:
        network.save_json(str(path))
    except OSError as error:
        raise HTTPException(
            status_code=500,
            detail=f"No se pudo escribir el archivo de la red: {error}",
        ) from error
    document = network.to_dict()
    return SaveResponse(
        filename=path.name,
        path=str(path),
        network=document,
        network_json=path.read_text(encoding="utf-8"),
    )


@router.post("/infer", response_model=InferenceResponse)
def infer(request: InferenceRequest) -> InferenceResponse:
    """Calcula ``P(consulta | evidencia)`` y devuelve los pasos de eliminación.

    Args:
        request: Red vigente y consulta.

    Returns:
        Distribución normalizada y la bitácora del motor.

    Raises:
        CycleError: Si la red no es un DAG. La respuesta HTTP es 400.
        ValueError: Si la red, la consulta o la evidencia no son válidas. La
            respuesta HTTP es 400.
    """
    network = build_network(request.network)
    engine = VariableEliminationEngine(network)
    posterior, steps = engine.query(
        request.query.query_variables,
        request.query.evidence,
        request.query.elimination_order,
        return_log=True,
    )
    return InferenceResponse(
        distribution=_distribution(posterior),
        elimination_order=[step.variable for step in steps],
        steps=[_step_model(step) for step in steps],
    )


HMM_MAX_SECUENCIAS = 100
HMM_MAX_OBSERVACIONES = 5000
_AVISO_PROB_CERO = (
    "La secuencia tiene probabilidad 0 bajo el modelo: algún símbolo es "
    "imposible dadas π, A y B. No existe trayectoria de estados posible."
)
_AVISO_SIMETRICO = (
    "El modelo inicial es simétrico (estados intercambiables) y no se indicó "
    "'semilla': Baum-Welch no puede distinguir los estados y el resultado "
    "será degenerado. Envía 'semilla' para romper la simetría."
)


class HMMModelPayload(BaseModel):
    """Parámetros λ = (π, A, B) de un HMM discreto."""

    model_config = ConfigDict(extra="forbid")

    estados: list[str] = Field(..., min_length=1)
    observaciones: list[str] = Field(..., min_length=1)
    pi: list[float]
    A: list[list[float]]
    B: list[list[float]]


class HMMRequest(BaseModel):
    """Petición de ``/api/hmm/solve``; ``tipo`` elige el algoritmo."""

    model_config = ConfigDict(extra="forbid")

    tipo: Literal["evaluacion", "decodificacion", "aprendizaje"]
    modelo: HMMModelPayload
    secuencias: list[Annotated[list[str], Field(max_length=HMM_MAX_OBSERVACIONES)]] = Field(
        ..., min_length=1, max_length=HMM_MAX_SECUENCIAS
    )
    max_iter: int | None = Field(default=None, ge=1, le=1000)
    tol: float | None = Field(default=None, ge=1e-12)
    semilla: int | None = Field(default=None, ge=0, le=2**32 - 1)


_HMM_ALGORITMOS = {
    "evaluacion": (
        "Forward",
        "Evaluación: se quiere P(O|λ) de una secuencia dada, y el algoritmo Forward la calcula sumando sobre todas las trayectorias de estados en tiempo O(N²T).",
    ),
    "decodificacion": (
        "Viterbi",
        "Decodificación: se quiere la secuencia de estados ocultos más probable, y Viterbi la obtiene maximizando (en vez de sumar) con programación dinámica.",
    ),
    "aprendizaje": (
        "Baum-Welch",
        "Aprendizaje: se quieren reestimar π, A y B a partir de observaciones, y Baum-Welch (EM con forward-backward) maximiza iterativamente la verosimilitud.",
    ),
}


def _solve_hmm(request: HMMRequest) -> dict[str, Any]:
    """Resuelve el problema HMM pedido; los ValueError del núcleo responden 400."""
    hmm = HMM(
        request.modelo.estados,
        request.modelo.observaciones,
        request.modelo.pi,
        request.modelo.A,
        request.modelo.B,
    )
    algoritmo, explicacion = _HMM_ALGORITMOS[request.tipo]
    respuesta: dict[str, Any] = {
        "ok": True,
        "tipo": request.tipo,
        "algoritmo": algoritmo,
        "explicacion": explicacion,
    }
    if request.tipo == "evaluacion":
        respuesta["resultados"] = []
        for seq in request.secuencias:
            log_p, p, alfa = hmm.forward(seq)
            imposible = log_p == float("-inf")
            respuesta["resultados"].append(
                {
                    "secuencia": seq,
                    "log_verosimilitud": None if imposible else log_p,
                    "probabilidad": p,
                    "alfa": alfa.tolist(),
                    "aviso": _AVISO_PROB_CERO if imposible else None,
                }
            )
    elif request.tipo == "decodificacion":
        respuesta["resultados"] = []
        for seq in request.secuencias:
            camino, log_p = hmm.viterbi(seq)
            imposible = camino is None
            respuesta["resultados"].append(
                {
                    "secuencia": seq,
                    "estados": camino,
                    "log_probabilidad": None if imposible else log_p,
                    "probabilidad": 0.0 if imposible else math.exp(log_p),
                    "aviso": _AVISO_PROB_CERO if imposible else None,
                }
            )
    else:
        aprendido, historial, iteraciones = hmm.baum_welch(
            request.secuencias,
            max_iter=request.max_iter or 100,
            tol=request.tol or 1e-6,
            semilla=request.semilla,
        )
        if request.semilla is None and hmm.es_simetrico():
            respuesta["aviso"] = _AVISO_SIMETRICO
        respuesta.update(
            {"modelo": aprendido.to_dict(), "historial": historial, "iteraciones": iteraciones}
        )
    if request.tipo != "aprendizaje" and any(r["aviso"] for r in respuesta["resultados"]):
        respuesta["aviso"] = _AVISO_PROB_CERO
    return respuesta


@router.post("/hmm/solve")
def hmm_solve(request: HMMRequest) -> dict[str, Any]:
    """Elige y ejecuta Forward, Viterbi o Baum-Welch según ``tipo``.

    Raises:
        ValueError: Si el modelo o las secuencias no son válidos (HTTP 400).
    """
    return _solve_hmm(request)


app.include_router(router)

# Carpeta que produce ``npm run build`` dentro de ``frontend/``.
_FRONTEND_DIST = _RESOURCE_ROOT / "frontend" / "dist"


def _mount_frontend(application: FastAPI) -> None:
    """Sirve la interfaz compilada en ``/`` cuando ``frontend/dist`` existe.

    El montaje queda después de ``/api``, ``/docs`` y ``/openapi.json``, así
    que esas rutas siguen resolviendo en la API. Si no hay ``index.html``,
    el proceso arranca igual y el desarrollo sigue usando Vite.

    Args:
        application: Aplicación con el enrutador de inferencia ya incluido.
    """
    index = _FRONTEND_DIST / "index.html"
    if not index.is_file():
        logger.info("Sin frontend/dist: la API no sirve la interfaz.")
        return
    application.mount(
        "/",
        StaticFiles(directory=str(_FRONTEND_DIST), html=True),
        name="frontend",
    )
    logger.info("Interfaz compilada servida desde %s", _FRONTEND_DIST)


_mount_frontend(app)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
