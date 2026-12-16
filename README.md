# BayesLab

BayesLab es un sistema local para construir, visualizar y consultar redes bayesianas discretas. La interfaz web permite dibujar un grafo dirigido de 3 a 10 variables, editar sus estados y sus tablas de probabilidad condicional, y pedir una distribución condicional. El cálculo no ocurre en el navegador: cada operación viaja en JSON hasta una API FastAPI que comprueba que la red sea un DAG con tablas válidas y resuelve la consulta por eliminación de variables. La conjunta no se precalcula.

El cliente es una aplicación Vite + React. El motor, en Python, guarda el grafo con NetworkX y los factores con NumPy.

El repositorio oficial es [https://github.com/mauriciompaniagua/BayesLab](https://github.com/mauriciompaniagua/BayesLab). Lo mantienen Mauricio Miguel Paniagua Ramírez (`mauriciompaniagua`) y Carlos Ivan Martinez Nava (`ivann146`).

## Requisitos

- Python 3.10 o posterior, con `pip`.
- Node.js 20.19 o posterior, o Node.js 22.12 o posterior. Con Node llega `npm`. Vite 7 exige esa versión.
- Un navegador de escritorio actual: Chrome, Firefox o Edge.

La instalación de referencia se probó en Windows 11 con PowerShell. El mismo flujo corre en GNU/Linux y en macOS. En esas dos plataformas el intérprete suele llamarse `python3` y el entorno virtual se activa con `source .venv/bin/activate`.

## Instalación

Todos los comandos parten de la raíz del proyecto, la carpeta que contiene `src/`, `frontend/` y `requirements.txt`.

Crear y activar el entorno virtual en Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Si PowerShell rechaza el script de activación:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

En GNU/Linux o macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Instalar el servidor con las versiones fijadas en `requirements.txt`:

```bash
pip install -r requirements.txt
```

| Paquete | Versión |
| --- | --- |
| fastapi | 0.143.3 |
| uvicorn | 0.54.0 |
| pydantic | 2.14.1 |
| numpy | 2.2.6 |
| networkx | 3.4.2 |
| pytest | 9.1.1 |
| requests | 2.34.2 |

Instalar la interfaz. `npm install` hace falta la primera vez, o cuando cambie `frontend/package.json`. El archivo `frontend/package-lock.json` congela la instalación.

```bash
cd frontend
npm install
```

La interfaz usa React 19, React Flow (`@xyflow/react`), Axios, Vite 7 y Tailwind CSS 4.

## Ejecución rápida en 1 clic

`iniciar_bayeslab.bat` (Windows) e `iniciar_bayeslab.sh` (GNU/Linux y macOS) arrancan BayesLab en un solo paso. El script se coloca en la raíz, crea `.venv` si no existe e instala `requirements.txt` cuando `import fastapi, uvicorn, pydantic, numpy, networkx` falla. Si no encuentra `frontend/dist/index.html`, ejecuta `npm install` la primera vez y `npm run build` dentro de `frontend/`. Después abre el navegador en `http://127.0.0.1:8000` y deja corriendo:

```bash
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Ese único proceso sirve el build estático de `frontend/dist/` en `/` y la API en `/api/*`. FastAPI monta los archivos estáticos después del enrutador, así que `/api/network/validate`, `/api/network/save`, `/api/infer` y `/docs` siguen siendo de la API. El cliente compilado llama a `/api` en el mismo origen: Axios usa una base vacía cuando no hay `VITE_API_URL`. Para detener el servidor, pulsa Ctrl+C en la ventana del script.

En Windows, doble clic en `iniciar_bayeslab.bat`, o desde la raíz:

```bat
iniciar_bayeslab.bat
```

En GNU/Linux o macOS, desde la raíz:

```bash
chmod +x iniciar_bayeslab.sh
./iniciar_bayeslab.sh
```

`frontend/dist/` pesa cerca de 520 KB y viaja con el proyecto, así que el arranque no necesita Node. Si esa carpeta no está, el script la genera con `npm install` la primera vez y `npm run build` dentro de `frontend/`. Para ese caso hace falta Node.js 20.19 o posterior, o Node.js 22.12 o posterior.

**Ejecutable de Windows (sin instalar Python):**

- Se descarga como ZIP desde [https://github.com/mauriciompaniagua/BayesLab/releases](https://github.com/mauriciompaniagua/BayesLab/releases).
- Hay que descomprimir la carpeta `BayesLab` completa (`BayesLab.exe` junto a `_internal`) y abrir `BayesLab.exe`.
- Solo funciona en Windows. Windows SmartScreen o el antivirus pueden mostrar una advertencia porque el ejecutable no está firmado: «Más información» y luego «Ejecutar de todos modos».
- Las redes guardadas desde el ejecutable van a `Documentos\BayesLab\redes`.

## Ejecución

El modo de desarrollo, con recarga al guardar, usa dos terminales. La primera queda en la raíz, con el entorno virtual activo, y levanta la API en el puerto 8000:

```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
```

La documentación interactiva queda en `http://127.0.0.1:8000/docs`.

La segunda terminal entra en `frontend/` y levanta la interfaz en el puerto 5173:

```bash
cd frontend
npm run dev
```

Abre `http://localhost:5173`. Vite reenvía las rutas `/api` a `http://127.0.0.1:8000`. Para detener cualquiera de los dos procesos, pulsa Ctrl+C en su terminal.

La batería automática se lanza desde la raíz, con el entorno activo:

```bash
pytest
```

## Formato JSON

Una red es un objeto con `nodes` y `edges`. Hay dos presentaciones, y la interfaz acepta las dos.

La de la API y de `data/test_networks/` separa las tablas en `cpts`:

```json
{
  "nodes": [
    {
      "name": "RuidoTermico",
      "states": ["Bajo", "Alto"],
      "position": { "x": 40.0, "y": 16.0 }
    }
  ],
  "edges": [
    { "parent": "RuidoTermico", "child": "DecoherenciaCuantica" }
  ],
  "cpts": [
    {
      "node": "RuidoTermico",
      "variables": ["RuidoTermico"],
      "values": [0.72, 0.28]
    }
  ]
}
```

`BayesianNetwork.load_json` acepta las dos presentaciones y las valida igual que la API (la lista `cpts` debe cubrir todos los nodos que no traigan su CPT embebida; las claves desconocidas se rechazan). Si `variables` de una CPT es una permutación de sus padres, la tabla se transpone al orden de la red.

La que escribe **Guardar**, producida por `BayesianNetwork.to_dict`, embebe la CPT en cada nodo (`cpt` es `null` si todavía no hay tabla) y no trae la lista `cpts`. `values` va en orden C: el último eje es el estado del nodo y los anteriores son sus padres, en el orden de las aristas.

Restricciones que vuelve a aplicar el servidor al cargar o al inferir:

- entre 3 y 10 nodos, inclusive;
- nombres y estados no vacíos, y estados únicos dentro de cada nodo;
- aristas de padre a hijo, sin ciclos;
- una CPT por nodo, con una fila por combinación de padres, y cada fila suma 1 con tolerancia absoluta `1e-5`.

`POST /api/network/validate` comprueba esa integridad. `POST /api/network/save` la guarda en `data/networks/` y devuelve el JSON de descarga. `POST /api/infer` recibe `network` y `query` (`query_variables`, `evidence` y, si se quiere, `elimination_order`) y devuelve la posterior normalizada, el orden min-degree y los factores intermedios.

## Ejemplos

Las cinco redes de evidencia están en `data/test_networks/`. Sus capturas de topología, consulta y posterior están en `ejemplos/`. El error absoluto entre el desarrollo analítico y la interfaz, a cuatro decimales, es 0.0000. `red_05_sensores_10.json` también se puede cargar; no forma parte de estos cinco casos.

| Nodos | Archivo | Carpeta de capturas | Consulta | Posterior |
| --- | --- | --- | --- | --- |
| 3 | `data/test_networks/red_01_aspersor_3.json` | `ejemplos/3_nodos/` | P(Lluvia \| CespedMojado = Sí) | Sí 0.7163, No 0.2837 |
| 4 | `data/test_networks/red_02_alarma_4.json` | `ejemplos/4_nodos/` | P(Robo \| LlamadaVecinos = Sí) | Sí 0.0163, No 0.9837 |
| 5 | `data/test_networks/red_03_contratacion_5.json` | `ejemplos/5_nodos/` | P(Contratacion \| ExamenAprobado = Sí) | Sí 0.7802, No 0.2198 |
| 6 | `data/test_networks/red_04_diagnostico_6.json` | `ejemplos/6_nodos/` | P(Diagnostico \| Contagio = Sí) | Sí 0.6156, No 0.3844 |
| 10 | `data/test_networks/red_06_ciberseguridad_10.json` | `ejemplos/10_nodos/` | P(ResilienciaProtocolo \| RuidoTermico = Alto) | Robusto 0.6964, Frágil 0.3036 |

En la interfaz, **Cargar** abre el JSON. El menú **Ejemplo** inserta el aspersor clásico o la red de ciberseguridad. La consulta se plantea en la pestaña **Inferencia**.

## HMM

Además de las redes bayesianas, BayesLab resuelve los tres problemas clásicos de un modelo oculto de Markov discreto λ = (π, A, B) (`src/core/hmm.py`, solo numpy):

| Problema (`tipo`) | Algoritmo | Qué hace |
| --- | --- | --- |
| `evaluacion` | Forward (con escalamiento) | Calcula P(O\|λ) y su logaritmo, sin underflow en secuencias largas. |
| `decodificacion` | Viterbi (en logaritmos) | Devuelve la secuencia de estados ocultos más probable y su log-probabilidad. |
| `aprendizaje` | Baum-Welch (forward-backward escalado) | Reestima π, A y B a partir de una o varias secuencias; devuelve el modelo, el log-verosimilitud por iteración y el número de iteraciones. |

**Cómo se elige el algoritmo:** lo decide el campo `tipo` de la petición (el "tipo de problema"). La respuesta incluye `algoritmo` y una `explicacion` de por qué se usó. En la interfaz, el selector "Tipo de problema a resolver" de la parte superior alterna entre *Red bayesiana* y *HMM*; el panel HMM tiene el selector de tipo, un editor JSON del modelo, el campo de secuencias (una por línea, símbolos separados por espacios), un menú **Cargar ejemplo** y el botón **Resolver**.

**Formato de entrada** de `POST /api/hmm/solve`:

```json
{
  "tipo": "evaluacion | decodificacion | aprendizaje",
  "modelo": {
    "estados": ["Lluvioso", "Soleado"],
    "observaciones": ["Paraguas", "Sin"],
    "pi": [0.6, 0.4],
    "A": [[0.7, 0.3], [0.4, 0.6]],
    "B": [[0.9, 0.1], [0.2, 0.8]]
  },
  "secuencias": [["Paraguas", "Sin", "Paraguas"]],
  "max_iter": 100,
  "tol": 1e-6
}
```

`pi` y cada fila de `A` y `B` deben sumar 1 (tolerancia `1e-9`) y no tener negativos. `max_iter` (1 a 1000), `tol` (≥ 1e-12) y `semilla` (entero ≥ 0, perturbación reproducible del modelo inicial) son opcionales y solo se usan en `aprendizaje`. Se aceptan como máximo 100 secuencias de 5000 observaciones cada una; fuera de esos límites la API responde `422`. Un modelo inválido, un símbolo fuera del alfabeto o una secuencia vacía responden `400`; un `tipo` desconocido o un JSON mal formado, `422`.

```bash
curl -X POST http://127.0.0.1:8000/api/hmm/solve \
  -H "Content-Type: application/json" \
  -d '{"tipo":"decodificacion","modelo":{"estados":["Lluvioso","Soleado"],"observaciones":["Paraguas","Sin"],"pi":[0.6,0.4],"A":[[0.7,0.3],[0.4,0.6]],"B":[[0.9,0.1],[0.2,0.8]]},"secuencias":[["Paraguas","Sin","Paraguas"]]}'
```

Notas de interpretación:

- La `alfa` que devuelve `evaluacion` es la **escalada** (cada fila normalizada a suma 1), no P(o₁…o_t, s_t); la verosimilitud está en `log_verosimilitud` y `probabilidad`.
- El suavizado de 1e-12 que aplica Baum-Welch en cada reestimación **elimina los ceros estructurales** declarados en π, A o B: un cero del modelo inicial deja de serlo en el modelo aprendido.
- Si la secuencia tiene probabilidad 0 bajo el modelo, la API responde `200` con `probabilidad: 0`, `log_verosimilitud`/`log_probabilidad` nulos, `estados: null` (en `decodificacion`) y un campo `aviso`.
- Baum-Welch desde un modelo simétrico (estados intercambiables) no distingue los estados; sin `semilla` la respuesta trae un `aviso`. El último valor de `historial` es la log-verosimilitud del modelo devuelto, por lo que `historial` puede tener una entrada más que `iteraciones`.

Ejemplos listos en `data/test_hmm/` (`clima_paraguas.json`, `tres_estados.json`, `aprendizaje_clima.json`); se pueden enviar con `curl -d @archivo.json`.

## Documentación

- [Manual de usuario](manual_usuario_bayeslab.pdf): instalación, interfaz, gestión de redes y las cinco consultas con su desarrollo.
- [Memoria técnica](memoria_tecnica_bayeslab.pdf): fundamentos, arquitectura, formato JSON, algoritmos de DAG y de eliminación de variables, resultados y contribuciones.

## Estructura

```text
src/core/factor.py            factores discretos
src/core/bayesian_net.py      DAG, CPT y persistencia JSON
src/core/inference.py         eliminación de variables
src/core/hmm.py               HMM: Forward, Viterbi y Baum-Welch
src/api/main.py               API FastAPI (red y HMM)
frontend/src/                 interfaz React
data/test_networks/           redes de prueba
data/test_hmm/                peticiones de ejemplo del HMM
ejemplos/                     capturas de 3, 4, 5, 6 y 10 nodos
tests/                        pytest: motor, API, persistencia y HMM (110 pruebas)
scripts/generate_test_networks.py
scripts/launcher.py           punto de entrada del ejecutable (PyInstaller)
frontend/dist/               interfaz compilada, servida en el puerto 8000
iniciar_bayeslab.bat         arranque en Windows
iniciar_bayeslab.sh          arranque en GNU/Linux y macOS
requirements.txt
```

## Autores y contribuciones

Universidad Michoacana de San Nicolás de Hidalgo (UMSNH), Facultad de Ingeniería Eléctrica (FIE). Materia: Modelos Probabilistas. Noviembre de 2026.

Repositorio: [https://github.com/mauriciompaniagua/BayesLab](https://github.com/mauriciompaniagua/BayesLab).

Integrantes:

- Mauricio Miguel Paniagua Ramírez (`mauriciompaniagua`)
- Carlos Ivan Martinez Nava (`ivann146`)
- Josue Antonio Flores Cruz (Baja de la carrera)

El reparto de abajo es el trabajo de esos dos colaboradores en el repositorio oficial.

| Integrante | Módulo | Actividad |
| --- | --- | --- |
| Mauricio Miguel Paniagua Ramírez (`mauriciompaniagua`) | Motor de eliminación de variables (`src/core/factor.py`, `src/core/inference.py`) | Producto de factores, reducción por evidencia, marginalización, normalización y orden min-degree. La posterior se calcula en la petición. |
| Mauricio Miguel Paniagua Ramírez (`mauriciompaniagua`) | Validación DAG y JSON (`src/core/bayesian_net.py`) | Tope de 3 a 10 nodos, rechazo de ciclos y CPT que suman 1. |
| Mauricio Miguel Paniagua Ramírez (`mauriciompaniagua`) | Pruebas del motor (`tests/test_inference.py`, `data/test_networks/`) | Contraste con la conjunta y con 101/141. Las cinco consultas cierran con error absoluto 0.0000 a cuatro decimales. |
| Mauricio Miguel Paniagua Ramírez (`mauriciompaniagua`) | Memoria técnica | Fundamentos, arquitectura del motor, algoritmo de eliminación de variables y resultados. |
| Carlos Ivan Martinez Nava (`ivann146`) | API REST FastAPI (`src/api/main.py`) | `POST /api/network/validate`, `POST /api/network/save` y `POST /api/infer`, con errores 400, 422 y 500. |
| Carlos Ivan Martinez Nava (`ivann146`) | Interfaz gráfica web en React (`frontend/src`) | Lienzo React Flow, editor de CPT, consulta, carga y descarga, y avisos de ciclo o de tablas inválidas. |
| Carlos Ivan Martinez Nava (`ivann146`) | Pruebas de la API (`tests/test_api.py`) | Contrato HTTP de validación, guardado e inferencia. |
| Carlos Ivan Martinez Nava (`ivann146`) | Manual de usuario | Instalación, operación de la interfaz y las cinco consultas con las capturas de `ejemplos/`. |

Josue Antonio Flores Cruz formó parte del registro inicial del equipo, pero causó baja de la carrera durante el desarrollo del semestre, por lo que la totalidad de los módulos de software, pruebas y documentación fueron desarrollados y concluidos por los dos integrantes activos.
