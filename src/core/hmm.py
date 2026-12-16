"""Modelos ocultos de Markov discretos: Forward, Viterbi y Baum-Welch.

Solo usa numpy. Forward y Baum-Welch aplican escalamiento por paso para no
perder precisión en secuencias largas; Viterbi trabaja en logaritmos.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

_TOL_SUMA = 1e-9
_SUAVIZADO = 1e-12


def _vector(valor: Any, nombre: str) -> np.ndarray:
    try:
        arr = np.asarray(valor, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{nombre} debe ser numérico.") from error
    return arr


def _validar_filas(arr: np.ndarray, nombre: str) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{nombre} contiene valores no finitos.")
    if np.any(arr < 0):
        raise ValueError(f"{nombre} no puede tener probabilidades negativas.")
    sumas = arr.sum(axis=-1)
    malas = np.flatnonzero(np.abs(np.atleast_1d(sumas) - 1.0) > _TOL_SUMA)
    if malas.size:
        detalle = ", ".join(f"{int(i)} (suma {np.atleast_1d(sumas)[i]:.6g})" for i in malas)
        raise ValueError(f"{nombre} debe sumar 1; fila(s) inválida(s): {detalle}.")


class HMM:
    """HMM discreto λ = (π, A, B).

    Attributes:
        estados: Nombres de los N estados ocultos.
        observaciones: Alfabeto de M símbolos.
        pi: Distribución inicial, forma (N,).
        A: Transición, forma (N, N); ``A[i, j] = P(s_{t+1}=j | s_t=i)``.
        B: Emisión, forma (N, M); ``B[i, k] = P(o_t=k | s_t=i)``.
    """

    def __init__(
        self,
        estados: Sequence[str],
        observaciones: Sequence[str],
        pi: Any,
        A: Any,
        B: Any,
    ) -> None:
        self.estados = list(estados)
        self.observaciones = list(observaciones)
        n, m = len(self.estados), len(self.observaciones)
        if n == 0 or m == 0:
            raise ValueError("Se necesita al menos un estado y una observación.")
        if len(set(self.estados)) != n:
            raise ValueError("Los nombres de los estados deben ser únicos.")
        if len(set(self.observaciones)) != m:
            raise ValueError("Los símbolos de observación deben ser únicos.")
        self.pi = _vector(pi, "pi")
        self.A = _vector(A, "A")
        self.B = _vector(B, "B")
        if self.pi.shape != (n,):
            raise ValueError(f"pi debe tener {n} elementos, tiene forma {self.pi.shape}.")
        if self.A.shape != (n, n):
            raise ValueError(f"A debe ser {n}x{n}, tiene forma {self.A.shape}.")
        if self.B.shape != (n, m):
            raise ValueError(f"B debe ser {n}x{m}, tiene forma {self.B.shape}.")
        _validar_filas(self.pi, "pi")
        _validar_filas(self.A, "A")
        _validar_filas(self.B, "B")
        self._indice = {o: k for k, o in enumerate(self.observaciones)}

    # ------------------------------------------------------------------
    def _codificar(self, obs: Sequence[str]) -> np.ndarray:
        if len(obs) == 0:
            raise ValueError("La secuencia de observaciones no puede estar vacía.")
        try:
            return np.array([self._indice[o] for o in obs], dtype=int)
        except KeyError as error:
            raise ValueError(
                f"Observación {error.args[0]!r} fuera del alfabeto {self.observaciones}."
            ) from None

    def _forward_escalado(
        self, o: np.ndarray, estricto: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """Forward escalado. Con ``estricto=False`` una probabilidad 0 no lanza
        error: ``c`` queda en 0 desde el primer paso imposible y ``alfa`` en
        ceros desde ahí."""
        T, N = len(o), len(self.estados)
        alfa = np.zeros((T, N))
        c = np.zeros(T)
        a = self.pi * self.B[:, o[0]]
        for t in range(T):
            if t > 0:
                a = (alfa[t - 1] @ self.A) * self.B[:, o[t]]
            c[t] = a.sum()
            if c[t] <= 0:
                if estricto:
                    raise ValueError("La secuencia tiene probabilidad 0 bajo el modelo.")
                c[t] = 0.0
                return alfa, c
            alfa[t] = a / c[t]
        return alfa, c

    def es_simetrico(self) -> bool:
        """Indica si dos estados son intercambiables (π, A y B idénticos al
        permutarlos). Baum-Welch no distingue esos estados desde ahí."""
        N = len(self.estados)
        for i in range(N):
            for j in range(i + 1, N):
                p = list(range(N))
                p[i], p[j] = j, i
                if (
                    np.allclose(self.pi, self.pi[p])
                    and np.allclose(self.A, self.A[np.ix_(p, p)])
                    and np.allclose(self.B, self.B[p])
                ):
                    return True
        return False

    def forward(self, obs: Sequence[str]) -> tuple[float, float, np.ndarray]:
        """Algoritmo hacia adelante con escalamiento.

        Returns:
            ``(log P(O|λ), P(O|λ), alfa escalada)``. ``P`` puede ser 0.0 por
            underflow en secuencias largas; el logaritmo es siempre fiable.
            Si la secuencia es imposible bajo el modelo devuelve
            ``(-inf, 0.0, alfa)``, con ``alfa`` en ceros desde el primer paso
            imposible, sin lanzar error.
        """
        o = self._codificar(obs)
        alfa, c = self._forward_escalado(o, estricto=False)
        if np.any(c <= 0):
            return -np.inf, 0.0, alfa
        log_p = float(np.sum(np.log(c)))
        return log_p, float(np.exp(log_p)), alfa

    def viterbi(self, obs: Sequence[str]) -> tuple[list[str] | None, float]:
        """Trayectoria de estados más probable, calculada en logaritmos.

        Returns:
            ``(estados, log-probabilidad conjunta máxima)``. Si la secuencia
            es imposible bajo el modelo no existe trayectoria y devuelve
            ``(None, -inf)``.
        """
        o = self._codificar(obs)
        T, N = len(o), len(self.estados)
        with np.errstate(divide="ignore"):
            lpi, lA, lB = np.log(self.pi), np.log(self.A), np.log(self.B)
        delta = np.full((T, N), -np.inf)
        psi = np.zeros((T, N), dtype=int)
        delta[0] = lpi + lB[:, o[0]]
        for t in range(1, T):
            cand = delta[t - 1][:, None] + lA  # (i, j)
            psi[t] = np.argmax(cand, axis=0)
            delta[t] = cand[psi[t], np.arange(N)] + lB[:, o[t]]
        ultimo = int(np.argmax(delta[-1]))
        mejor = float(delta[-1, ultimo])
        if mejor == -np.inf:
            return None, -np.inf
        camino = [ultimo]
        for t in range(T - 1, 0, -1):
            camino.append(int(psi[t, camino[-1]]))
        camino.reverse()
        return [self.estados[i] for i in camino], mejor

    def _beta_escalado(self, o: np.ndarray, c: np.ndarray) -> np.ndarray:
        T, N = len(o), len(self.estados)
        beta = np.zeros((T, N))
        beta[-1] = 1.0
        for t in range(T - 2, -1, -1):
            beta[t] = (self.A @ (self.B[:, o[t + 1]] * beta[t + 1])) / c[t + 1]
        return beta

    def baum_welch(
        self,
        obs_secuencias: Sequence[str] | Sequence[Sequence[str]],
        max_iter: int = 100,
        tol: float = 1e-6,
        semilla: int | None = None,
    ) -> tuple["HMM", list[float], int]:
        """Reestima π, A y B (EM) a partir de una o varias secuencias.

        Parte de los parámetros actuales del modelo. Sin ``semilla`` la
        inicialización es determinista; con ella se añade ruido pequeño y
        reproducible a π, A y B de partida para romper simetrías (un modelo
        con estados intercambiables, ver :meth:`es_simetrico`, no los
        distingue sin ese ruido).

        Returns:
            ``(HMM aprendido, historial, iteraciones)``. ``historial`` guarda
            la log-verosimilitud del modelo de cada iteración y su último
            valor es siempre la del modelo devuelto: si el bucle llega a
            ``max_iter`` sin converger, el modelo ya recibió una última
            actualización y se añade su valor, de modo que ``historial`` tiene
            entonces ``iteraciones + 1`` elementos.
        """
        if max_iter < 1:
            raise ValueError("max_iter debe ser al menos 1.")
        if len(obs_secuencias) == 0:
            raise ValueError("Se necesita al menos una secuencia.")
        if isinstance(obs_secuencias[0], str):
            obs_secuencias = [obs_secuencias]  # type: ignore[list-item]
        seqs = [self._codificar(s) for s in obs_secuencias]

        N, M = self.B.shape
        pi, A, B = self.pi.copy(), self.A.copy(), self.B.copy()
        if semilla is not None:
            rng = np.random.default_rng(semilla)
            pi, A, B = (
                x * (1 + 0.1 * rng.random(x.shape)) for x in (pi, A, B)
            )
            pi, A, B = (x / x.sum(axis=-1, keepdims=True) for x in (pi, A, B))

        modelo = HMM(self.estados, self.observaciones, pi, A, B)
        historial: list[float] = []
        iteraciones = 0
        evaluado = False
        for _ in range(max_iter):
            evaluado = True
            num_pi = np.zeros(N)
            num_A = np.zeros((N, N))
            num_B = np.zeros((N, M))
            den_A = np.zeros(N)
            den_B = np.zeros(N)
            total = 0.0
            for o in seqs:
                alfa, c = modelo._forward_escalado(o)
                beta = modelo._beta_escalado(o, c)
                total += float(np.sum(np.log(c)))
                gamma = alfa * beta  # ya normalizada por fila
                num_pi += gamma[0]
                for t in range(len(o) - 1):
                    xi = alfa[t][:, None] * modelo.A * (modelo.B[:, o[t + 1]] * beta[t + 1])[None, :]
                    num_A += xi / c[t + 1]
                den_A += gamma[:-1].sum(axis=0)
                for k in range(M):
                    num_B[:, k] += gamma[o == k].sum(axis=0)
                den_B += gamma.sum(axis=0)
            historial.append(total)
            iteraciones += 1
            if len(historial) > 1 and abs(historial[-1] - historial[-2]) < tol:
                break
            evaluado = False
            n_pi = num_pi + _SUAVIZADO
            n_A = num_A + _SUAVIZADO
            n_B = num_B + _SUAVIZADO
            modelo = HMM(
                self.estados,
                self.observaciones,
                n_pi / n_pi.sum(),
                n_A / n_A.sum(axis=1, keepdims=True),
                n_B / n_B.sum(axis=1, keepdims=True),
            )
        if not evaluado:
            historial.append(
                sum(float(np.sum(np.log(modelo._forward_escalado(o)[1]))) for o in seqs)
            )
        return modelo, historial, iteraciones

    def to_dict(self) -> dict[str, Any]:
        return {
            "estados": list(self.estados),
            "observaciones": list(self.observaciones),
            "pi": self.pi.tolist(),
            "A": self.A.tolist(),
            "B": self.B.tolist(),
        }
