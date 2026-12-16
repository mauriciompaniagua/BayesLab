"""Pruebas del núcleo HMM: Forward, Viterbi y Baum-Welch."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from src.core.hmm import HMM

TOL = 1e-10


def _hmms() -> list[tuple[HMM, list[list[str]]]]:
    clima = HMM(
        ["Lluvioso", "Soleado"],
        ["Paraguas", "Sin"],
        [0.6, 0.4],
        [[0.7, 0.3], [0.4, 0.6]],
        [[0.9, 0.1], [0.2, 0.8]],
    )
    tres = HMM(
        ["a", "b", "c"],
        ["x", "y", "z"],
        [0.5, 0.3, 0.2],
        [[0.5, 0.3, 0.2], [0.1, 0.6, 0.3], [0.2, 0.2, 0.6]],
        [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4]],
    )
    ceros = HMM(  # con ceros: fuerza log(0) en Viterbi
        ["p", "q"],
        ["u", "v"],
        [1.0, 0.0],
        [[0.0, 1.0], [0.5, 0.5]],
        [[1.0, 0.0], [0.3, 0.7]],
    )
    return [
        (clima, [["Paraguas", "Sin", "Paraguas", "Paraguas", "Sin"], ["Sin"]]),
        (tres, [["x", "y", "z", "x"], ["z", "z", "y", "x", "y"]]),
        (ceros, [["u", "v", "u"], ["u", "v", "v", "u"]]),
    ]


def _enumerar(m: HMM, obs: list[str]) -> tuple[float, float, dict]:
    """Suma y máximo sobre todas las trayectorias; devuelve también cada prob."""
    o = [m.observaciones.index(x) for x in obs]
    total, mejor, probs = 0.0, 0.0, {}
    for ruta in itertools.product(range(len(m.estados)), repeat=len(o)):
        p = m.pi[ruta[0]] * m.B[ruta[0], o[0]]
        for t in range(1, len(o)):
            p *= m.A[ruta[t - 1], ruta[t]] * m.B[ruta[t], o[t]]
        probs[ruta] = p
        total += p
        mejor = max(mejor, p)
    return total, mejor, probs


@pytest.mark.parametrize("idx", [0, 1, 2])
def test_forward_y_viterbi_contra_enumeracion(idx: int) -> None:
    modelo, secuencias = _hmms()[idx]
    for obs in secuencias:
        total, mejor, probs = _enumerar(modelo, obs)
        log_p, p, alfa = modelo.forward(obs)
        assert p == pytest.approx(total, abs=TOL)
        assert log_p == pytest.approx(math.log(total), abs=TOL)
        assert alfa.shape == (len(obs), len(modelo.estados))
        assert np.allclose(alfa.sum(axis=1), 1.0)

        camino, log_v = modelo.viterbi(obs)
        assert math.exp(log_v) == pytest.approx(mejor, abs=TOL)
        ruta = tuple(modelo.estados.index(s) for s in camino)
        assert probs[ruta] == pytest.approx(mejor, abs=TOL)  # alcanza el máximo


def test_viterbi_sin_warnings_con_log_cero() -> None:
    import warnings

    modelo = _hmms()[2][0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        camino, log_v = modelo.viterbi(["v", "u"])
    assert log_v == -math.inf and camino is None


def test_forward_secuencia_larga_finita() -> None:
    modelo = _hmms()[0][0]
    rng = np.random.default_rng(0)
    obs = [modelo.observaciones[i] for i in rng.integers(0, 2, 2000)]
    log_p, _, alfa = modelo.forward(obs)
    assert math.isfinite(log_p) and log_p < 0
    assert np.all(np.isfinite(alfa))


def test_baum_welch_monotono_y_filas_suman_1() -> None:
    real = _hmms()[0][0]
    rng = np.random.default_rng(1)
    obs = [real.observaciones[i] for i in rng.integers(0, 2, 200)]
    inicial = HMM(
        real.estados, real.observaciones, [0.5, 0.5],
        [[0.6, 0.4], [0.5, 0.5]], [[0.6, 0.4], [0.4, 0.6]],
    )
    aprendido, historial, n = inicial.baum_welch([obs, obs[:80]], max_iter=50, tol=1e-9)
    # Con max_iter agotado el historial incluye además el modelo final.
    assert len(historial) - n in (0, 1) and len(historial) >= 2
    assert all(b >= a - 1e-9 for a, b in zip(historial, historial[1:]))
    assert np.allclose(aprendido.A.sum(axis=1), 1.0)
    assert np.allclose(aprendido.B.sum(axis=1), 1.0)
    assert aprendido.pi.sum() == pytest.approx(1.0)


def test_baum_welch_acepta_una_secuencia_plana() -> None:
    modelo = _hmms()[0][0]
    _, historial, _ = modelo.baum_welch(["Paraguas", "Sin", "Paraguas"], max_iter=5)
    assert len(historial) >= 1


def test_validacion() -> None:
    kw = dict(estados=["a", "b"], observaciones=["x", "y"])
    with pytest.raises(ValueError, match="pi debe sumar 1"):
        HMM(pi=[0.5, 0.6], A=[[1, 0], [0, 1]], B=[[1, 0], [0, 1]], **kw)
    with pytest.raises(ValueError, match="A debe sumar 1"):
        HMM(pi=[0.5, 0.5], A=[[0.5, 0.4], [0, 1]], B=[[1, 0], [0, 1]], **kw)
    with pytest.raises(ValueError, match="B debe sumar 1"):
        HMM(pi=[0.5, 0.5], A=[[1, 0], [0, 1]], B=[[0.5, 0.4], [0, 1]], **kw)
    with pytest.raises(ValueError, match="negativ"):
        HMM(pi=[1.5, -0.5], A=[[1, 0], [0, 1]], B=[[1, 0], [0, 1]], **kw)
    with pytest.raises(ValueError, match="A debe ser"):
        HMM(pi=[0.5, 0.5], A=[[1, 0, 0], [0, 1, 0]], B=[[1, 0], [0, 1]], **kw)
    modelo = _hmms()[0][0]
    with pytest.raises(ValueError, match="fuera del alfabeto"):
        modelo.forward(["Paraguas", "Nieve"])
    with pytest.raises(ValueError, match="fuera del alfabeto"):
        modelo.viterbi(["Nieve"])
    with pytest.raises(ValueError, match="vacía"):
        modelo.forward([])
    with pytest.raises(ValueError, match="vacía"):
        modelo.viterbi([])


def test_ejemplo_calculado_a_mano() -> None:
    # 2 estados (S1, S2), observaciones (a, b), O = a, b, a
    m = HMM(["S1", "S2"], ["a", "b"], [0.5, 0.5],
            [[0.8, 0.2], [0.3, 0.7]], [[0.9, 0.1], [0.4, 0.6]])
    # Forward a mano:
    # alfa1 = [0.5*0.9, 0.5*0.4] = [0.45, 0.20]
    # alfa2(S1) = (0.45*0.8 + 0.20*0.3)*0.1 = 0.042 ; alfa2(S2) = (0.45*0.2 + 0.20*0.7)*0.6 = 0.138
    # alfa3(S1) = (0.042*0.8 + 0.138*0.3)*0.9 = 0.0675 ; alfa3(S2) = (0.042*0.2 + 0.138*0.7)*0.4 = 0.042
    # P(O) = 0.1095
    log_p, p, _ = m.forward(["a", "b", "a"])
    assert p == pytest.approx(0.1095, abs=1e-12)
    assert log_p == pytest.approx(math.log(0.1095), abs=1e-12)
    # Viterbi a mano:
    # d1 = [0.45, 0.20]
    # d2(S1) = max(0.45*0.8, 0.20*0.3)*0.1 = 0.036 (desde S1); d2(S2) = max(0.45*0.2, 0.20*0.7)*0.6 = 0.084 (desde S1)
    # d3(S1) = max(0.036*0.8, 0.084*0.3)*0.9 = 0.02592 (desde S1); d3(S2) = max(0.036*0.2, 0.084*0.7)*0.4 = 0.02352 (desde S2)
    # máximo 0.02592 en S1 (viene de S1 en t=2, que viene de S1) -> ruta S1,S1,S1
    camino, log_v = m.viterbi(["a", "b", "a"])
    assert camino == ["S1", "S1", "S1"]
    assert math.exp(log_v) == pytest.approx(0.02592, abs=1e-12)


# ------------------------------------------------------- auditoría: casos límite
def _modelo_prob_cero() -> HMM:
    return HMM(["a", "b"], ["x", "y"], [1, 0], [[1, 0], [0, 1]], [[1, 0], [0, 1]])


def test_forward_prob_cero_devuelve_cero_sin_error() -> None:
    log_p, p, alfa = _modelo_prob_cero().forward(["y"])
    assert log_p == -math.inf and p == 0.0
    assert alfa.shape == (1, 2) and np.all(np.isfinite(alfa))


def test_forward_prob_cero_a_mitad_de_secuencia() -> None:
    log_p, p, alfa = _modelo_prob_cero().forward(["x", "x", "y", "x"])
    assert log_p == -math.inf and p == 0.0
    assert alfa.shape == (4, 2) and np.all(np.isfinite(alfa))


def test_viterbi_prob_cero_devuelve_none() -> None:
    camino, log_p = _modelo_prob_cero().viterbi(["y"])
    assert camino is None and log_p == -math.inf


def test_baum_welch_prob_cero_sigue_siendo_error() -> None:
    with pytest.raises(ValueError, match="probabilidad 0"):
        _modelo_prob_cero().baum_welch([["y"]])


def _loglik(modelo: HMM, seqs: list[list[str]]) -> float:
    return sum(modelo.forward(s)[0] for s in seqs)


@pytest.mark.parametrize("max_iter,tol", [(3, 1e-30), (1, 1e-30), (200, 1e-6)])
def test_baum_welch_historial_final_es_el_del_modelo_devuelto(max_iter, tol) -> None:
    modelo, secuencias = _hmms()[1]
    inicial = HMM(
        modelo.estados, modelo.observaciones,
        [0.4, 0.4, 0.2],
        [[0.4, 0.3, 0.3], [0.3, 0.4, 0.3], [0.3, 0.3, 0.4]],
        [[0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.3, 0.2, 0.5]],
    )
    aprendido, historial, _ = inicial.baum_welch(secuencias, max_iter=max_iter, tol=tol)
    assert historial[-1] == pytest.approx(_loglik(aprendido, secuencias), abs=1e-9)
    assert np.all(np.diff(historial) >= -1e-9)


def test_es_simetrico() -> None:
    uniforme = HMM(["a", "b"], ["x", "y"], [.5, .5], [[.5, .5], [.5, .5]], [[.5, .5], [.5, .5]])
    assert uniforme.es_simetrico()
    assert not _hmms()[0][0].es_simetrico()
    # Un solo estado no tiene simetría que romper.
    assert not HMM(["a"], ["x"], [1.0], [[1.0]], [[1.0]]).es_simetrico()


def test_baum_welch_simetrico_sin_semilla_no_distingue_estados() -> None:
    uniforme = HMM(["a", "b"], ["x", "y"], [.5, .5], [[.5, .5], [.5, .5]], [[.5, .5], [.5, .5]])
    seqs = [list("xyxxyyxxxy")] * 3
    sin, _, _ = uniforme.baum_welch(seqs)
    assert np.allclose(sin.B[0], sin.B[1])
    con, _, _ = uniforme.baum_welch(seqs, semilla=3)
    assert not np.allclose(con.B[0], con.B[1], atol=1e-3)
    otra, _, _ = uniforme.baum_welch(seqs, semilla=3)
    np.testing.assert_array_equal(con.B, otra.B)
    distinta, _, _ = uniforme.baum_welch(seqs, semilla=4)
    assert not np.array_equal(con.B, distinta.B)
