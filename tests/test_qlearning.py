"""Tests de Q-learning con datos sintéticos."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from src.baselines import Solucio
from src.filters import ConjuntCandidates
from src.objective import FuncioObjectiu
from src.qlearning import QLearning


@pytest.fixture
def fo():
    """Creamos un conjunto pequeño de sondas para las pruebas."""

    # Fijamos la semilla para generar siempre los mismos datos aleatorios.
    rng = np.random.default_rng(0)
    n = 12

    sondas = [f"s{i}" for i in range(n)]

    # Generamos datos de relevancia y correlación.
    datos = rng.normal(size=(n, n))
    correlaciones = pd.DataFrame(
        np.abs(np.corrcoef(datos)),
        index=sondas,
        columns=sondas
    )

    # Creamos las relevancias de las 12 sondas.
    # np.linspace genera 12 valores entre 1 y 0, de mayor a menor.
    # Con pd.Series asociamos cada valor al nombre de su sonda.
    relevancias = pd.Series(
        np.linspace(1, 0, n),
        index=sondas
    )

    # Creamos el conjunto de sondas candidatas con sus nombres,
    # valores de relevancia y matriz de correlaciones.
    # Usamos copy() para pasar una copia independiente de las relevancias.
    candidatas = ConjuntCandidates(
        sondas,
        relevancias.copy(),
        relevancias,
        correlaciones
    )

    # Creamos la función objetivo que utilizaremos en los tests.
    # La redundancia tiene un peso de 0.3 y debemos seleccionar 4 sondas.
    return FuncioObjectiu(
        candidatas,
        lambda_redundancia=0.3,
        k=4
    )

# ----------------------------------Tests de Q-learning---------------------------------------------
def test_recompensa_es_la_de_la_funcio_objectiu(fo):
    """Comprobamos que la recompensa coincide con la función objetivo."""

    agente = QLearning(fo, seed=0)
    estado = frozenset({"s0", "s1"})

    assert agente.getReward(estado, "s5") == pytest.approx(
        fo.recompensa_accio(estado, "s5")
    )


def test_episodi_suma_puntuacio_menys_u(fo):
    """Comprobamos la recompensa acumulada de un episodio."""

    agente = QLearning(fo, seed=0)
    estado = agente.getInitialState()
    recompensa_total = 0.0

    for sonda in ["s3", "s1", "s7", "s2"]:
        recompensa_total += agente.getReward(estado, sonda)
        estado = agente.getNextState(estado, sonda)

    assert recompensa_total == pytest.approx(
        fo.puntuacio(estado) - 1.0
    )


def test_entrenament_retorna_k_sondes_valides(fo):
    """Comprobamos que el entrenamiento devuelve una selección válida."""

    agente = QLearning(fo, seed=1)
    solucion = agente.seleccionar(episodes=300, eval_every=50)

    assert isinstance(solucion, Solucio)
    assert len(set(solucion.sondes)) == fo.k
    assert set(solucion.sondes) <= set(fo.cand.sondes)

    # Con 300 episodios y evaluaciones cada 50, guardamos 6 puntuaciones.
    assert len(agente.policy_scores) == 6

    assert solucion.puntuacio == pytest.approx(
        agente.evaluateSelection(solucion.sondes)["objective_score"]
    )


def test_reproduible_amb_llavor(fo):
    """Con la misma semilla debemos obtener la misma selección."""

    seleccion1 = QLearning(fo, seed=7).trainQLearning(episodes=200)
    seleccion2 = QLearning(fo, seed=7).trainQLearning(episodes=200)

    assert seleccion1 == seleccion2


def test_recompenses_numpy_coincideixen_amb_fo(fo):
    """Comprobamos que el cálculo con NumPy da las mismas recompensas."""

    agente = QLearning(fo, seed=0)
    estado = frozenset({"s0", "s4", "s9"})

    recompensas = agente._rewards(estado)

    for sonda in fo.cand.sondes:
        if sonda not in estado:
            assert recompensas[agente._idx[sonda]] == pytest.approx(
                fo.recompensa_accio(estado, sonda)
            )


def test_troba_l_optim_en_problema_petit(fo):
    """Comprobamos si Q-learning encuentra la mejor selección."""

    # Usamos menos sondas para poder probar todas las combinaciones.
    candidatas = fo.cand.submostra(fo.cand.sondes[:8])

    funcion_objetivo = FuncioObjectiu(
        candidatas,
        lambda_redundancia=0.3,
        k=3
    )

    mejor_puntuacion = max(
        funcion_objetivo.puntuacio(combinacion)
        for combinacion in combinations(candidatas.sondes, 3)
    )

    solucion = QLearning(
        funcion_objetivo,
        seed=0
    ).seleccionar(episodes=3000, eval_every=0)

    assert solucion.puntuacio == pytest.approx(mejor_puntuacion)


def test_per_defecte_q_inicial_es_zero(fo):
    """Comprobamos que los valores Q empiezan en cero."""

    agente = QLearning(fo, seed=0)

    assert agente.getQValue(frozenset(), "s3") == 0.0

def test_no_permet_sondes_repetides(fo):
    """Comprobamos que no podemos seleccionar una sonda dos veces."""

    agente = QLearning(fo, seed=0)
    estado = frozenset({"s0", "s1"})

    with pytest.raises(ValueError):
        agente.getNextState(estado, "s0")

def test_estat_terminal_amb_k_sondes(fo):
    """Comprobamos que el episodio termina al seleccionar k sondas."""

    agente = QLearning(fo, seed=0)

    estado_inicial = frozenset()
    estado_incompleto = frozenset({"s0", "s1"})
    estado_final = frozenset({"s0", "s1", "s2", "s3"})

    assert not agente.isTerminalState(estado_inicial)
    assert not agente.isTerminalState(estado_incompleto)
    assert agente.isTerminalState(estado_final)

def test_actualitzacio_valor_q(fo):
    """Comprobamos que Q se actualiza utilizando la fórmula correcta."""

    agente = QLearning(fo, alpha=0.5, gamma=0.9, seed=0)

    estado = frozenset()
    accion = "s0"
    siguiente_estado = frozenset({"s0"})

    recompensa = 0.8

    # Establecemos un valor Q futuro conocido.
    agente.Q[(siguiente_estado, "s1")] = 0.6

    # Actualizamos el valor Q de la acción.
    agente.updateQ(estado, accion, recompensa, siguiente_estado)

    # Q = 0 + 0.5 * (0.8 + 0.9 * 0.6 - 0)
    valor_esperado = 0.67

    assert agente.getQValue(estado, accion) == pytest.approx(valor_esperado)