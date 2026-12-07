"""Proves de Q-learning amb dades sintètiques."""
import numpy as np
import pandas as pd
import pytest

from src.baselines import Solucio
from src.filters import ConjuntCandidates
from src.objective import FuncioObjectiu
from src.qlearning import QLearning


@pytest.fixture
def fo():
    rng = np.random.default_rng(0)
    n = 12
    sondes = [f"s{i}" for i in range(n)]
    A = rng.normal(size=(n, n))
    corr = pd.DataFrame(np.abs(np.corrcoef(A)), index=sondes, columns=sondes)
    r = pd.Series(np.linspace(1, 0, n), index=sondes)
    cand = ConjuntCandidates(sondes, r.copy(), r, corr)
    return FuncioObjectiu(cand, lambda_redundancia=0.3, k=4)


def test_recompensa_es_la_de_la_funcio_objectiu(fo):
    ag = QLearning(fo, seed=0)
    S = frozenset({"s0", "s1"})
    assert ag.getReward(S, "s5") == pytest.approx(fo.recompensa_accio(S, "s5"))


def test_episodi_suma_puntuacio_menys_u(fo):
    ag = QLearning(fo, seed=0)
    S, total = ag.getInitialState(), 0.0
    for s in ["s3", "s1", "s7", "s2"]:
        total += ag.getReward(S, s)
        S = ag.getNextState(S, s)
    assert total == pytest.approx(fo.puntuacio(S) - 1.0)


def test_entrenament_retorna_k_sondes_valides(fo):
    ag = QLearning(fo, seed=1)
    sol = ag.seleccionar(episodes=300, eval_every=50)
    assert isinstance(sol, Solucio)
    assert len(set(sol.sondes)) == fo.k
    assert set(sol.sondes) <= set(fo.cand.sondes)
    assert len(ag.policy_scores) == 6
    assert sol.puntuacio == pytest.approx(ag.evaluateSelection(sol.sondes)["objective_score"])


def test_reproduible_amb_llavor(fo):
    a = QLearning(fo, seed=7).trainQLearning(episodes=200)
    b = QLearning(fo, seed=7).trainQLearning(episodes=200)
    assert a == b


def test_recompenses_numpy_coincideixen_amb_fo(fo):
    ag = QLearning(fo, seed=0)
    S = frozenset({"s0", "s4", "s9"})
    v = ag._rewards(S)
    for a in fo.cand.sondes:
        if a not in S:
            assert v[ag._idx[a]] == pytest.approx(fo.recompensa_accio(S, a))


def test_troba_l_optim_en_problema_petit(fo):
    """Amb alpha=1 (entorn determinista) i pocs estats, Q-learning arriba a l'òptim."""
    from itertools import combinations
    petit = fo.cand.submostra(fo.cand.sondes[:8])
    fo8 = FuncioObjectiu(petit, lambda_redundancia=0.3, k=3)
    opt = max(fo8.puntuacio(c) for c in combinations(petit.sondes, 3))
    sol = QLearning(fo8, seed=0).seleccionar(episodes=3000, eval_every=0)
    assert sol.puntuacio == pytest.approx(opt)


def test_per_defecte_q_inicial_es_zero(fo):
    ag = QLearning(fo, seed=0)
    assert ag.getQValue(frozenset(), "s3") == 0.0