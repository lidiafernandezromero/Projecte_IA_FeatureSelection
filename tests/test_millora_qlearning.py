"""Proves de la inicialització informada de Q-learning (millora_qlearning.py)."""
import numpy as np
import pandas as pd
import pytest

from millora_qlearning import QLearningInformat
from src.filters import ConjuntCandidates
from src.objective import FuncioObjectiu


@pytest.fixture
def fo():
    rng = np.random.default_rng(0)
    n = 12
    sondes = [f"s{i}" for i in range(n)]
    A = rng.normal(size=(n, n))
    corr = pd.DataFrame(np.abs(np.corrcoef(A)), index=sondes, columns=sondes)
    r = pd.Series(rng.uniform(size=n), index=sondes)
    cand = ConjuntCandidates(sondes, r.copy(), r, corr)
    return FuncioObjectiu(cand, lambda_redundancia=0.3, k=4)


def test_prior_ultima_accio_es_la_recompensa(fo):
    """Al darrer pas no queda res per estimar: el valor inicial és exactament la recompensa."""
    ag = QLearningInformat(fo, seed=0)
    S = frozenset({"s0", "s3", "s5"})            # |S| = k-1
    for a in ["s1", "s7"]:
        assert ag.getQValue(S, a) == pytest.approx(fo.recompensa_accio(S, a))


def test_prior_coincideix_amb_cost_mes_heuristica(fo):
    """−(c(S,a) + h(S∪{a})) calculat a ma amb les funcions de la funció objectiu."""
    ag = QLearningInformat(fo, seed=0)
    S = frozenset({"s2"})
    for a in ["s0", "s4", "s9"]:
        esperat = -(fo.cost_accio(S, a) + fo.heuristica(S | {a}))
        assert ag.getQValue(S, a) == pytest.approx(esperat)


def test_entrenament_retorna_k_sondes_diferents(fo):
    """La subclasse segueix produint una selecció vàlida de k sondes de les candidates."""
    ag = QLearningInformat(fo, seed=0)
    sol = ag.seleccionar(episodes=200, eval_every=0)
    assert len(set(sol.sondes)) == fo.k
    assert set(sol.sondes) <= set(fo.cand.sondes)
