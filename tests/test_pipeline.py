"""Proves amb dades sintètiques (no cal descarregar GSE48350)."""
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from src.baselines import top_p, voraç
from src.data_loader import Dataset
from src.filters import FiltreVariancia, FiltreWelch, generar_candidates
from src.objective import FuncioObjectiu


@pytest.fixture
def ds():
    rng = np.random.default_rng(0)
    n_ad, n_ctrl, n_sondes = 19, 43, 300
    X = rng.normal(size=(n_ad + n_ctrl, n_sondes))
    X[:n_ad, :10] += 1.5  # 10 sondes realment diferents
    X[:, 10:15] = X[:, [0]] + 0.05 * rng.normal(size=(n_ad + n_ctrl, 5))  # redundants
    idx = [f"GSM{i}" for i in range(n_ad + n_ctrl)]
    cols = [f"s{j}" for j in range(n_sondes)]
    et = pd.Series(["Alzheimer"] * n_ad + ["Control"] * n_ctrl, index=idx)
    return Dataset(pd.DataFrame(X, index=idx, columns=cols), et, et.copy())


def test_filtres_redueixen_dimensions(ds):
    d1 = FiltreVariancia(100).aplicar(ds)
    assert d1.X.shape == (62, 100)
    w = FiltreWelch(20)
    d2 = w.aplicar(d1)
    assert d2.X.shape[1] == 20
    assert (w.valors_p.loc[d2.X.columns] <= w.valors_p.nlargest(1).iloc[0]).all()


def test_candidates(ds):
    c = generar_candidates(ds, 100, 30)
    assert len(c) == 30
    assert c.rellevancia.between(0, 1).all()
    assert c.corr_abs.shape == (30, 30)
    assert np.allclose(np.diag(c.corr_abs), 1.0)


def test_cost_subconjunt_independent_de_l_ordre(ds):
    fo = FuncioObjectiu(generar_candidates(ds, 100, 30), k=5)
    S = list(fo.cand.sondes[:5])
    camí = frozenset()
    total = 0.0
    for s in reversed(S):
        total += fo.cost_accio(camí, s)
        camí = camí | {s}
    assert total == pytest.approx(fo.cost_subconjunt(S))


def test_heuristica_admissible(ds):
    """h(S) <= cost real mínim restant (aquí, comprovat per força bruta en petit)."""
    c = generar_candidates(ds, 100, 12)
    fo = FuncioObjectiu(c, k=4)
    S0 = frozenset()
    millor = min(fo.cost_subconjunt(T) for T in combinations(c.sondes, 4))
    assert fo.heuristica(S0) <= millor + 1e-12


def test_voraç_i_top_p_donen_k_sondes(ds):
    fo = FuncioObjectiu(generar_candidates(ds, 100, 30), k=10)
    for sol in (top_p(fo), voraç(fo)):
        assert len(set(sol.sondes)) == 10
    # El voraç considera la redundància, així que no ha de ser pitjor que top-p
    assert voraç(fo).puntuacio >= top_p(fo).puntuacio - 1e-9


def test_cost_equival_a_un_menys_puntuacio(ds):
    fo = FuncioObjectiu(generar_candidates(ds, 100, 30), k=10)
    import random
    rng = random.Random(1)
    for _ in range(20):
        S = rng.sample(fo.cand.sondes, 10)
        assert fo.cost_subconjunt(S) == pytest.approx(1.0 - fo.puntuacio(S))
