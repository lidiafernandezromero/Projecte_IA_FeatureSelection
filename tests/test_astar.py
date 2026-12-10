from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from src.astar import AStar
from src.baselines import Solucio, top_p, voraç
from src.filters import ConjuntCandidates
from src.objective import FuncioObjectiu


# Generem dades sintètiques per fer les proves
@pytest.fixture
def fo():
    rng = np.random.default_rng(0)
    n = 12

    sondes = [f"s{i}" for i in range(n)]
    A = rng.normal(size=(n, n))

    corr = pd.DataFrame(
        np.abs(np.corrcoef(A)),
        index=sondes,
        columns=sondes
    )

    r = pd.Series(np.linspace(1, 0, n), index=sondes)
    cand = ConjuntCandidates(sondes, 1 - r, r, corr)

    return FuncioObjectiu(cand, lambda_redundancia=0.3, k=4)


# Comprovem que la solució conté k sondes vàlides
def test_sondes_valides(fo):
    sol = AStar(fo).seleccionar()

    assert isinstance(sol, Solucio)
    assert len(sol.sondes) == fo.k
    assert len(set(sol.sondes)) == fo.k
    assert set(sol.sondes) <= set(fo.cand.sondes)


# Comprovem l'equivalència entre cost i puntuació
def test_cost_i_puntuacio(fo):
    sol = AStar(fo).seleccionar()
    cost = fo.cost_subconjunt(sol.sondes)

    assert sol.extra["cost_total"] == pytest.approx(cost)
    assert cost == pytest.approx(1 - sol.puntuacio)
    assert sol.puntuacio == pytest.approx(fo.puntuacio(sol.sondes))


# Comparem el resultat amb l'òptim per força bruta
def test_solucio_optima(fo):
    sol = AStar(fo).seleccionar()

    millor_cost = min(
        fo.cost_subconjunt(S)
        for S in combinations(fo.cand.sondes, fo.k)
    )

    assert sol.extra["cost_total"] == pytest.approx(millor_cost)


# Comprovem que A* no és pitjor que els baselines
def test_comparacio_baselines(fo):
    sol = AStar(fo).seleccionar()

    assert sol.puntuacio >= top_p(fo).puntuacio - 1e-9
    assert sol.puntuacio >= voraç(fo).puntuacio - 1e-9


# Comprovem que les mètriques tenen sentit
def test_metriques(fo):
    sol = AStar(fo).seleccionar()

    assert sol.temps_s >= 0
    assert sol.extra["estats_expandits"] > 0
    assert sol.extra["estats_generats"] > sol.extra["estats_expandits"]
    assert sol.extra["max_oberts"] > 0
    assert sol.extra["max_oberts"] <= sol.extra["estats_generats"]


# Comprovem que dues execucions donen el mateix resultat
def test_reproduibilitat(fo):
    sol1 = AStar(fo).seleccionar()
    sol2 = AStar(fo).seleccionar()

    assert sol1.sondes == sol2.sondes
    assert sol1.puntuacio == pytest.approx(sol2.puntuacio)
    assert sol1.extra == sol2.extra


# Comprovem el cas en què només cal seleccionar una sonda
def test_una_sonda(fo):
    fo1 = FuncioObjectiu(fo.cand, k=1)
    sol = AStar(fo1).seleccionar()

    assert len(sol.sondes) == 1
    assert sol.puntuacio == pytest.approx(
        fo1.cand.rellevancia.max()
    )


# Comprovem que no es poden seleccionar més sondes de les disponibles
def test_k_invalid(fo):
    fo_invalid = FuncioObjectiu(
        fo.cand, k=len(fo.cand.sondes) + 1
    )

    with pytest.raises(ValueError):
        AStar(fo_invalid).seleccionar()


# Comprovem que lambda no pot ser negativa
def test_lambda_invalida(fo):
    fo_invalid = FuncioObjectiu(
        fo.cand, lambda_redundancia=-0.3, k=4
    )

    with pytest.raises(ValueError):
        AStar(fo_invalid).seleccionar()

# Comprovem l'equivalència i la dominància de les heurístiques
def test_heuristica_numpy(fo):
    agent = AStar(fo)

    for n in range(fo.k + 1):
        for sondes in combinations(fo.cand.sondes, n):
            S = frozenset(sondes)

            h1 = agent.heuristica_h1(S)
            h2 = agent.heuristica_h2(S)
            h2_numpy = agent.heuristica_h2_numpy(S)

            assert h2_numpy == pytest.approx(h2)
            assert h1 <= h2 + 1e-9

# Comprovem que la poda manté la qualitat de la solució
def test_poda(fo):
    sol = AStar(fo).seleccionar()
    sol_vorac = voraç(fo)

    cota = fo.cost_subconjunt(sol_vorac.sondes)

    assert sol.extra["cota_superior"] == pytest.approx(cota)
    assert sol.extra["cost_total"] <= cota + 1e-9
    assert sol.extra["estats_podats"] >= 0


# Comprovem que H3 és més informada que H2
def test_heuristica_h3_dominancia(fo):
    agent = AStar(fo)

    for n in range(fo.k + 1):
        for sondes in combinations(fo.cand.sondes, n):
            S = frozenset(sondes)

            h2 = agent.heuristica_h2_numpy(S)
            h3 = agent.heuristica_h3_numpy(S)

            assert h3 >= h2 - 1e-9

# Comprovem que H3 no sobreestima el cost restant
def test_heuristica_h3_admissible(fo):
    agent = AStar(fo)

    for n in range(fo.k + 1):
        for sondes in combinations(fo.cand.sondes, n):
            S = frozenset(sondes)
            falten = fo.k - len(S)

            ultim = max(
                (agent._idx[s] for s in S),
                default=-1
            )

            disponibles = agent.sondes[ultim + 1:]

            if len(disponibles) < falten:
                assert agent.heuristica_h3_numpy(S) == float("inf")
                continue

            cost_actual = fo.cost_subconjunt(S)

            millor_cost = min(
                fo.cost_subconjunt(S | set(restants)) - cost_actual
                for restants in combinations(disponibles, falten)
            )

            assert agent.heuristica_h3_numpy(S) <= millor_cost + 1e-9