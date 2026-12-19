from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from src.astar import AStar
from src.baselines import Solucio, top_p, voraç
from src.filters import ConjuntCandidates
from src.objective import FuncioObjectiu

# Generem un conjunt de dades sintètiques que utilitzarem en les proves
@pytest.fixture
def fo():
    generador = np.random.default_rng(0)
    nombre_sondes = 12

    # Creem els noms de les 12 sondes
    sondes = []

    for index in range(nombre_sondes):
        sondes.append(f"s{index}")

    # Generem dades aleatòries per calcular les correlacions entre les sondes
    dades = generador.normal(size=(nombre_sondes, nombre_sondes))
    correlacions = np.corrcoef(dades)
    correlacions = np.abs(correlacions)

    matriu_correlacions = pd.DataFrame(correlacions, index=sondes, columns=sondes)

    # Assignem a les sondes valors de rellevància entre 1 i 0
    valors_rellevancia = np.linspace(1, 0, nombre_sondes)
    rellevancia = pd.Series(valors_rellevancia, index=sondes)

    candidates = ConjuntCandidates(sondes, 1 - rellevancia, rellevancia, matriu_correlacions)

    # En les proves seleccionarem 4 de les 12 sondes amb lambda = 0.3
    funcio_objectiu = FuncioObjectiu(candidates, lambda_redundancia=0.3, k=4)

    return funcio_objectiu

# Comprovem que A* retorna exactament k sondes vàlides
def test_sondes_valides(fo):
    agent = AStar(fo)
    solucio = agent.seleccionar()

    # Comprovem que el resultat és del tipus esperat
    assert isinstance(solucio, Solucio)

    # Comprovem que tenim k sondes i que no n'hi ha cap de repetida
    assert len(solucio.sondes) == fo.k
    assert len(set(solucio.sondes)) == fo.k

    # Totes les sondes seleccionades han de pertànyer al conjunt de candidates
    assert set(solucio.sondes) <= set(fo.cand.sondes)

# Comprovem que el cost i la puntuació de la solució coincideixen amb la funció objectiu
def test_cost_i_puntuacio(fo):
    agent = AStar(fo)
    solucio = agent.seleccionar()
    cost = fo.cost_subconjunt(solucio.sondes)
    puntuacio = fo.puntuacio(solucio.sondes)

    # El cost guardat durant la cerca ha de coincidir amb el cost calculat directament
    assert solucio.extra["cost_total"] == pytest.approx(cost)

    # Quan tenim k sondes, el cost ha de ser igual a 1 menys la puntuació
    assert cost == pytest.approx(1 - solucio.puntuacio)
    assert solucio.puntuacio == pytest.approx(puntuacio)

# Comprovem que A* troba la solució òptima comparant-la amb una cerca per força bruta
def test_solucio_optima(fo):
    agent = AStar(fo)
    solucio = agent.seleccionar()
    millor_cost = float("inf")

    # Provem totes les combinacions possibles de k sondes
    for subconjunt in combinations(fo.cand.sondes, fo.k):
        cost = fo.cost_subconjunt(subconjunt)

        # Ens quedem amb el cost més petit que hem trobat
        if cost < millor_cost:
            millor_cost = cost

    # El cost d'A* ha de coincidir amb el millor cost trobat per força bruta
    assert solucio.extra["cost_total"] == pytest.approx(millor_cost)

# Comprovem que A* obté una puntuació igual o millor que els mètodes de referència
def test_comparacio_baselines(fo):
    agent = AStar(fo)
    solucio = agent.seleccionar()
    solucio_top_p = top_p(fo)
    solucio_vorac = voraç(fo)

    assert solucio.puntuacio >= solucio_top_p.puntuacio - 1e-9
    assert solucio.puntuacio >= solucio_vorac.puntuacio - 1e-9

# Comprovem que els valors de les mètriques tenen sentit
def test_metriques(fo):
    agent = AStar(fo)
    solucio = agent.seleccionar()

    # El temps d'execució no pot ser negatiu i s'ha d'haver expandit algun estat
    assert solucio.temps_s >= 0
    assert solucio.extra["estats_expandits"] > 0

    # S'han d'haver generat més estats dels que s'han expandit
    assert solucio.extra["estats_generats"] > solucio.extra["estats_expandits"]

    # El màxim d'estats oberts no pot superar el nombre total d'estats generats
    assert solucio.extra["max_oberts"] > 0
    assert solucio.extra["max_oberts"] <= solucio.extra["estats_generats"]

# Comprovem que dues execucions amb les mateixes dades donen el mateix resultat
def test_reproduibilitat(fo):
    primer_agent = AStar(fo)
    segona_agent = AStar(fo)

    primera_solucio = primer_agent.seleccionar()
    segona_solucio = segona_agent.seleccionar()

    # Les sondes, la puntuació i les mètriques de cerca han de coincidir
    assert primera_solucio.sondes == segona_solucio.sondes
    assert primera_solucio.puntuacio == pytest.approx(segona_solucio.puntuacio)
    assert primera_solucio.extra == segona_solucio.extra

# Comprovem què passa quan només volem seleccionar una sonda
def test_una_sonda(fo):
    funcio_una_sonda = FuncioObjectiu(fo.cand, k=1)
    agent = AStar(funcio_una_sonda)
    solucio = agent.seleccionar()

    # Com que només tenim una sonda, no hi ha redundància entre sondes seleccionades
    millor_rellevancia = funcio_una_sonda.cand.rellevancia.max()

    # La sonda escollida ha de ser la que té més rellevància
    assert len(solucio.sondes) == 1
    assert solucio.puntuacio == pytest.approx(millor_rellevancia)

# Comprovem què passa si volem seleccionar més sondes de les que tenim
def test_k_invalid(fo):
    nombre_sondes = len(fo.cand.sondes)
    funcio_invalida = FuncioObjectiu(fo.cand, k=nombre_sondes + 1)

    # A* ha de detectar que el valor de k no és vàlid
    with pytest.raises(ValueError):
        agent = AStar(funcio_invalida)
        agent.seleccionar()

# Comprovem què passa si donem un valor negatiu a lambda
def test_lambda_invalida(fo):
    funcio_invalida = FuncioObjectiu(fo.cand, lambda_redundancia=-0.3, k=4)

    # A* ha de detectar que el valor de lambda no és vàlid
    with pytest.raises(ValueError):
        agent = AStar(funcio_invalida)
        agent.seleccionar()

# Comprovem que les dues versions de H2 donen el mateix resultat i que H2 és més informada que H1
def test_heuristica_numpy(fo):
    agent = AStar(fo)

    # Provem tots els subconjunts possibles, des del conjunt buit fins als de mida k
    for mida in range(fo.k + 1):
        for subconjunt in combinations(fo.cand.sondes, mida):
            seleccionades = frozenset(subconjunt)

            # Calculem el valor de les tres heurístiques per al mateix estat
            h1 = agent.heuristica_h1(seleccionades)
            h2 = agent.heuristica_h2(seleccionades)
            h2_numpy = agent.heuristica_h2_numpy(seleccionades)

            # La versió amb NumPy ha de donar el mateix valor que H2
            assert h2_numpy == pytest.approx(h2)

            # H2 ha de donar una estimació igual o més gran que H1
            assert h1 <= h2 + 1e-9

# Comprovem que la poda no fa que obtinguem una solució pitjor que la del mètode voraç
def test_poda(fo):
    agent = AStar(fo)
    solucio = agent.seleccionar()
    solucio_vorac = voraç(fo)

    # Calculem el cost de la solució voraç que utilitzem com a cota superior
    cota_superior = fo.cost_subconjunt(solucio_vorac.sondes)

    # Comprovem que la cota guardada durant la cerca és la correcta
    assert solucio.extra["cota_superior"] == pytest.approx(cota_superior)

    # A* ha d'obtenir una solució amb un cost igual o més petit
    assert solucio.extra["cost_total"] <= cota_superior + 1e-9

    # El nombre d'estats descartats no pot ser negatiu
    assert solucio.extra["estats_podats"] >= 0

# Comprovem que H3 dona una estimació igual o més gran que H2
def test_heuristica_h3_dominancia(fo):
    agent = AStar(fo)

    # Comparem les dues heurístiques per a tots els subconjunts fins a mida k
    for mida in range(fo.k + 1):
        for subconjunt in combinations(fo.cand.sondes, mida):
            seleccionades = frozenset(subconjunt)

            h2 = agent.heuristica_h2_numpy(seleccionades)
            h3 = agent.heuristica_h3_numpy(seleccionades)

            assert h3 >= h2 - 1e-9

# Comprovem que H3 és admissible, és a dir, que no sobreestima el cost que falta
def test_heuristica_h3_admissible(fo):
    agent = AStar(fo)

    # Provem tots els subconjunts possibles fins a mida k
    for mida in range(fo.k + 1):
        for subconjunt in combinations(fo.cand.sondes, mida):
            seleccionades = frozenset(subconjunt)
            sondes_faltants = fo.k - len(seleccionades)

            # Busquem l'índex més gran de les sondes seleccionades
            ultim_index = -1

            for sonda in seleccionades:
                index = agent._idx[sonda]

                if index > ultim_index:
                    ultim_index = index

            # Només podem afegir les sondes que tenen un índex posterior
            index_inici = ultim_index + 1
            disponibles = agent.sondes[index_inici:]

            # Calculem l'estimació de H3 per a l'estat que estem provant
            h3 = agent.heuristica_h3_numpy(seleccionades)

            # Si no queden prou sondes per arribar a k, l'heurística ha de retornar infinit
            if len(disponibles) < sondes_faltants:
                assert h3 == float("inf")
                continue

            # Calculem el cost de les sondes que ja tenim
            cost_actual = fo.cost_subconjunt(seleccionades)
            millor_cost = float("inf")

            # Provem totes les maneres possibles de completar el subconjunt
            for restants in combinations(disponibles, sondes_faltants):
                subconjunt_complet = seleccionades | set(restants)

                # Restem el cost actual per obtenir només el cost de les sondes que faltaven
                cost_complet = fo.cost_subconjunt(subconjunt_complet)
                cost_restant = cost_complet - cost_actual

                # Ens quedem amb la manera més barata de completar el subconjunt
                if cost_restant < millor_cost:
                    millor_cost = cost_restant

            # L'estimació de H3 no pot superar el millor cost restant real
            assert h3 <= millor_cost + 1e-9